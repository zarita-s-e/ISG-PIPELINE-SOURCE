"""Dual-GPU parallel Optuna Stage-A HPO runner with SQLite WAL for PipeTwin-450.

Implements SPEC-KAGGLE-TRAIN-V1.0 Stage-A HPO:
- SQLite WAL storage (``sqlite:///<work_dir>/runs/optuna_<arch>.db?timeout=60``
  with ``PRAGMA journal_mode=WAL; PRAGMA busy_timeout=60000;``) so parallel
  ``cuda:0`` and ``cuda:1`` workers commit cleanly without lock collisions.
- Spawns 2 parallel Optuna workers pinned to ``cuda:0`` and ``cuda:1`` when
  ``torch.cuda.device_count() >= 2`` (or runs in-process on 1 GPU / CPU).
- Defaults: 50% class-stratified train subset, 12 trials (2 seeded defaults + TPE),
  18 epochs, ``HyperbandPruner(min_resource=4, max_resource=18, reduction_factor=3)``,
  accelerated HPO warmup (``e_start=3, e_ramp=5``).
- Enforces the 10.5 h ``WatchdogTimer`` before every trial, syncs ``ArtifactMirror``
  and emits progress telemetry after each completed trial, and exports
  ``best_hparams.json``.
- Keeps ``import optuna`` strictly lazy and provides a pure-``sqlite3`` WAL
  fallback study backend so offline CPU dry-runs execute without ``optuna``.
"""

from __future__ import annotations

from datetime import datetime, timezone
import csv
import gc
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import random
import sqlite3
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from .data_loader import PipelineNormalizer, discover_projection_assets
from .engine import (
    DEFAULT_MAX_SESSION_HOURS,
    DEFAULT_SEED,
    WatchdogTimer,
    _LocalTrialPruned,
    _configure_live_stdio,
    detect_device_and_amp,
    fit_model,
    seed_everything,
)
from .models import (
    DEFAULT_BAROTROPIC_MASS_SKIP,
    DEFAULT_DRIFT_DEBIAS_BOUNDARY,
    DEFAULT_HIST_DP_JITTER_STD,
    DEFAULT_HIST_FLOW_DROP_PROB,
    build_model,
    count_parameters,
    maybe_compile_model,
)
from .persistence import (
    ArtifactMirror,
    arch_to_slug,
    is_kaggle_env,
    normalize_arch,
    resolve_default_work_dir,
    resolve_runs_dir,
    restore_dual_layer,
    save_json_atomic,
)
from .physics import (
    DEFAULT_EOS_LOSS_MODE,
    DEFAULT_EOS_REL_TOL,
    DEFAULT_L_GRAD_FLOW_TOL_KG_S,
    DEFAULT_L_GRAD_MASK_MODE,
    DSTIReconstructor,
    PhysicsInformedLoss,
    TorchPVTTable,
    verify_pvt_parity,
)
from .telemetry import (
    StructuredRunLogger,
    TelemetryNotifier,
    describe_hardware,
    write_sha256_manifest,
)


# ---------------------------------------------------------------------------
# Search Spaces & Seeded Default Trials (SPEC-KAGGLE-NEXT-V1.1 §2.5)
# ---------------------------------------------------------------------------

FIXED_HPO_PARAMS: Dict[str, float] = {
    "weight_decay": 1.0e-4,
    "w1": 1.0,
    "w4": 1.0,
    "w5": 0.10,
}

SHARED_PHYSICS_WEIGHT_SPACE: Dict[str, Tuple[float, float]] = {
    "w2": (0.25, 0.60),  # w_mass
    "w3": (0.03, 0.20),  # w_eos (Option A relative-M0, log-uniform)
}

SEARCH_SPACES: Dict[str, Dict[str, Any]] = {
    "pi_gru": {
        "hidden_dim": [192, 256],
        "num_layers": [2, 3],
        "dropout": (0.0, 0.025),
        "learning_rate": (8.0e-4, 2.5e-3),
        **SHARED_PHYSICS_WEIGHT_SPACE,
    },
    "pi_lstm": {
        "hidden_dim": [192, 256],
        "num_layers": [2, 3],
        "dropout": (0.0, 0.025),
        "learning_rate": (8.0e-4, 2.5e-3),
        **SHARED_PHYSICS_WEIGHT_SPACE,
    },
    "fno_film": {
        "width": [64, 96, 128, 192],
        "num_layers": [3, 4, 6],
        "fourier_modes": [16, 24, 32, 48],
        "dropout": (0.0, 0.05),
        "learning_rate": (5.0e-4, 3.5e-3),
        **SHARED_PHYSICS_WEIGHT_SPACE,
    },
    "transformer": {
        "d_model": [128, 192, 256],
        "num_layers": [3, 4, 6],
        "n_heads": [4, 8],
        "dropout": (0.0, 0.10),
        "learning_rate": (1.5e-4, 1.5e-3),
        **SHARED_PHYSICS_WEIGHT_SPACE,
    },
}

SEEDED_DEFAULT_TRIALS: Dict[str, List[Dict[str, Any]]] = {
    "pi_gru": [
        {
            "hidden_dim": 192,
            "num_layers": 2,
            "dropout": 0.01,
            "learning_rate": 2.1e-3,
            "w2": 0.44,
            "w3": 0.08,
        },
        {
            "hidden_dim": 256,
            "num_layers": 2,
            "dropout": 0.00,
            "learning_rate": 1.5e-3,
            "w2": 0.35,
            "w3": 0.10,
        },
    ],
    "pi_lstm": [
        {
            "hidden_dim": 192,
            "num_layers": 2,
            "dropout": 0.01,
            "learning_rate": 2.0e-3,
            "w2": 0.44,
            "w3": 0.08,
        },
        {
            "hidden_dim": 256,
            "num_layers": 2,
            "dropout": 0.00,
            "learning_rate": 1.5e-3,
            "w2": 0.35,
            "w3": 0.10,
        },
    ],
    "fno_film": [
        {
            "width": 128,
            "num_layers": 4,
            "fourier_modes": 24,
            "dropout": 0.02,
            "learning_rate": 1.5e-3,
            "w2": 0.40,
            "w3": 0.08,
        },
        {
            "width": 128,
            "num_layers": 3,
            "fourier_modes": 32,
            "dropout": 0.00,
            "learning_rate": 1.0e-3,
            "w2": 0.30,
            "w3": 0.12,
        },
    ],
    "transformer": [
        {
            "d_model": 192,
            "num_layers": 3,
            "n_heads": 4,
            "dropout": 0.05,
            "learning_rate": 5.0e-4,
            "w2": 0.40,
            "w3": 0.08,
        },
        {
            "d_model": 256,
            "num_layers": 4,
            "n_heads": 8,
            "dropout": 0.05,
            "learning_rate": 8.0e-4,
            "w2": 0.30,
            "w3": 0.12,
        },
    ],
}


def _env_str(name: str, default: str) -> str:
    val = os.environ.get(name)
    return default if val is None or val.strip() == "" else val.strip()


def _env_int(name: str, default: int) -> int:
    val = os.environ.get(name)
    return default if val is None or val.strip() == "" else int(val.strip())


def _env_float(name: str, default: float) -> float:
    val = os.environ.get(name)
    return default if val is None or val.strip() == "" else float(val.strip())


def _env_bool(name: str, default: bool) -> bool:
    val = os.environ.get(name)
    if val is None or val.strip() == "":
        return default
    return val.strip().lower() in {"1", "true", "yes", "y", "on"}


def suggest_hparams(
    trial: Any,
    arch: str,
    *,
    batch_size: int = 256,
) -> Dict[str, Any]:
    """Sample one hyperparameter configuration from the tightened search space."""
    arch_key = normalize_arch(arch)
    sp = SEARCH_SPACES[arch_key]
    hp: Dict[str, Any] = {"arch": arch_key}

    if arch_key in ("pi_gru", "pi_lstm"):
        hp["hidden_dim"] = int(trial.suggest_categorical("hidden_dim", sp["hidden_dim"]))
        hp["num_layers"] = int(trial.suggest_categorical("num_layers", sp["num_layers"]))
    elif arch_key == "fno_film":
        hp["width"] = int(trial.suggest_categorical("width", sp["width"]))
        hp["num_layers"] = int(trial.suggest_categorical("num_layers", sp["num_layers"]))
        hp["fourier_modes"] = int(
            trial.suggest_categorical("fourier_modes", sp["fourier_modes"])
        )
    elif arch_key == "transformer":
        hp["d_model"] = int(trial.suggest_categorical("d_model", sp["d_model"]))
        hp["num_layers"] = int(trial.suggest_categorical("num_layers", sp["num_layers"]))
        hp["n_heads"] = int(trial.suggest_categorical("n_heads", sp["n_heads"]))

    hp["dropout"] = float(trial.suggest_float("dropout", sp["dropout"][0], sp["dropout"][1]))
    hp["learning_rate"] = float(
        trial.suggest_float(
            "learning_rate", sp["learning_rate"][0], sp["learning_rate"][1], log=True
        )
    )
    hp["weight_decay"] = float(FIXED_HPO_PARAMS["weight_decay"])
    hp["batch_size"] = int(batch_size)
    hp["w1"] = float(FIXED_HPO_PARAMS["w1"])
    hp["w2"] = float(trial.suggest_float("w2", sp["w2"][0], sp["w2"][1]))
    hp["w3"] = float(trial.suggest_float("w3", sp["w3"][0], sp["w3"][1], log=True))
    hp["w4"] = float(FIXED_HPO_PARAMS["w4"])
    hp["w5"] = float(FIXED_HPO_PARAMS["w5"])
    hp["eos_loss_mode"] = DEFAULT_EOS_LOSS_MODE
    hp["eos_rel_tol"] = float(DEFAULT_EOS_REL_TOL)
    hp["hist_flow_drop_prob"] = float(DEFAULT_HIST_FLOW_DROP_PROB)
    hp["hist_dp_jitter_std"] = float(DEFAULT_HIST_DP_JITTER_STD)
    hp["barotropic_mass_skip"] = bool(DEFAULT_BAROTROPIC_MASS_SKIP)
    hp["drift_debias_boundary"] = bool(DEFAULT_DRIFT_DEBIAS_BOUNDARY)
    hp["l_grad_mask_mode"] = DEFAULT_L_GRAD_MASK_MODE
    hp["l_grad_flow_tol_kg_s"] = float(DEFAULT_L_GRAD_FLOW_TOL_KG_S)
    return hp


def resolve_optuna_study_name(
    arch: str,
    *,
    projection_tag: str = "proj_1h_lh13_lf168_modal_scada",
    hpo_train_fraction: float = 0.50,
    study_suffix: Optional[str] = None,
) -> str:
    """Resolve deterministic Optuna study name with ``_v2_eosrel`` suffix for v2 Option A runs."""
    arch_norm = normalize_arch(arch)
    base = f"pipetwin_v4_1_{arch_norm}_{projection_tag}"
    if study_suffix is None:
        eff_suffix = "v2_eosrel" if float(hpo_train_fraction) < 0.999 else ""
    else:
        eff_suffix = str(study_suffix).strip().lstrip("_")
    return f"{base}_{eff_suffix}" if eff_suffix else base


# ---------------------------------------------------------------------------
# SQLite WAL Storage Configuration & Pure-SQLite Fallback Backend
# ---------------------------------------------------------------------------


def configure_sqlite_wal(db_path: Union[str, Path], *, timeout_s: float = 60.0) -> str:
    """Initialize SQLite database in WAL mode with 60 s busy timeout and return URI."""
    resolved = Path(db_path).resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(resolved), timeout=float(timeout_s))
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute(f"PRAGMA busy_timeout={int(timeout_s * 1000)};")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.commit()
    finally:
        conn.close()
    return f"sqlite:///{resolved}?timeout={int(timeout_s)}"


def create_optuna_journal_storage(journal_path: Union[str, Path]) -> Any:
    """Build a process-safe Optuna ``JournalStorage`` backed by ``JournalFileBackend``."""
    from optuna.storages import JournalStorage

    resolved = Path(journal_path).resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    try:
        from optuna.storages.journal import JournalFileBackend

        return JournalStorage(JournalFileBackend(str(resolved)))
    except ImportError:
        from optuna.storages import JournalFileStorage  # type: ignore[attr-defined]

        return JournalStorage(JournalFileStorage(str(resolved)))


def _create_optuna_wal_storage(db_path: Path, *, timeout_s: float = 60.0) -> Any:
    """Build an Optuna ``RDBStorage`` with per-connection SQLite WAL & 60 s timeout."""
    import optuna

    storage_url = configure_sqlite_wal(db_path, timeout_s=timeout_s)
    storage = optuna.storages.RDBStorage(
        url=storage_url,
        engine_kwargs={"connect_args": {"timeout": float(timeout_s)}},
    )
    try:
        from sqlalchemy import event

        @event.listens_for(storage.engine, "connect")
        def _set_sqlite_pragmas(dbapi_conn: Any, _conn_record: Any) -> None:
            cur = dbapi_conn.cursor()
            try:
                cur.execute("PRAGMA journal_mode=WAL;")
                cur.execute(f"PRAGMA busy_timeout={int(timeout_s * 1000)};")
                cur.execute("PRAGMA synchronous=NORMAL;")
            finally:
                cur.close()
    except Exception:
        pass
    return storage


class _FallbackTrialRecord:
    """Lightweight FrozenTrial-compatible record for pure-SQLite WAL fallback."""

    def __init__(
        self,
        number: int,
        state: str,
        value: Optional[float],
        params: Dict[str, Any],
        user_attrs: Dict[str, Any],
        intermediate_values: Dict[int, float],
    ) -> None:
        self.number = int(number)
        self.state = str(state)
        self.value = None if value is None else float(value)
        self.params = dict(params)
        self.user_attrs = dict(user_attrs)
        self.intermediate_values = {int(k): float(v) for k, v in intermediate_values.items()}


class _FallbackTrial:
    """Optuna-Trial-compatible wrapper backed by a pure-SQLite WAL study."""

    def __init__(
        self,
        study: "_SQLiteWALStudy",
        number: int,
        seed: int,
        preset_params: Optional[Mapping[str, Any]] = None,
        *,
        min_resource: int = 4,
        reduction_factor: int = 3,
    ) -> None:
        self._study = study
        self.number = int(number)
        self._rng = random.Random(int(seed) + 9973 * int(number))
        self._preset = dict(preset_params or {})
        self.params: Dict[str, Any] = {}
        self.user_attrs: Dict[str, Any] = {}
        self.intermediate_values: Dict[int, float] = {}
        self._min_resource = int(min_resource)
        self._reduction_factor = max(2, int(reduction_factor))
        self._last_step = 0

    def suggest_categorical(self, name: str, choices: Sequence[Any]) -> Any:
        if name in self._preset:
            val = self._preset[name]
        else:
            val = self._rng.choice(list(choices))
        self.params[name] = val
        return val

    def suggest_float(
        self, name: str, low: float, high: float, *, log: bool = False
    ) -> float:
        if name in self._preset:
            val = float(self._preset[name])
        elif log:
            val = float(math.exp(self._rng.uniform(math.log(low), math.log(high))))
        else:
            val = float(self._rng.uniform(low, high))
        self.params[name] = val
        return val

    def set_user_attr(self, key: str, value: Any) -> None:
        self.user_attrs[str(key)] = value

    def report(self, value: float, step: int) -> None:
        self._last_step = int(step)
        self.intermediate_values[int(step)] = float(value)

    def should_prune(self) -> bool:
        step = self._last_step
        if step < self._min_resource:
            return False
        # Evaluate Hyperband-style rungs: min_resource * rf^k
        rung = self._min_resource
        is_rung = False
        while rung <= step:
            if rung == step:
                is_rung = True
                break
            rung *= self._reduction_factor
        if not is_rung:
            return False
        prior_vals = [
            t.intermediate_values[step]
            for t in self._study.trials
            if t.number != self.number
            and step in t.intermediate_values
            and math.isfinite(t.intermediate_values[step])
        ]
        if len(prior_vals) < self._reduction_factor:
            return False
        prior_vals.sort()
        keep_n = max(1, len(prior_vals) // self._reduction_factor)
        threshold = prior_vals[keep_n - 1]
        cur_val = self.intermediate_values.get(step, float("inf"))
        return bool(cur_val > threshold * 1.25)


class _SQLiteWALStudy:
    """Pure-``sqlite3`` WAL fallback study used only when ``optuna`` is not installed."""

    def __init__(
        self,
        study_name: str,
        db_path: Path,
        *,
        seed: int = DEFAULT_SEED,
        min_resource: int = 4,
        reduction_factor: int = 3,
        timeout_s: float = 60.0,
    ) -> None:
        self.study_name = str(study_name)
        self.db_path = Path(db_path).resolve()
        self.seed = int(seed)
        self.min_resource = int(min_resource)
        self.reduction_factor = int(reduction_factor)
        self.timeout_s = float(timeout_s)
        self._stopped = False
        configure_sqlite_wal(self.db_path, timeout_s=self.timeout_s)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=self.timeout_s)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute(f"PRAGMA busy_timeout={int(self.timeout_s * 1000)};")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_schema(self) -> None:
        conn = self._connect()
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS studies (
                    study_name TEXT PRIMARY KEY,
                    direction TEXT NOT NULL,
                    created_utc TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS trials (
                    trial_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    study_name TEXT NOT NULL,
                    number INTEGER NOT NULL,
                    state TEXT NOT NULL,
                    value REAL,
                    params_json TEXT NOT NULL,
                    user_attrs_json TEXT NOT NULL,
                    intermediate_json TEXT NOT NULL,
                    updated_utc TEXT NOT NULL,
                    UNIQUE(study_name, number)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS enqueued_trials (
                    queue_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    study_name TEXT NOT NULL,
                    params_json TEXT NOT NULL,
                    claimed INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            conn.execute(
                "INSERT OR IGNORE INTO studies(study_name, direction, created_utc) VALUES (?, 'MINIMIZE', ?)",
                (self.study_name, datetime.now(timezone.utc).isoformat()),
            )
            conn.commit()
        finally:
            conn.close()

    def enqueue_trial(self, params: Mapping[str, Any]) -> None:
        conn = self._connect()
        try:
            conn.execute(
                "INSERT INTO enqueued_trials(study_name, params_json, claimed) VALUES (?, ?, 0)",
                (self.study_name, json.dumps(dict(params))),
            )
            conn.commit()
        finally:
            conn.close()

    @property
    def trials(self) -> List[_FallbackTrialRecord]:
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT number, state, value, params_json, user_attrs_json, intermediate_json
                FROM trials
                WHERE study_name = ?
                ORDER BY number ASC
                """,
                (self.study_name,),
            ).fetchall()
        finally:
            conn.close()
        out: List[_FallbackTrialRecord] = []
        for num, state, val, pj, uj, ij in rows:
            out.append(
                _FallbackTrialRecord(
                    number=int(num),
                    state=str(state),
                    value=val,
                    params=json.loads(pj) if pj else {},
                    user_attrs=json.loads(uj) if uj else {},
                    intermediate_values={int(k): float(v) for k, v in (json.loads(ij) or {}).items()},
                )
            )
        return out

    @property
    def best_trial(self) -> _FallbackTrialRecord:
        complete = [
            t
            for t in self.trials
            if t.state == "COMPLETE" and t.value is not None and math.isfinite(float(t.value))
        ]
        if not complete:
            raise ValueError("No completed trials in study.")
        return min(complete, key=lambda t: float(t.value))  # type: ignore[arg-type]

    def stop(self) -> None:
        self._stopped = True

    def _claim_next_trial(self) -> Tuple[int, Optional[Dict[str, Any]]]:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT COALESCE(MAX(number), -1) + 1 FROM trials WHERE study_name = ?",
                (self.study_name,),
            ).fetchone()
            next_num = int(row[0])
            qrow = conn.execute(
                """
                SELECT queue_id, params_json FROM enqueued_trials
                WHERE study_name = ? AND claimed = 0
                ORDER BY queue_id ASC LIMIT 1
                """,
                (self.study_name,),
            ).fetchone()
            preset = None
            if qrow is not None:
                conn.execute("UPDATE enqueued_trials SET claimed = 1 WHERE queue_id = ?", (qrow[0],))
                preset = json.loads(qrow[1])
            conn.execute(
                """
                INSERT INTO trials(
                    study_name, number, state, value, params_json, user_attrs_json, intermediate_json, updated_utc
                ) VALUES (?, ?, 'RUNNING', NULL, '{}', '{}', '{}', ?)
                """,
                (self.study_name, next_num, datetime.now(timezone.utc).isoformat()),
            )
            conn.commit()
            return next_num, preset
        finally:
            conn.close()

    def _finalize_trial(
        self,
        trial: _FallbackTrial,
        *,
        state: str,
        value: Optional[float],
    ) -> _FallbackTrialRecord:
        conn = self._connect()
        try:
            conn.execute(
                """
                UPDATE trials
                SET state = ?, value = ?, params_json = ?, user_attrs_json = ?, intermediate_json = ?, updated_utc = ?
                WHERE study_name = ? AND number = ?
                """,
                (
                    state,
                    None if value is None else float(value),
                    json.dumps(trial.params),
                    json.dumps(trial.user_attrs, default=str),
                    json.dumps({str(k): float(v) for k, v in trial.intermediate_values.items()}),
                    datetime.now(timezone.utc).isoformat(),
                    self.study_name,
                    trial.number,
                ),
            )
            conn.commit()
        finally:
            conn.close()
        return _FallbackTrialRecord(
            number=trial.number,
            state=state,
            value=value,
            params=trial.params,
            user_attrs=trial.user_attrs,
            intermediate_values=trial.intermediate_values,
        )

    def optimize(
        self,
        func: Callable[[Any], float],
        *,
        n_trials: int = 1,
        gc_after_trial: bool = True,
        callbacks: Optional[Sequence[Callable[[Any, Any], None]]] = None,
    ) -> None:
        self._stopped = False
        for _ in range(int(n_trials)):
            if self._stopped:
                break
            num, preset = self._claim_next_trial()
            trial = _FallbackTrial(
                self,
                number=num,
                seed=self.seed,
                preset_params=preset,
                min_resource=self.min_resource,
                reduction_factor=self.reduction_factor,
            )
            try:
                val = float(func(trial))
                rec = self._finalize_trial(trial, state="COMPLETE", value=val)
            except _LocalTrialPruned:
                rec = self._finalize_trial(trial, state="PRUNED", value=None)
            except Exception:
                self._finalize_trial(trial, state="FAIL", value=None)
                raise
            finally:
                if gc_after_trial:
                    gc.collect()
            for cb in callbacks or ():
                cb(self, rec)


def _trial_state_name(trial: Any) -> str:
    st = getattr(trial, "state", "")
    return str(getattr(st, "name", st)).upper()


def _load_or_create_study(
    *,
    study_name: str,
    db_path: Path,
    seed: int,
    min_epochs: int,
    max_epochs: int,
    reduction_factor: int,
    journal_path: Optional[Path] = None,
    n_startup_trials: int = 4,
) -> Tuple[Any, bool]:
    """Load or create an Optuna JournalStorage study (or pure-SQLite WAL fallback when Optuna is absent)."""
    try:
        import optuna

        eff_journal = (
            Path(journal_path)
            if journal_path is not None
            else (db_path if str(db_path).endswith(".log") else db_path.with_suffix(".log"))
        )
        storage = create_optuna_journal_storage(eff_journal)
        sampler = optuna.samplers.TPESampler(
            seed=int(seed),
            n_startup_trials=int(n_startup_trials),
            multivariate=True,
        )
        pruner = optuna.pruners.HyperbandPruner(
            min_resource=int(min_epochs),
            max_resource=int(max_epochs),
            reduction_factor=int(reduction_factor),
        )
        study = optuna.create_study(
            study_name=study_name,
            storage=storage,
            direction="minimize",
            sampler=sampler,
            pruner=pruner,
            load_if_exists=True,
        )
        return study, True
    except ImportError:
        study = _SQLiteWALStudy(
            study_name=study_name,
            db_path=db_path,
            seed=int(seed),
            min_resource=int(min_epochs),
            reduction_factor=int(reduction_factor),
            timeout_s=60.0,
        )
        return study, False


# ---------------------------------------------------------------------------
# Matplotlib Plots & `best_hparams.json` Export
# ---------------------------------------------------------------------------


def _save_hpo_matplotlib_plots(
    study: Any,
    runs_dir: Path,
    arch: str,
    using_optuna: bool,
) -> Dict[str, Optional[str]]:
    out_paths: Dict[str, Optional[str]] = {
        "optimization_history": None,
        "param_importances": None,
    }
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return out_paths

    complete_trials = [
        t
        for t in study.trials
        if _trial_state_name(t) == "COMPLETE"
        and t.value is not None
        and np.isfinite(float(t.value))
    ]
    pruned_trials = [t for t in study.trials if _trial_state_name(t) == "PRUNED"]

    if complete_trials:
        nums = [int(t.number) for t in complete_trials]
        vals = [float(t.value) for t in complete_trials]
        best_curve = np.minimum.accumulate(vals)
        fig, ax = plt.subplots(figsize=(8.0, 4.5), dpi=150)
        ax.scatter(nums, vals, color="#1B365D", alpha=0.80, s=36, label="Complete trials")
        ax.plot(nums, best_curve, color="#9F1239", linewidth=2.2, label="Running best J_HPO")
        if pruned_trials:
            valid_p = []
            for pt in pruned_trials:
                iv = getattr(pt, "intermediate_values", None) or {}
                if iv:
                    last_v = float(iv[max(iv)])
                    if np.isfinite(last_v):
                        valid_p.append((int(pt.number), last_v))
            if valid_p:
                ax.scatter(
                    [p[0] for p in valid_p],
                    [p[1] for p in valid_p],
                    color="#64748B",
                    marker="x",
                    alpha=0.65,
                    s=30,
                    label="Pruned trials (last step)",
                )
        ax.set_title(f"Optuna HPO History — {arch} (J_HPO, lower is better)")
        ax.set_xlabel("Trial number")
        ax.set_ylabel("Composite validation objective J_HPO")
        ax.grid(True, alpha=0.3)
        ax.legend(frameon=True)
        fig.tight_layout()
        hist_png = Path(runs_dir) / "optimization_history.png"
        fig.savefig(hist_png, dpi=150)
        plt.close(fig)
        out_paths["optimization_history"] = str(hist_png)

    if using_optuna and len(complete_trials) >= 2:
        try:
            import optuna

            imp = optuna.importance.get_param_importances(study)
            if imp:
                names = list(imp.keys())[::-1]
                scores = [float(imp[k]) for k in names]
                fig, ax = plt.subplots(
                    figsize=(8.0, max(3.6, 0.38 * len(names) + 1.2)), dpi=150
                )
                ax.barh(names, scores, color="#0F766E", alpha=0.88)
                ax.set_title(f"Optuna Hyperparameter Importances — {arch}")
                ax.set_xlabel("Relative importance")
                ax.set_xlim(0.0, max(1.0, max(scores) * 1.1))
                ax.grid(True, axis="x", alpha=0.3)
                fig.tight_layout()
                imp_png = Path(runs_dir) / "param_importances.png"
                fig.savefig(imp_png, dpi=150)
                plt.close(fig)
                out_paths["param_importances"] = str(imp_png)
        except Exception as exc:
            print(f"[HPO WARN] Skipping param_importances.png ({exc})")

    return out_paths


def _export_trials_table_csv(study: Any, out_csv: Path) -> Path:
    """Export all study trials (state, objective, attrs, params) to ``trials_table.csv``."""
    trials = list(study.trials)
    param_keys = sorted({str(k) for t in trials for k in (getattr(t, "params", None) or {}).keys()})
    fieldnames = [
        "trial_number",
        "state",
        "j_hpo",
        "best_epoch",
        "n_params",
        "device",
        "trial_wall_s",
        *param_keys,
    ]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp_csv = out_csv.with_name(f".{out_csv.name}.tmp.{os.getpid()}")
    with tmp_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for t in trials:
            ua = getattr(t, "user_attrs", None) or {}
            params = getattr(t, "params", None) or {}
            row: Dict[str, Any] = {
                "trial_number": int(t.number),
                "state": _trial_state_name(t),
                "j_hpo": "" if t.value is None else float(t.value),
                "best_epoch": ua.get("best_epoch", ""),
                "n_params": ua.get("n_params", ""),
                "device": ua.get("device", ""),
                "trial_wall_s": ua.get("trial_wall_s", ""),
            }
            for pk in param_keys:
                row[pk] = params.get(pk, "")
            writer.writerow(row)
    os.replace(tmp_csv, out_csv)
    return out_csv


def _export_best_hparams_summary(
    *,
    study: Any,
    arch: str,
    study_name: str,
    db_path: Path,
    runs_dir: Path,
    hpo_train_fraction: float,
    locked_batch_size: int,
    watchdog: WatchdogTimer,
    watchdog_paused: bool,
    using_optuna: bool,
    save_plots: bool = True,
    storage_path: Optional[Path] = None,
    eos_loss_mode: str = DEFAULT_EOS_LOSS_MODE,
    eos_rel_tol: float = DEFAULT_EOS_REL_TOL,
    worker_warnings: Optional[Sequence[str]] = None,
) -> Optional[Dict[str, Any]]:
    complete_trials = [
        t
        for t in study.trials
        if _trial_state_name(t) == "COMPLETE"
        and t.value is not None
        and np.isfinite(float(t.value))
    ]
    trials_csv_path = _export_trials_table_csv(study, runs_dir / "trials_table.csv")
    if not complete_trials:
        return None

    best_trial = study.best_trial
    best_hp = dict(best_trial.params)
    best_hp["arch"] = arch
    best_hp.setdefault("weight_decay", float(FIXED_HPO_PARAMS["weight_decay"]))
    best_hp.setdefault("batch_size", int(locked_batch_size))
    best_hp.setdefault("w1", float(FIXED_HPO_PARAMS["w1"]))
    best_hp.setdefault("w4", float(FIXED_HPO_PARAMS["w4"]))
    best_hp.setdefault("w5", float(FIXED_HPO_PARAMS["w5"]))
    best_hp["eos_loss_mode"] = str(eos_loss_mode)
    best_hp["eos_rel_tol"] = float(eos_rel_tol)
    best_hp.setdefault("hist_flow_drop_prob", float(DEFAULT_HIST_FLOW_DROP_PROB))
    best_hp.setdefault("hist_dp_jitter_std", float(DEFAULT_HIST_DP_JITTER_STD))
    best_hp.setdefault("barotropic_mass_skip", bool(DEFAULT_BAROTROPIC_MASS_SKIP))
    best_hp.setdefault("drift_debias_boundary", bool(DEFAULT_DRIFT_DEBIAS_BOUNDARY))
    best_hp.setdefault("l_grad_mask_mode", DEFAULT_L_GRAD_MASK_MODE)
    best_hp.setdefault("l_grad_flow_tol_kg_s", float(DEFAULT_L_GRAD_FLOW_TOL_KG_S))

    plot_paths = (
        _save_hpo_matplotlib_plots(study, runs_dir, arch, using_optuna)
        if save_plots
        else {"optimization_history": None, "param_importances": None}
    )

    eff_storage = Path(storage_path) if storage_path is not None else Path(db_path)
    warn_list = [str(w) for w in (worker_warnings or ())]

    payload: Dict[str, Any] = {
        "schema_version": "sml-optuna-best-hparams-v2.3",
        "spec_id": "SPEC-PIPETWIN-V2.3-FINAL",
        "backend": "optuna_journal" if using_optuna else "sqlite_wal_fallback",
        "arch": arch,
        "study_name": study_name,
        "storage_path": str(eff_storage),
        "storage_db": str(eff_storage),
        "eos_loss_mode": str(eos_loss_mode),
        "eos_rel_tol": float(eos_rel_tol),
        "hist_flow_drop_prob": float(best_hp["hist_flow_drop_prob"]),
        "hist_dp_jitter_std": float(best_hp["hist_dp_jitter_std"]),
        "barotropic_mass_skip": bool(best_hp["barotropic_mass_skip"]),
        "drift_debias_boundary": bool(best_hp["drift_debias_boundary"]),
        "l_grad_mask_mode": str(best_hp["l_grad_mask_mode"]),
        "l_grad_flow_tol_kg_s": float(best_hp["l_grad_flow_tol_kg_s"]),
        "hpo_train_fraction": float(hpo_train_fraction),
        "best_trial_number": int(best_trial.number),
        "best_j_hpo": float(best_trial.value),
        "best_epoch": best_trial.user_attrs.get("best_epoch"),
        "n_params": best_trial.user_attrs.get("n_params"),
        "n_trials_total": int(len(study.trials)),
        "n_complete": int(len(complete_trials)),
        "n_pruned": int(sum(1 for t in study.trials if _trial_state_name(t) == "PRUNED")),
        "watchdog_paused": bool(watchdog_paused),
        "budget_stopped": bool(watchdog_paused),
        "worker_warnings": warn_list,
        "elapsed_session_h": round(float(watchdog.elapsed_hours()), 4),
        "hparams": best_hp,
        "plots": plot_paths,
        "trials_table_csv": str(trials_csv_path),
        "updated_utc": datetime.now(timezone.utc).isoformat(),
    }
    best_path = save_json_atomic(runs_dir / "best_hparams.json", payload)
    summary_path = save_json_atomic(runs_dir / "hpo_summary.json", payload)
    payload["best_hparams_path"] = str(best_path)
    payload["hpo_summary_path"] = str(summary_path)
    return payload


def _count_trials_by_state(study: Any) -> Tuple[int, int, int]:
    """Return ``(n_complete, n_pruned, n_running)`` for a study."""
    n_comp = 0
    n_prun = 0
    n_run = 0
    for t in study.trials:
        st = _trial_state_name(t)
        if st == "COMPLETE":
            n_comp += 1
        elif st == "PRUNED":
            n_prun += 1
        elif st == "RUNNING":
            n_run += 1
    return n_comp, n_prun, n_run


# ---------------------------------------------------------------------------
# Single-Worker & Dual-GPU Parallel Worker Loop
# ---------------------------------------------------------------------------


def _run_worker_trials(
    *,
    worker_id: int,
    device_index: Optional[int],
    arch: str,
    study_name: str,
    db_path: Path,
    assets: Mapping[str, Any],
    work_dir: Path,
    runs_dir: Path,
    config: Mapping[str, Any],
    watchdog: WatchdogTimer,
    mirror: Optional[ArtifactMirror],
    telemetry: Optional[TelemetryNotifier],
    coord_lock: Optional[Any] = None,
    watchdog_event: Optional[Any] = None,
    normalizer: Optional[Any] = None,
    dsti: Optional[Any] = None,
    pvt_table: Optional[Any] = None,
    max_train_steps: Optional[int] = None,
    max_val_batches: Optional[int] = None,
    allow_cpu_fallback: bool = True,
) -> bool:
    """Execute HPO trials on one GPU (or CPU) until target count or watchdog hit.

    Returns ``True`` if this worker stopped because the watchdog fired.
    """
    n_trials_target = int(config["N_TRIALS"])
    min_epochs = int(config["HPO_MIN_EPOCHS"])
    max_epochs = int(config["HPO_MAX_EPOCHS"])
    reduction_factor = int(config["HPO_REDUCTION_FACTOR"])
    hpo_train_fraction = float(config["HPO_TRAIN_FRACTION"])
    hpo_e_start = int(config["HPO_E_START"])
    hpo_e_ramp = int(config["HPO_E_RAMP"])
    grad_every_n = int(config.get("GRAD_EVERY_N_STEPS", 4))
    max_grad_samples = int(config.get("MAX_GRAD_SAMPLES", 32))
    patience = int(config.get("EARLY_STOP_PATIENCE", 12))
    seed = int(config.get("SEED", DEFAULT_SEED))
    locked_batch_size = int(config["BATCH_SIZE"])
    use_compile = bool(config.get("USE_TORCH_COMPILE", False))
    compile_mode = str(config.get("TORCH_COMPILE_MODE", "reduce-overhead"))
    eos_loss_mode = str(config.get("EOS_LOSS_MODE", DEFAULT_EOS_LOSS_MODE))
    eos_rel_tol = float(config.get("EOS_REL_TOL", DEFAULT_EOS_REL_TOL))
    journal_path = Path(config.get("JOURNAL_PATH") or (runs_dir / f"optuna_{arch}.log"))

    if device_index is not None and torch.cuda.is_available():
        torch.cuda.set_device(int(device_index))
    device, amp_dtype, use_scaler = detect_device_and_amp(
        allow_cpu_fallback=allow_cpu_fallback,
        device_index=device_index,
        prefer_fp16=True,
    )
    gpu_tag = f"cuda:{device_index}" if (device.type == "cuda" and device_index is not None) else str(device)

    eff_norm = (
        normalizer
        if normalizer is not None
        else PipelineNormalizer.from_json(
            assets["normalization_path"],
            expected_sha256=assets.get("expected_norm_sha256"),
        )
    )
    eff_dsti = (
        dsti
        if dsti is not None
        else DSTIReconstructor(assets["modal_basis_path"]).to(device)
    )
    eff_pvt = (
        pvt_table
        if pvt_table is not None
        else TorchPVTTable(assets["pvt_path"]).to(device)
    )

    study, using_optuna = _load_or_create_study(
        study_name=study_name,
        db_path=db_path,
        journal_path=journal_path,
        seed=seed + int(worker_id) * 101,
        min_epochs=min_epochs,
        max_epochs=max_epochs,
        reduction_factor=reduction_factor,
    )
    n_c0, n_p0, n_r0 = _count_trials_by_state(study)
    print(
        f"[HPO worker {worker_id} | {gpu_tag}] Ready | target={n_trials_target} | "
        f"done={n_c0} complete + {n_p0} pruned | running={n_r0} | "
        f"elapsed={watchdog.elapsed_hours():.2f}h",
        flush=True,
    )

    def _raise_pruned(msg: str) -> None:
        if using_optuna:
            import optuna

            raise optuna.TrialPruned(msg)
        raise _LocalTrialPruned(msg)

    def _objective(trial: Any) -> float:
        hp = suggest_hparams(trial, arch, batch_size=locked_batch_size)
        seed_everything(seed + int(trial.number))
        model = None
        criterion = None
        trial_t0 = time.perf_counter()
        try:
            base_model = build_model(arch, hp, eff_norm, eff_dsti, pvt_table=eff_pvt).to(device)
            n_params = int(count_parameters(base_model))
            hp_brief = ", ".join(
                f"{k}={v:.2e}" if k == "learning_rate" else (f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}")
                for k, v in hp.items()
                if k not in ("arch", "batch_size", "weight_decay", "w1", "w4", "w5")
            )
            print(
                f"[Trial {trial.number:02d} | {gpu_tag}] START | arch={arch} | "
                f"params={n_params:,} | {hp_brief}",
                flush=True,
            )
            model = maybe_compile_model(
                base_model, enabled=use_compile, mode=compile_mode, device=device
            )
            criterion = PhysicsInformedLoss(
                pvt_table=eff_pvt,
                normalizer=eff_norm,
                w1=float(hp.get("w1", FIXED_HPO_PARAMS["w1"])),
                w2=float(hp["w2"]),
                w3=float(hp["w3"]),
                w4=float(hp.get("w4", FIXED_HPO_PARAMS["w4"])),
                w5=float(hp.get("w5", FIXED_HPO_PARAMS["w5"])),
                e_start=hpo_e_start,
                e_ramp=hpo_e_ramp,
                eos_loss_mode=eos_loss_mode,
                eos_rel_tol=eos_rel_tol,
                grad_every_n_steps=grad_every_n,
                max_grad_samples=max_grad_samples,
                l_grad_mask_mode=str(hp.get("l_grad_mask_mode", DEFAULT_L_GRAD_MASK_MODE)),
                l_grad_flow_tol_kg_s=float(hp.get("l_grad_flow_tol_kg_s", DEFAULT_L_GRAD_FLOW_TOL_KG_S)),
            )
            trial_res = fit_model(
                model=model,
                projection_dir=assets["projection_dir"],
                normalizer=eff_norm,
                criterion=criterion,
                config=config,
                hparams=hp,
                run_dir=runs_dir / "hpo_trials" / f"trial_{trial.number:03d}",
                device=device,
                amp_dtype=amp_dtype,
                use_scaler=use_scaler,
                max_epochs=max_epochs,
                patience=patience,
                resume=False,
                trial=trial,
                max_train_steps=max_train_steps,
                max_val_batches=max_val_batches,
                train_subset_fraction=hpo_train_fraction,
                watchdog=None,
                mirror=None,
                telemetry=None,
                distributed=False,
                rank=0,
                world_size=1,
                exit_on_watchdog=False,
                stage_label="Stage-A",
            )
            trial.set_user_attr("best_epoch", int(trial_res["best_epoch"]))
            trial.set_user_attr("n_params", n_params)
            trial.set_user_attr("train_fraction", hpo_train_fraction)
            trial.set_user_attr("batch_size", locked_batch_size)
            trial.set_user_attr("device", gpu_tag)
            trial.set_user_attr("trial_wall_s", round(time.perf_counter() - trial_t0, 2))
            best_j = float(trial_res["best_j_hpo"])
            if not np.isfinite(best_j):
                _raise_pruned(f"Non-finite best_j_hpo on trial {trial.number}: {best_j}")
            return best_j
        except RuntimeError as exc:
            err_msg = str(exc).lower()
            if "out of memory" in err_msg and device.type == "cuda":
                torch.cuda.empty_cache()
                _raise_pruned(f"CUDA OOM on trial {trial.number}: {exc}")
            if "non-finite" in err_msg:
                _raise_pruned(f"Non-finite training loss on trial {trial.number}: {exc}")
            raise
        finally:
            del model, criterion
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    def _on_trial_end(study_obj: Any, finished_trial: Any) -> None:
        def _sync_and_report() -> None:
            n_comp, n_prun, _ = _count_trials_by_state(study_obj)
            n_fin = n_comp + n_prun
            best_val: Optional[float] = None
            if n_comp > 0:
                try:
                    best_val = float(study_obj.best_trial.value)
                except Exception:
                    best_val = None
            _export_best_hparams_summary(
                study=study_obj,
                arch=arch,
                study_name=study_name,
                db_path=db_path,
                storage_path=journal_path if using_optuna else db_path,
                runs_dir=runs_dir,
                hpo_train_fraction=hpo_train_fraction,
                locked_batch_size=locked_batch_size,
                watchdog=watchdog,
                watchdog_paused=False,
                using_optuna=using_optuna,
                save_plots=False,
                eos_loss_mode=eos_loss_mode,
                eos_rel_tol=eos_rel_tol,
            )
            if mirror is not None:
                mirror.sync(reason=f"hpo_trial_{int(finished_trial.number):02d}")
            t_state = _trial_state_name(finished_trial)
            t_val_s = (
                f"{float(finished_trial.value):.4f}"
                if finished_trial.value is not None and np.isfinite(float(finished_trial.value))
                else "n/a"
            )
            best_s = f"{best_val:.4f}" if best_val is not None and np.isfinite(best_val) else "n/a"
            t_wall = finished_trial.user_attrs.get("trial_wall_s")
            wall_s = f" | wall={float(t_wall):.1f}s" if t_wall is not None else ""
            print(
                f"[Trial {int(finished_trial.number):02d} | {gpu_tag}] {t_state} | "
                f"J_HPO={t_val_s} | best={best_s} | progress={n_fin}/{n_trials_target} "
                f"({n_comp} complete, {n_prun} pruned){wall_s} | elapsed={watchdog.elapsed_hours():.2f}h",
                flush=True,
            )
            if telemetry is not None:
                telemetry.send_hpo_heartbeat(
                    arch=arch,
                    trial_number=int(finished_trial.number),
                    n_finished=n_fin,
                    n_target=n_trials_target,
                    trial_j_hpo=finished_trial.value,
                    best_j_hpo=best_val,
                    state=t_state,
                    elapsed_h=watchdog.elapsed_hours(),
                    gpu_id=gpu_tag,
                )
            worker_logger = StructuredRunLogger(
                runs_dir,
                kernel=str(config.get("KERNEL_SLUG", f"pipetwin-v4-1-hpo-{arch_to_slug(arch)}")),
                arch=arch,
            )
            worker_logger.log_event(
                "stage_a_trial",
                {
                    "trial_number": int(finished_trial.number),
                    "state": t_state,
                    "j_hpo": finished_trial.value,
                    "best_j_hpo": best_val,
                    "n_finished": int(n_fin),
                    "n_target": int(n_trials_target),
                    "gpu_id": gpu_tag,
                },
                wall_s=float(t_wall) if t_wall is not None else None,
            )

        if coord_lock is not None:
            with coord_lock:
                _sync_and_report()
        else:
            _sync_and_report()

    worker_watchdog_hit = False
    while True:
        # Watchdog check BEFORE every single trial (SPEC-KAGGLE-TRAIN-V1.0)
        if watchdog.should_stop() or (watchdog_event is not None and watchdog_event.is_set()):
            worker_watchdog_hit = True
            if watchdog_event is not None:
                watchdog_event.set()
            break

        # Atomically verify remaining trial budget before claiming a trial
        def _has_budget() -> bool:
            n_comp, n_prun, n_run = _count_trials_by_state(study)
            return (n_comp + n_prun + n_run) < n_trials_target

        if coord_lock is not None:
            with coord_lock:
                if not _has_budget():
                    break
        else:
            if not _has_budget():
                break

        study.optimize(
            _objective,
            n_trials=1,
            gc_after_trial=True,
            callbacks=[_on_trial_end],
        )

    return worker_watchdog_hit


def _parallel_gpu_hpo_worker_entry(
    worker_id: int,
    device_index: Optional[int],
    payload: Dict[str, Any],
    coord_lock: Any,
    watchdog_event: Any,
) -> None:
    """Spawned subprocess entry point for one GPU worker (`cuda:0` or `cuda:1`)."""
    _configure_live_stdio()
    stagger_s = float(payload.get("worker_stagger_s", 3.0))
    if int(worker_id) > 0 and stagger_s > 0.0:
        time.sleep(float(worker_id) * stagger_s)
    arch = str(payload["arch"])
    work_dir = Path(payload["work_dir"])
    runs_dir = Path(payload["runs_dir"])
    watchdog = WatchdogTimer(
        max_hours=float(payload["max_session_hours"]),
        start_time=float(payload["session_start"]),
    )
    mirror = (
        ArtifactMirror(arch=arch, work_dir=work_dir, enabled=bool(payload["enable_mirror"]))
        if payload.get("enable_mirror")
        else None
    )
    telemetry = (
        TelemetryNotifier(enabled=bool(payload["enable_telemetry"]))
        if payload.get("enable_telemetry")
        else None
    )
    _run_worker_trials(
        worker_id=worker_id,
        device_index=device_index,
        arch=arch,
        study_name=str(payload["study_name"]),
        db_path=Path(payload["db_path"]),
        assets=payload["assets"],
        work_dir=work_dir,
        runs_dir=runs_dir,
        config=payload["config"],
        watchdog=watchdog,
        mirror=mirror,
        telemetry=telemetry,
        coord_lock=coord_lock,
        watchdog_event=watchdog_event,
        max_train_steps=payload.get("max_train_steps"),
        max_val_batches=payload.get("max_val_batches"),
        allow_cpu_fallback=bool(payload.get("allow_cpu_fallback", False)),
    )


# ---------------------------------------------------------------------------
# High-Level Optuna HPO Orchestrator & Kaggle Kernel Entry Point
# ---------------------------------------------------------------------------


def run_optuna_hpo(
    arch: str,
    assets: Mapping[str, Any],
    work_dir: Union[str, Path],
    *,
    config: Optional[Mapping[str, Any]] = None,
    normalizer: Optional[Any] = None,
    dsti: Optional[Any] = None,
    pvt_table: Optional[Any] = None,
    watchdog: Optional[WatchdogTimer] = None,
    mirror: Optional[ArtifactMirror] = None,
    telemetry: Optional[TelemetryNotifier] = None,
    num_gpu_workers: Optional[int] = None,
    max_train_steps: Optional[int] = None,
    max_val_batches: Optional[int] = None,
    allow_cpu_fallback: bool = True,
    exit_on_watchdog: bool = True,
) -> Dict[str, Any]:
    """Run resumable JournalStorage Stage-A HPO (2x parallel GPU workers on 2x T4, else single)."""
    _configure_live_stdio()
    arch_norm = normalize_arch(arch)
    work_path = Path(work_dir)
    runs_dir = resolve_runs_dir(work_path)
    runs_dir.mkdir(parents=True, exist_ok=True)
    db_path = (runs_dir / f"optuna_{arch_norm}.db").resolve()
    journal_path = (runs_dir / f"optuna_{arch_norm}.log").resolve()

    eff_cfg: Dict[str, Any] = {
        "ACTIVE_ARCH": arch_norm,
        "PROJECTION_TAG": "proj_1h_lh13_lf168_modal_scada",
        "N_TRIALS": 12,
        "HPO_MIN_EPOCHS": 6,
        "HPO_MAX_EPOCHS": 18,
        "HPO_REDUCTION_FACTOR": 3,
        "HPO_TRAIN_FRACTION": 0.50,
        "HPO_E_START": 3,
        "HPO_E_RAMP": 5,
        "EOS_LOSS_MODE": DEFAULT_EOS_LOSS_MODE,
        "EOS_REL_TOL": DEFAULT_EOS_REL_TOL,
        "WORKER_STAGGER_S": 3.0,
        "EARLY_STOP_PATIENCE": 12,
        "GRAD_EVERY_N_STEPS": 4,
        "MAX_GRAD_SAMPLES": 32,
        "GRAD_CLIP_NORM": 1.0,
        "BATCH_SIZE": 256 if torch.cuda.is_available() else 128,
        "EVAL_BATCH_SIZE": 256,
        "NUM_WORKERS": 2 if torch.cuda.is_available() else 0,
        "PREFETCH_FACTOR": 4,
        "PRELOAD_RAM": False,
        "SHUFFLE_BUFFER_SIZE": 4096,
        "USE_TORCH_COMPILE": False,
        "TORCH_COMPILE_MODE": "reduce-overhead",
        "SEED": DEFAULT_SEED,
        "MAX_SESSION_HOURS": DEFAULT_MAX_SESSION_HOURS,
    }
    if config:
        eff_cfg.update(dict(config))
    eff_cfg["ACTIVE_ARCH"] = arch_norm
    eff_cfg["JOURNAL_PATH"] = str(journal_path)
    eos_loss_mode = str(eff_cfg.get("EOS_LOSS_MODE", DEFAULT_EOS_LOSS_MODE))
    eos_rel_tol = float(eff_cfg.get("EOS_REL_TOL", DEFAULT_EOS_REL_TOL))

    eff_watchdog = (
        watchdog
        if watchdog is not None
        else WatchdogTimer(max_hours=float(eff_cfg["MAX_SESSION_HOURS"]))
    )

    study_name = resolve_optuna_study_name(
        arch_norm,
        projection_tag=str(eff_cfg["PROJECTION_TAG"]),
        hpo_train_fraction=float(eff_cfg["HPO_TRAIN_FRACTION"]),
        study_suffix=eff_cfg.get("OPTUNA_STUDY_SUFFIX"),
    )

    # Parent-only storage initialization & seeded trial enqueue prior to spawning workers
    study, using_optuna = _load_or_create_study(
        study_name=study_name,
        db_path=db_path,
        journal_path=journal_path,
        seed=int(eff_cfg["SEED"]),
        min_epochs=int(eff_cfg["HPO_MIN_EPOCHS"]),
        max_epochs=int(eff_cfg["HPO_MAX_EPOCHS"]),
        reduction_factor=int(eff_cfg["HPO_REDUCTION_FACTOR"]),
    )
    if len(study.trials) == 0 and arch_norm in SEEDED_DEFAULT_TRIALS:
        for seed_hp in SEEDED_DEFAULT_TRIALS[arch_norm]:
            study.enqueue_trial(dict(seed_hp))

    n_trials_target = int(eff_cfg["N_TRIALS"])
    n_comp_init, n_prun_init, _ = _count_trials_by_state(study)
    n_finished_init = n_comp_init + n_prun_init
    n_remaining = max(0, n_trials_target - n_finished_init)

    n_cuda = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
    if num_gpu_workers is None:
        eff_workers = min(2, n_cuda) if n_cuda >= 2 else 1
    elif n_cuda > 0:
        eff_workers = max(1, min(int(num_gpu_workers), n_cuda))
    elif allow_cpu_fallback:
        eff_workers = max(1, int(num_gpu_workers))
    else:
        eff_workers = 1
    use_parallel = eff_workers >= 2 and n_remaining >= 2 and (n_cuda >= 2 or allow_cpu_fallback)
    active_storage_path = journal_path if using_optuna else db_path

    print("=" * 78, flush=True)
    print(
        f" STAGE-A HPO ({arch_norm}) | backend={'optuna_journal' if using_optuna else 'sqlite_wal_fallback'} | "
        f"storage={active_storage_path}",
        flush=True,
    )
    print(
        f" Study={study_name} | target={n_trials_target} | done={n_finished_init} | "
        f"remaining={n_remaining} | workers={eff_workers} "
        f"({'cuda:0+cuda:1' if (use_parallel and n_cuda >= 2) else ('cpu_parallel' if use_parallel else ('cuda:0' if n_cuda > 0 else 'cpu'))})",
        flush=True,
    )
    print(
        f" Multi-Fidelity: train_frac={eff_cfg['HPO_TRAIN_FRACTION']:.2f} (val=1.00) | "
        f"Hyperband(min={eff_cfg['HPO_MIN_EPOCHS']}, max={eff_cfg['HPO_MAX_EPOCHS']}, "
        f"rf={eff_cfg['HPO_REDUCTION_FACTOR']}) | "
        f"warmup(e_start={eff_cfg['HPO_E_START']}, e_ramp={eff_cfg['HPO_E_RAMP']}) | "
        f"eos={eos_loss_mode} (tol={eos_rel_tol})",
        flush=True,
    )
    print("=" * 78, flush=True)

    struct_logger = StructuredRunLogger(
        runs_dir,
        kernel=str(eff_cfg.get("KERNEL_SLUG", f"pipetwin-v4-1-hpo-{arch_to_slug(arch_norm)}")),
        arch=arch_norm,
    )
    struct_logger.write_run_manifest(
        eff_cfg,
        dataset_sha256=assets.get("expected_norm_sha256"),
        extra={
            "stage": "Stage-A",
            "study_name": study_name,
            "backend": "optuna_journal" if using_optuna else "sqlite_wal_fallback",
            "barotropic_mass_skip": bool(DEFAULT_BAROTROPIC_MASS_SKIP),
            "hist_flow_drop_prob": float(DEFAULT_HIST_FLOW_DROP_PROB),
            "hist_dp_jitter_std": float(DEFAULT_HIST_DP_JITTER_STD),
        },
    )

    watchdog_paused = False
    bad_workers: List[Tuple[str, Any]] = []
    if n_remaining > 0:
        if eff_watchdog.should_stop():
            watchdog_paused = True
        elif use_parallel:
            pkg_parent_raw = Path(__file__).parent.parent
            pkg_parent = str(
                pkg_parent_raw
                if (pkg_parent_raw / "pipetwin_train" / "__init__.py").is_file()
                else Path(__file__).resolve().parent.parent
            )
            cur_pp = os.environ.get("PYTHONPATH", "")
            pp_parts = [p for p in cur_pp.split(os.pathsep) if p]
            if pkg_parent not in pp_parts:
                os.environ["PYTHONPATH"] = os.pathsep.join([pkg_parent, *pp_parts]) if pp_parts else pkg_parent
            ctx = mp.get_context("spawn")
            coord_lock = ctx.Lock()
            watchdog_event = ctx.Event()
            serializable_assets = {
                k: (str(v) if isinstance(v, Path) else v) for k, v in assets.items()
            }
            worker_payload = {
                "arch": arch_norm,
                "study_name": study_name,
                "db_path": str(db_path),
                "journal_path": str(journal_path),
                "work_dir": str(work_path),
                "runs_dir": str(runs_dir),
                "assets": serializable_assets,
                "config": dict(eff_cfg),
                "max_session_hours": eff_watchdog.max_hours,
                "session_start": eff_watchdog.start_time,
                "enable_mirror": bool(mirror.enabled) if mirror is not None else False,
                "enable_telemetry": bool(telemetry.enabled) if telemetry is not None else False,
                "max_train_steps": max_train_steps,
                "max_val_batches": max_val_batches,
                "worker_stagger_s": float(eff_cfg.get("WORKER_STAGGER_S", 3.0)),
                "allow_cpu_fallback": bool(allow_cpu_fallback and n_cuda == 0),
            }
            procs = [
                ctx.Process(
                    target=_parallel_gpu_hpo_worker_entry,
                    args=(wid, wid if n_cuda >= 2 else None, worker_payload, coord_lock, watchdog_event),
                    name=f"hpo_{arch_norm}_gpu{wid}",
                )
                for wid in range(eff_workers)
            ]
            for p in procs:
                p.start()
            for p in procs:
                p.join()
            bad_workers = [(p.name, p.exitcode) for p in procs if p.exitcode not in (0, None)]
            watchdog_paused = bool(watchdog_event.is_set() or eff_watchdog.should_stop())
        else:
            watchdog_paused = _run_worker_trials(
                worker_id=0,
                device_index=0 if n_cuda > 0 else None,
                arch=arch_norm,
                study_name=study_name,
                db_path=db_path,
                assets=assets,
                work_dir=work_path,
                runs_dir=runs_dir,
                config=eff_cfg,
                watchdog=eff_watchdog,
                mirror=mirror,
                telemetry=telemetry,
                normalizer=normalizer,
                dsti=dsti,
                pvt_table=pvt_table,
                max_train_steps=max_train_steps,
                max_val_batches=max_val_batches,
                allow_cpu_fallback=allow_cpu_fallback,
            )
    else:
        print(f"[HPO RESUME] All {n_trials_target} target trials already finished; reusing study.", flush=True)

    # Reload latest study state from JournalStorage (or fallback DB)
    study_final, using_optuna = _load_or_create_study(
        study_name=study_name,
        db_path=db_path,
        journal_path=journal_path,
        seed=int(eff_cfg["SEED"]),
        min_epochs=int(eff_cfg["HPO_MIN_EPOCHS"]),
        max_epochs=int(eff_cfg["HPO_MAX_EPOCHS"]),
        reduction_factor=int(eff_cfg["HPO_REDUCTION_FACTOR"]),
    )
    n_comp_end, n_prun_end, _ = _count_trials_by_state(study_final)

    worker_warnings: List[str] = []
    if bad_workers:
        if n_comp_end >= 1:
            worker_warnings = [f"{name}:exitcode={code}" for name, code in bad_workers]
            print(
                f"[WARN] Parallel HPO GPU worker(s) exited with non-zero status: {bad_workers} "
                f"— recovering {n_comp_end} complete + {n_prun_end} pruned trial(s) and exporting outputs cleanly.",
                flush=True,
            )
        else:
            raise RuntimeError(
                f"Parallel HPO GPU worker(s) exited with non-zero status ({bad_workers}) and 0 completed trials."
            )

    summary = _export_best_hparams_summary(
        study=study_final,
        arch=arch_norm,
        study_name=study_name,
        db_path=db_path,
        storage_path=journal_path if using_optuna else db_path,
        runs_dir=runs_dir,
        hpo_train_fraction=float(eff_cfg["HPO_TRAIN_FRACTION"]),
        locked_batch_size=int(eff_cfg["BATCH_SIZE"]),
        watchdog=eff_watchdog,
        watchdog_paused=watchdog_paused,
        using_optuna=using_optuna,
        save_plots=True,
        eos_loss_mode=eos_loss_mode,
        eos_rel_tol=eos_rel_tol,
        worker_warnings=worker_warnings,
    )

    if watchdog_paused:
        struct_logger.log_event(
            "stage_a_watchdog_paused",
            {
                "n_complete": int(n_comp_end),
                "n_pruned": int(n_prun_end),
                "n_target": int(n_trials_target),
                "best_j_hpo": summary.get("best_j_hpo") if summary is not None else None,
            },
            wall_s=round(float(eff_watchdog.elapsed_hours()) * 3600.0, 2),
        )
        write_sha256_manifest(
            runs_dir, manifest_path=struct_logger.logs_dir / "sha256_manifest.txt"
        )
        eff_watchdog.check_and_pause(
            arch=arch_norm,
            stage="Stage-A",
            mirror=mirror,
            telemetry=telemetry,
            resume_hint=f"completed={n_comp_end + n_prun_end}/{n_trials_target} trials",
            exit_process=exit_on_watchdog,
        )
        if summary is not None:
            return summary
        return {
            "arch": arch_norm,
            "study_name": study_name,
            "storage_path": str(active_storage_path),
            "storage_db": str(active_storage_path),
            "eos_loss_mode": eos_loss_mode,
            "eos_rel_tol": eos_rel_tol,
            "watchdog_paused": True,
            "n_complete": n_comp_end,
            "n_pruned": n_prun_end,
        }

    if summary is None:
        raise RuntimeError(
            f"Study '{study_name}' has 0 completed trials; cannot export best_hparams.json."
        )

    if worker_warnings:
        if mirror is not None:
            mirror.sync(reason="hpo_completed_with_warn")
        if telemetry is not None:
            telemetry.send_completed(
                arch=arch_norm,
                stage="Stage-A",
                status="COMPLETED_WITH_WARN",
                best_j_hpo=summary.get("best_j_hpo"),
                elapsed_h=eff_watchdog.elapsed_hours(),
                extra=f"trials={summary.get('n_complete', 0)}/{n_trials_target}; warn={','.join(worker_warnings)}",
            )

    print(
        f"[HPO PASS] Best trial #{summary['best_trial_number']} | "
        f"J_HPO={summary['best_j_hpo']:.4f} | "
        f"complete={summary['n_complete']}/{n_trials_target} | "
        f"saved -> {summary['best_hparams_path']}",
        flush=True,
    )
    struct_logger.log_event(
        "stage_a_summary",
        {
            "best_trial_number": summary.get("best_trial_number"),
            "best_j_hpo": summary.get("best_j_hpo"),
            "n_complete": summary.get("n_complete"),
            "n_pruned": summary.get("n_pruned"),
            "watchdog_paused": bool(watchdog_paused),
        },
        wall_s=round(float(eff_watchdog.elapsed_hours()) * 3600.0, 2),
    )
    write_sha256_manifest(
        runs_dir, manifest_path=struct_logger.logs_dir / "sha256_manifest.txt"
    )
    return summary


def run_hpo_kernel(
    arch: str,
    *,
    data_dir: Optional[Union[str, Path]] = None,
    work_dir: Optional[Union[str, Path]] = None,
    projection_tag: Optional[str] = None,
    input_root: Optional[Union[str, Path]] = None,
    n_trials: Optional[int] = None,
    hpo_min_epochs: Optional[int] = None,
    hpo_max_epochs: Optional[int] = None,
    hpo_reduction_factor: Optional[int] = None,
    hpo_train_fraction: Optional[float] = None,
    hpo_e_start: Optional[int] = None,
    hpo_e_ramp: Optional[int] = None,
    batch_size: Optional[int] = None,
    eval_batch_size: Optional[int] = None,
    num_workers: Optional[int] = None,
    seed: Optional[int] = None,
    max_session_hours: Optional[float] = None,
    max_train_steps: Optional[int] = None,
    max_val_batches: Optional[int] = None,
    num_gpu_workers: Optional[int] = None,
    allow_cpu_fallback: Optional[bool] = None,
    enable_mirror: Optional[bool] = None,
    enable_telemetry: Optional[bool] = None,
    kernel_slug: Optional[str] = None,
    session_start: Optional[float] = None,
    exit_on_watchdog: bool = True,
) -> Dict[str, Any]:
    """Top-level entry point for the 4 Kaggle ``hpo_<arch>`` kernels."""
    arch_norm = normalize_arch(arch)
    arch_slug = arch_to_slug(arch_norm)
    eff_work_dir = resolve_default_work_dir(work_dir)
    runs_dir = resolve_runs_dir(eff_work_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    eff_input_root = Path(
        input_root
        if input_root is not None
        else _env_str("PIPETWIN_INPUT_ROOT", "/kaggle/input")
    )
    eff_slug = (
        kernel_slug
        if kernel_slug is not None
        else _env_str("PIPETWIN_KERNEL_SLUG", f"pipetwin-v4-1-hpo-{arch_slug}")
    )
    eff_proj_tag = (
        projection_tag
        if projection_tag is not None
        else _env_str("PIPETWIN_PROJECTION_TAG", "proj_1h_lh13_lf168_modal_scada")
    )
    eff_max_hours = (
        float(max_session_hours)
        if max_session_hours is not None
        else _env_float("PIPETWIN_MAX_SESSION_HOURS", DEFAULT_MAX_SESSION_HOURS)
    )
    eff_allow_cpu = (
        bool(allow_cpu_fallback)
        if allow_cpu_fallback is not None
        else _env_bool("PIPETWIN_ALLOW_CPU_FALLBACK", not is_kaggle_env())
    )
    eff_enable_mirror = (
        bool(enable_mirror)
        if enable_mirror is not None
        else _env_bool("PIPETWIN_ENABLE_MIRROR", True)
    )
    eff_enable_telemetry = (
        bool(enable_telemetry)
        if enable_telemetry is not None
        else _env_bool("PIPETWIN_ENABLE_TELEMETRY", True)
    )

    watchdog = WatchdogTimer(max_hours=eff_max_hours, start_time=session_start)
    telemetry = TelemetryNotifier(enabled=eff_enable_telemetry)

    try:
        restore_info = restore_dual_layer(
            arch=arch_norm,
            work_dir=eff_work_dir,
            input_root=eff_input_root,
            kernel_slug=eff_slug,
            enable_mirror=eff_enable_mirror,
        )
        mirror: ArtifactMirror = restore_info["mirror"]

        assets = discover_projection_assets(
            data_root=data_dir,
            projection_tag=eff_proj_tag,
            input_root=eff_input_root,
            require_all_splits=False,
        )

        eff_n_trials = (
            int(n_trials) if n_trials is not None else _env_int("PIPETWIN_N_TRIALS", 12)
        )
        eff_batch = (
            int(batch_size)
            if batch_size is not None
            else _env_int("PIPETWIN_BATCH_SIZE", 256 if torch.cuda.is_available() else 128)
        )
        eff_eval_batch = (
            int(eval_batch_size)
            if eval_batch_size is not None
            else _env_int("PIPETWIN_EVAL_BATCH_SIZE", max(eff_batch, 256))
        )
        eff_num_workers = (
            int(num_workers)
            if num_workers is not None
            else _env_int("PIPETWIN_NUM_WORKERS", 2 if torch.cuda.is_available() else 0)
        )
        hpo_cfg: Dict[str, Any] = {
            "ACTIVE_ARCH": arch_norm,
            "KERNEL_SLUG": eff_slug,
            "PROJECTION_TAG": eff_proj_tag,
            "N_TRIALS": eff_n_trials,
            "HPO_MIN_EPOCHS": int(hpo_min_epochs)
            if hpo_min_epochs is not None
            else _env_int("PIPETWIN_HPO_MIN_EPOCHS", 6),
            "HPO_MAX_EPOCHS": int(hpo_max_epochs)
            if hpo_max_epochs is not None
            else _env_int("PIPETWIN_HPO_MAX_EPOCHS", 18),
            "HPO_REDUCTION_FACTOR": int(hpo_reduction_factor)
            if hpo_reduction_factor is not None
            else _env_int("PIPETWIN_HPO_REDUCTION_FACTOR", 3),
            "HPO_TRAIN_FRACTION": float(hpo_train_fraction)
            if hpo_train_fraction is not None
            else _env_float("PIPETWIN_HPO_TRAIN_FRACTION", 0.50),
            "HPO_E_START": int(hpo_e_start)
            if hpo_e_start is not None
            else _env_int("PIPETWIN_HPO_E_START", 3),
            "HPO_E_RAMP": int(hpo_e_ramp)
            if hpo_e_ramp is not None
            else _env_int("PIPETWIN_HPO_E_RAMP", 5),
            "BATCH_SIZE": eff_batch,
            "EVAL_BATCH_SIZE": eff_eval_batch,
            "NUM_WORKERS": eff_num_workers,
            "SEED": int(seed) if seed is not None else _env_int("PIPETWIN_SEED", DEFAULT_SEED),
            "MAX_SESSION_HOURS": eff_max_hours,
        }

        # Pre-flight PVT parity gate (< 1e-4 vs dataset m0_eos)
        device_check, _, _ = detect_device_and_amp(
            allow_cpu_fallback=eff_allow_cpu, prefer_fp16=True
        )
        pvt_check = TorchPVTTable(assets["pvt_path"]).to(device_check)
        verify_pvt_parity(
            assets["projection_dir"],
            pvt_check,
            modal_basis_path=assets["modal_basis_path"],
            device=device_check,
            tol=1.0e-4,
            max_checked=64,
            split="train",
        )

        # Inspect resumed trial count for Session Start telemetry
        journal_path = runs_dir / f"optuna_{arch_norm}.log"
        db_path = runs_dir / f"optuna_{arch_norm}.db"
        resumed_str = "fresh"
        if journal_path.is_file() and journal_path.stat().st_size > 0:
            try:
                st_name = resolve_optuna_study_name(
                    arch_norm,
                    projection_tag=eff_proj_tag,
                    hpo_train_fraction=float(hpo_cfg["HPO_TRAIN_FRACTION"]),
                )
                st_probe, _ = _load_or_create_study(
                    study_name=st_name,
                    db_path=db_path,
                    journal_path=journal_path,
                    seed=int(hpo_cfg["SEED"]),
                    min_epochs=int(hpo_cfg["HPO_MIN_EPOCHS"]),
                    max_epochs=int(hpo_cfg["HPO_MAX_EPOCHS"]),
                    reduction_factor=int(hpo_cfg["HPO_REDUCTION_FACTOR"]),
                )
                n_c_p, n_p_p, _ = _count_trials_by_state(st_probe)
                if (n_c_p + n_p_p) > 0:
                    resumed_str = f"resumed {n_c_p + n_p_p}/{eff_n_trials} trials (journal)"
            except Exception:
                resumed_str = "resumed journal"
        elif db_path.is_file():
            try:
                conn = sqlite3.connect(str(db_path), timeout=10.0)
                try:
                    cur = conn.execute(
                        "SELECT COUNT(*) FROM trials WHERE state IN ('COMPLETE', 'PRUNED')"
                    )
                    n_prev = int(cur.fetchone()[0])
                    if n_prev > 0:
                        resumed_str = f"resumed {n_prev}/{eff_n_trials} trials"
                finally:
                    conn.close()
            except Exception:
                resumed_str = "resumed db"

        telemetry.send_session_start(
            arch=arch_norm,
            stage="Stage-A",
            kernel_slug=eff_slug,
            gpus=describe_hardware(),
            resumed_info=resumed_str,
        )

        summary = run_optuna_hpo(
            arch=arch_norm,
            assets=assets,
            work_dir=eff_work_dir,
            config=hpo_cfg,
            watchdog=watchdog,
            mirror=mirror,
            telemetry=telemetry,
            num_gpu_workers=num_gpu_workers,
            max_train_steps=max_train_steps,
            max_val_batches=max_val_batches,
            allow_cpu_fallback=eff_allow_cpu,
            exit_on_watchdog=exit_on_watchdog,
        )

        if not summary.get("watchdog_paused") and not summary.get("worker_warnings"):
            mirror.sync(reason="hpo_completed")
            telemetry.send_completed(
                arch=arch_norm,
                stage="Stage-A",
                best_j_hpo=summary.get("best_j_hpo"),
                elapsed_h=watchdog.elapsed_hours(),
                extra=f"trials={summary.get('n_complete', 0)}/{eff_n_trials}",
            )

        return summary
    except SystemExit:
        raise
    except Exception as exc:
        telemetry.send_error(
            arch=arch_norm,
            stage="Stage-A",
            error=exc,
            elapsed_h=watchdog.elapsed_hours(),
        )
        raise


__all__ = [
    "FIXED_HPO_PARAMS",
    "SEARCH_SPACES",
    "SEEDED_DEFAULT_TRIALS",
    "SHARED_PHYSICS_WEIGHT_SPACE",
    "configure_sqlite_wal",
    "create_optuna_journal_storage",
    "resolve_optuna_study_name",
    "run_hpo_kernel",
    "run_optuna_hpo",
    "suggest_hparams",
]
