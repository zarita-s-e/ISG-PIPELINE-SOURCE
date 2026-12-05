"""Automated regression verification tests for archived ``archive/legacy_notebooks/colab_gpu_train_hpo_v4_1.ipynb``.

Superseded for active GPU training/HPO by ``SPEC-KAGGLE-TRAIN-V1.0`` (``kaggle/`` and
``tests/kaggle/``), retained here to preserve regression coverage of the archived
``SPEC-COLAB-TRAIN-HPO-V1.0`` 12-cell notebook:
1. Valid ``nbformat`` v4.5 JSON structure, exact 12 ``(cell-k-md, cell-k-code)`` pairs,
   self-contained mandate (zero ``git clone`` or local repo imports), and clean AST parse.
2. Isolated execution of all 12 cells on CPU without ``optuna``/``nbformat`` installed,
   ``PipelineNormalizer`` bijection & SHA-256 check, ``ParquetShardDataset`` streaming on
   Pilot-128, ``TorchPVTTable`` parity gate (``< 1e-4``), and ``DSTIReconstructor`` check.
3. 2-step CPU forward/backward smoke test across all 4 architectures
   (``pi_gru``, ``pi_lstm``, ``fno_film``, ``transformer``) with all 5 ``PhysicsInformedLoss``
   terms active (``alpha_warm == 1.0``, including steady-window ``L_grad``).
4. 2-iteration L-BFGS ``OnlineMHEEvaluator`` (cold-start + warm-start, ``strong_wolfe``)
   and ``TwoLayerCUSUM`` + ``inject_synthetic_sensor_fault`` freeze-and-shadow isolation.
5. Optuna ``suggest_hparams`` §5.2 bounds check, ``predictions_eval.parquet`` Arrow schema
   (``sml-predictions-eval-v4.1``), ``eval_scorecard.json`` Gate C.4 schema, and end-to-end
   ``eda_studio`` Tab 5 round-trip scoring against Pilot-128.
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import importlib.util
import inspect
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from torch.utils.data import IterableDataset

from eda_studio.diagnostics import evaluate_eval_predictions_scorecard
from eda_studio.io_layer import discover_eval_runs, load_eval_predictions_table

# ==============================================================================
# Paths & Locked Specification Constants
# ==============================================================================

REPO_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK_PATH = REPO_ROOT / "archive" / "legacy_notebooks" / "colab_gpu_train_hpo_v4_1.ipynb"
PILOT_PROJ_DIR = (
    REPO_ROOT / "data" / "projections" / "pool-v4.1-pilot__proj_1h_lh13_lf168_modal_scada"
)
DIST_KAGGLE_PVT_PATH = REPO_ROOT / "dist_kaggle" / "prod8k_scada" / "gerg2008_pvt_50x50_33ec2b8c.npz"
DIST_PVT_PATH = REPO_ROOT / "dist_colab" / "gerg2008_pvt_50x50_33ec2b8c.npz"
FALLBACK_PVT_PATH = (
    REPO_ROOT
    / "lookup_tables"
    / "gas_properties_mixture_Methane_96.4pct_Nitrogen_2.2pct_Ethane_1.2pct_table.npz"
)

EXPECTED_ARCHS: Tuple[str, ...] = ("pi_gru", "pi_lstm", "fno_film", "transformer")
EVAL_SPLITS: Tuple[str, ...] = (
    "val",
    "test",
    "ood_v4_0_amplitude",
    "ood_v4_0_corner_mhe",
    "ood_v4_0_functional_zeroshot",
)
WINDOW_CLASSES: Tuple[str, ...] = ("steady_state", "mild_transient", "heavy_transient")
GATE_C4_BASELINES: Tuple[str, ...] = (
    "persistence",
    "causal_steady_weymouth",
    "damped_linear_extrap",
)
FORBIDDEN_LOCAL_IMPORTS: Tuple[str, ...] = ("data_generation", "engine", "eda_studio")
NBFORMAT_ID_RE = re.compile(r"^[a-zA-Z0-9-_]{1,64}$")

REQUIRED_BATCH_TENSOR_SHAPES: Dict[str, Tuple[int, ...]] = {
    "X_hist": (13, 6),
    "P_0_ends": (2,),
    "U_fut": (168, 4),
    "theta": (3,),
    "P_ends_fut": (168, 2),
    "mode_dP_bar": (168, 1),
    "mode_psi": (168, 38),
    "delta_F_seg": (168, 39),
    "m0_eos": (1,),
    "linepack_kg": (168, 1),
    "a_tau": (),
    "t0_s": (),
}

REQUIRED_MODEL_OUTPUT_SHAPES: Dict[str, Tuple[int, ...]] = {
    "P_ends_fut": (168, 2),
    "mode_dP_bar": (168, 1),
    "mode_psi": (168, 38),
    "delta_F_seg": (168, 39),
    "linepack_kg": (168, 1),
    "P_nodes_fut": (168, 40),
}

EXPECTED_CELL_LANDMARKS: Dict[int, Tuple[str, ...]] = {
    1: ("CONFIG", "BUDGET_CONFIG", "seed_everything", "detect_device_and_amp", "auto_hardware_profile"),
    2: ("ensure_colab_dependencies",),
    3: ("stage_dataset_and_assets",),
    4: (
        "PipelineNormalizer",
        "ParquetShardDataset",
        "InMemoryTensorDataset",
        "TorchPVTTable",
        "run_pvt_parity_gate",
    ),
    5: ("DSTIReconstructor", "warmup_alpha", "PhysicsInformedLoss"),
    6: (
        "BasePipelineSurrogate",
        "PIGRU",
        "PILSTM",
        "FNOFiLM",
        "PipelineTransformer",
        "build_model",
        "maybe_compile_model",
        "unwrap_model",
    ),
    7: ("train_one_epoch", "evaluate_split", "compute_hpo_objective", "fit_model"),
    8: ("suggest_hparams", "run_optuna_hpo", "resolve_optuna_study_name"),
    9: ("run_stage_b_training",),
    10: ("load_gate_c4_baselines", "evaluate_all_five_splits"),
    11: (
        "excitation_map_weights",
        "TwoLayerCUSUM",
        "inject_synthetic_sensor_fault",
        "OnlineMHEEvaluator",
        "run_mhe_and_anomaly_benchmark",
    ),
    12: (
        "PREDICTIONS_EVAL_SCHEMA",
        "export_predictions_eval_parquet",
        "build_and_export_eval_scorecard",
    ),
}


# ==============================================================================
# Shared Helpers & Fixtures
# ==============================================================================


def _resolve_pvt_path() -> Path:
    if DIST_KAGGLE_PVT_PATH.is_file():
        return DIST_KAGGLE_PVT_PATH
    if DIST_PVT_PATH.is_file():
        return DIST_PVT_PATH
    assert FALLBACK_PVT_PATH.is_file(), (
        f"Neither {DIST_KAGGLE_PVT_PATH}, {DIST_PVT_PATH}, nor fallback {FALLBACK_PVT_PATH} exists on disk."
    )
    return FALLBACK_PVT_PATH


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _cell_source_str(cell: Mapping[str, Any]) -> str:
    src = cell.get("source", "")
    if isinstance(src, list):
        return "".join(str(line) for line in src)
    return str(src)


def _strip_shell_and_line_magics(src: str) -> str:
    return "".join(
        line
        for line in src.splitlines(keepends=True)
        if not line.lstrip().startswith(("!", "%"))
    )


def _load_notebook_json() -> Dict[str, Any]:
    assert NOTEBOOK_PATH.is_file(), f"Missing target notebook: {NOTEBOOK_PATH}"
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert isinstance(nb, dict), "Notebook root JSON must be an object."
    return nb


def _load_notebook_code_cells() -> List[Tuple[str, str]]:
    nb = _load_notebook_json()
    out: List[Tuple[str, str]] = []
    for idx, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") == "code":
            cid = str(cell.get("id") or f"code_{idx}")
            out.append((cid, _cell_source_str(cell)))
    return out


def _exec_all_notebook_cells(tmp_root: Path) -> Dict[str, Any]:
    """Execute all 12 notebook code cells into a fresh namespace under CPU dry-run env hooks."""
    pvt_path = _resolve_pvt_path()
    code_cells = _load_notebook_code_cells()
    assert len(code_cells) == 12, f"Expected 12 code cells, got {len(code_cells)}"

    ns: Dict[str, Any] = {}
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("PIPETWIN_SKIP_AUTO_RUN", "1")
        mp.setenv("PIPETWIN_SKIP_PIP_INSTALL", "1")
        mp.setenv("PIPETWIN_ALLOW_CPU_FALLBACK", "1")
        mp.setenv("PIPETWIN_PROJECTION_DIR", str(PILOT_PROJ_DIR))
        mp.setenv("PIPETWIN_PVT_PATH", str(pvt_path))
        mp.setenv("PIPETWIN_DRIVE_ROOT", str(tmp_root / "drive"))
        mp.setenv("PIPETWIN_STAGE_ROOT", str(tmp_root / "stage"))
        mp.setenv("PIPETWIN_NUM_WORKERS", "0")
        for cid, raw_src in code_cells:
            cleaned = _strip_shell_and_line_magics(raw_src)
            code_obj = compile(cleaned, f"{NOTEBOOK_PATH.name}::{cid}", "exec")
            exec(code_obj, ns)
    return ns


@pytest.fixture(scope="module")
def nb_ns(tmp_path_factory: pytest.TempPathFactory) -> Dict[str, Any]:
    """Module-scoped isolated namespace containing all symbols defined in Cells 1–12."""
    return _exec_all_notebook_cells(tmp_path_factory.mktemp("colab_nb_ns"))


@pytest.fixture(scope="module")
def pilot_components(nb_ns: Dict[str, Any]) -> Dict[str, Any]:
    """Reusable CPU Pilot-128 normalizer, TorchPVTTable, and DSTIReconstructor."""
    device = torch.device("cpu")
    pvt_path = _resolve_pvt_path()
    normalizer = nb_ns["PipelineNormalizer"].from_json(PILOT_PROJ_DIR / "normalization.json")
    if hasattr(normalizer, "to"):
        normalizer = normalizer.to(device)
    pvt_table = nb_ns["TorchPVTTable"](pvt_path).to(device)
    dsti = nb_ns["DSTIReconstructor"](PILOT_PROJ_DIR / "modal_basis.npz").to(device)
    return {
        "device": device,
        "pvt_path": pvt_path,
        "normalizer": normalizer,
        "pvt_table": pvt_table,
        "dsti": dsti,
    }


def _compact_hparams(nb_ns: Mapping[str, Any], arch: str) -> Dict[str, Any]:
    """Build CPU-friendly compact hyperparameters starting from ``DEFAULT_HPARAMS[arch]``."""
    hp = dict(nb_ns["DEFAULT_HPARAMS"][arch])
    overrides = {
        "hidden_dim": 32,
        "width": 24,
        "d_model": 32,
        "num_layers": 2,
        "fourier_modes": 8,
        "n_heads": 4,
        "dropout": 0.0,
        "ffn_dim": 64,
        "dim_feedforward": 64,
    }
    for key, val in overrides.items():
        if key in hp:
            hp[key] = val
    return hp


def _collect_mixed_steady_transient_batch(
    nb_ns: Mapping[str, Any],
    *,
    n_steady: int = 4,
    n_transient: int = 4,
    steady_thresh: float = 1.0e-12,
) -> Dict[str, Any]:
    """Build a deterministic Pilot-128 batch guaranteed to include both steady & transient windows."""
    loader = nb_ns["make_dataloader"](
        PILOT_PROJ_DIR,
        split="train",
        batch_size=64,
        shuffle=False,
        num_workers=0,
        buffer_size=64,
        seed=20261205,
        epoch=0,
        pin_memory=False,
    )
    selected_rows: List[Tuple[Dict[str, Any], int]] = []
    got_steady = 0
    got_transient = 0

    for batch in loader:
        a_tau = batch["a_tau"]
        bsz = int(a_tau.shape[0])
        for i in range(bsz):
            is_steady = float(a_tau[i].item()) <= steady_thresh
            if is_steady and got_steady < n_steady:
                selected_rows.append((batch, i))
                got_steady += 1
            elif (not is_steady) and got_transient < n_transient:
                selected_rows.append((batch, i))
                got_transient += 1
            if got_steady >= n_steady and got_transient >= n_transient:
                break
        if got_steady >= n_steady and got_transient >= n_transient:
            break

    assert got_steady == n_steady, f"Expected {n_steady} steady windows in Pilot-128 train, got {got_steady}"
    assert got_transient == n_transient, (
        f"Expected {n_transient} transient windows in Pilot-128 train, got {got_transient}"
    )

    sample_keys = list(selected_rows[0][0].keys())
    merged: Dict[str, Any] = {}
    for k in sample_keys:
        first_val = selected_rows[0][0][k]
        if isinstance(first_val, torch.Tensor):
            merged[k] = torch.stack([b[k][i] for b, i in selected_rows], dim=0)
        else:
            merged[k] = [b[k][i] for b, i in selected_rows]
    return merged


def _extract_prediction_records(
    result: Mapping[str, Any],
    *,
    default_model_name: str,
) -> List[Dict[str, Any]]:
    """Extract flat per-window prediction records from Cell 10 or Cell 11 return dicts."""
    for key in ("records", "prediction_records", "eval_records", "mhe_records"):
        val = result.get(key)
        if isinstance(val, list) and len(val) > 0 and isinstance(val[0], Mapping):
            return [dict(r) for r in val]

    # Fallback: reconstruct records if per-split prediction arrays were returned
    per_split = result.get("predictions") or result.get("splits")
    if isinstance(per_split, Mapping):
        records: List[Dict[str, Any]] = []
        for sp_name, sp_val in per_split.items():
            if not isinstance(sp_val, Mapping):
                continue
            pred_block = sp_val.get("predictions", sp_val)
            if not isinstance(pred_block, Mapping) or "P_ends_pred" not in pred_block:
                continue
            sids = pred_block["scenario_id"]
            t0s = pred_block["t0_s"]
            wcls = pred_block["window_class"]
            p_ends = np.asarray(pred_block["P_ends_pred"], dtype=np.float32)
            lp = np.asarray(pred_block["linepack_pred_kg"], dtype=np.float32)
            a_hat = pred_block.get("alpha_eps_hat")
            k_hat = pred_block.get("k_c_hat")
            d_hat = pred_block.get("eps_drift_hat")
            for i in range(len(sids)):
                records.append(
                    {
                        "scenario_id": str(sids[i]),
                        "t0_s": int(t0s[i]),
                        "split": str(sp_name),
                        "window_class": str(wcls[i]),
                        "model_name": str(result.get("model_name") or default_model_name),
                        "P_ends_pred": p_ends[i],
                        "linepack_pred_kg": lp[i],
                        "alpha_eps_hat": None if a_hat is None else float(a_hat[i]),
                        "k_c_hat": None if k_hat is None else float(k_hat[i]),
                        "eps_drift_hat": None if d_hat is None else float(d_hat[i]),
                    }
                )
        if records:
            return records

    raise AssertionError(
        f"Could not extract prediction records from result keys={sorted(result.keys())}"
    )


class _MockOptunaTrial:
    """Lightweight Optuna Trial double recording every suggested hyperparameter spec."""

    def __init__(self) -> None:
        self.categoricals: Dict[str, Tuple[Any, ...]] = {}
        self.floats: Dict[str, Tuple[float, float, bool]] = {}
        self.ints: Dict[str, Tuple[int, int, int, bool]] = {}

    def suggest_categorical(self, name: str, choices: Sequence[Any]) -> Any:
        choices_t = tuple(choices)
        assert len(choices_t) > 0, f"Empty categorical choices for {name}"
        self.categoricals[name] = choices_t
        return choices_t[0]

    def suggest_float(
        self,
        name: str,
        low: float,
        high: float,
        *,
        step: Optional[float] = None,
        log: bool = False,
    ) -> float:
        assert low <= high, f"Invalid float range for {name}: [{low}, {high}]"
        self.floats[name] = (float(low), float(high), bool(log))
        if log:
            assert low > 0.0, f"Log-uniform float {name} requires low > 0, got {low}"
            return math.sqrt(float(low) * float(high))
        return 0.5 * (float(low) + float(high))

    def suggest_int(
        self,
        name: str,
        low: int,
        high: int,
        *,
        step: int = 1,
        log: bool = False,
    ) -> int:
        assert low <= high, f"Invalid int range for {name}: [{low}, {high}]"
        self.ints[name] = (int(low), int(high), int(step), bool(log))
        return int(low)


# ==============================================================================
# Test 1 — Valid nbformat v4.5, Exact 12-Cell Order, Self-Contained & AST Syntax
# ==============================================================================


def test_notebook_nbformat_structure_and_ast() -> None:
    """Validate nbformat v4.5 schema, 12 alternating (md, code) cells, zero repo imports, and AST."""
    nb = _load_notebook_json()

    # 1. Thorough stdlib nbformat v4.5 validation
    assert nb.get("nbformat") == 4, f"Expected nbformat == 4, got {nb.get('nbformat')!r}"
    assert isinstance(nb.get("nbformat_minor"), int) and nb["nbformat_minor"] >= 5, (
        f"Expected nbformat_minor >= 5, got {nb.get('nbformat_minor')!r}"
    )

    metadata = nb.get("metadata")
    assert isinstance(metadata, dict), "Notebook metadata must be a dict."
    assert isinstance(metadata.get("kernelspec"), dict), "Missing metadata.kernelspec"
    assert isinstance(metadata.get("language_info"), dict), "Missing metadata.language_info"
    assert metadata["language_info"].get("name") == "python"

    cells = nb.get("cells")
    assert isinstance(cells, list), "Notebook 'cells' must be a list."
    assert len(cells) == 24, (
        f"Expected exactly 24 cells (12 markdown + 12 code pairs), got {len(cells)}"
    )

    seen_ids: set[str] = set()
    for idx, cell in enumerate(cells):
        assert isinstance(cell, dict), f"Cell {idx} must be a dict"
        assert cell.get("cell_type") in ("markdown", "code", "raw")
        cid = cell.get("id")
        assert isinstance(cid, str) and NBFORMAT_ID_RE.match(cid), (
            f"Cell {idx} has invalid nbformat 4.5 id: {cid!r}"
        )
        assert cid not in seen_ids, f"Duplicate cell id: {cid!r}"
        seen_ids.add(cid)
        assert isinstance(cell.get("metadata"), dict), f"Cell {cid} metadata must be dict"
        assert isinstance(cell.get("source"), (list, str)), f"Cell {cid} source must be list or str"
        if cell["cell_type"] == "code":
            assert "outputs" in cell and isinstance(cell["outputs"], list), (
                f"Code cell {cid} must define list 'outputs'"
            )
            assert "execution_count" in cell and (
                cell["execution_count"] is None or isinstance(cell["execution_count"], int)
            ), f"Code cell {cid} must define None/int 'execution_count'"

    # Optional official nbformat validation whenever nbformat is installed
    if importlib.util.find_spec("nbformat") is not None:
        nbformat_mod = importlib.import_module("nbformat")
        nb_node = nbformat_mod.from_dict(nb)
        nbformat_mod.validate(nb_node)

    # 2. Exact 12 numbered (cell-k-md, cell-k-code) pairs in strict 1..12 order
    for k in range(1, 13):
        md_cell = cells[2 * (k - 1)]
        code_cell = cells[2 * (k - 1) + 1]

        assert md_cell["cell_type"] == "markdown", f"Expected markdown cell at index {2 * (k - 1)}"
        assert md_cell["id"] == f"cell-{k}-md", f"Expected id 'cell-{k}-md', got {md_cell['id']!r}"
        md_src = _cell_source_str(md_cell).strip()
        assert len(md_src) > 0, f"Markdown cell cell-{k}-md is empty"

        assert code_cell["cell_type"] == "code", f"Expected code cell at index {2 * (k - 1) + 1}"
        assert code_cell["id"] == f"cell-{k}-code", (
            f"Expected id 'cell-{k}-code', got {code_cell['id']!r}"
        )

        raw_code = _cell_source_str(code_cell)
        non_empty_lines = [ln for ln in raw_code.splitlines() if ln.strip()]
        assert non_empty_lines, f"Code cell cell-{k}-code is empty"
        assert non_empty_lines[0].startswith(f"# @title Cell {k}"), (
            f"Code cell cell-{k}-code must start with '# @title Cell {k}', "
            f"got {non_empty_lines[0]!r}"
        )

        # 3. Self-contained mandate: zero git clone, zero local repo imports
        assert "git clone" not in raw_code.lower(), (
            f"Forbidden 'git clone' detected in cell-{k}-code"
        )

        cleaned_code = _strip_shell_and_line_magics(raw_code)
        tree = ast.parse(cleaned_code, filename=f"{NOTEBOOK_PATH.name}::cell-{k}-code")

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_mod = alias.name.split(".")[0]
                    assert top_mod not in FORBIDDEN_LOCAL_IMPORTS, (
                        f"Forbidden repo import {alias.name!r} in cell-{k}-code"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_mod = node.module.split(".")[0]
                assert top_mod not in FORBIDDEN_LOCAL_IMPORTS, (
                    f"Forbidden repo import from {node.module!r} in cell-{k}-code"
                )
            elif isinstance(node, (ast.List, ast.Tuple)):
                str_elts = [
                    elt.value.lower()
                    for elt in node.elts
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                ]
                assert not ("git" in str_elts and "clone" in str_elts), (
                    f"Forbidden subprocess ['git', 'clone', ...] detected in cell-{k}-code"
                )

        # Unconditional top-level `import optuna` must not appear (lazy import required for local CPU venv)
        for stmt in tree.body:
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    assert alias.name.split(".")[0] != "optuna", (
                        f"Top-level unconditional 'import optuna' forbidden in cell-{k}-code"
                    )
            elif isinstance(stmt, ast.ImportFrom) and stmt.module:
                assert stmt.module.split(".")[0] != "optuna", (
                    f"Top-level unconditional 'from optuna ...' forbidden in cell-{k}-code"
                )

        # 4. Expected §7 architectural symbols in each cell
        for symbol in EXPECTED_CELL_LANDMARKS[k]:
            assert symbol in cleaned_code, f"Expected symbol {symbol!r} missing from cell-{k}-code"


# ==============================================================================
# Test 2 — Cell Execution, Normalization Bijection & TorchPVTTable Parity Gate
# ==============================================================================


def test_pilot128_dataset_normalization_and_pvt_parity(tmp_path: Path) -> None:
    """Execute all 12 cells cleanly on CPU and validate DataLoader, normalizer, PVT & DST-I."""
    assert PILOT_PROJ_DIR.is_dir(), f"Missing Pilot-128 projection dir: {PILOT_PROJ_DIR}"
    pvt_path = _resolve_pvt_path()

    # 1. Execute all 12 code cells into an isolated namespace (verifies zero optuna/CUDA errors)
    ns = _exec_all_notebook_cells(tmp_path)
    assert ns["CONFIG"]["SKIP_AUTO_RUN"] is True
    assert ns["CONFIG"]["SKIP_PIP_INSTALL"] is True
    assert ns["CONFIG"]["ALLOW_CPU_FALLBACK"] is True
    device = torch.device("cpu")

    # 2. PipelineNormalizer.from_json against Pilot-128 normalization.json
    norm_path = PILOT_PROJ_DIR / "normalization.json"
    norm_payload = json.loads(norm_path.read_text(encoding="utf-8"))
    assert norm_payload["source_split"] == "train"
    assert len(norm_payload["stats"]) == 84

    norm_sha256 = _sha256_file(norm_path)
    normalizer = ns["PipelineNormalizer"].from_json(norm_path, expected_sha256=norm_sha256)
    if hasattr(normalizer, "to"):
        normalizer = normalizer.to(device)

    with pytest.raises((ValueError, RuntimeError)):
        ns["PipelineNormalizer"].from_json(norm_path, expected_sha256="0" * 64)

    # Verify JSON-serializable metadata export
    meta = normalizer.to_metadata()
    assert isinstance(meta, dict)
    json.dumps(meta)

    # 3. ParquetShardDataset / make_dataloader streaming contract on Pilot-128
    loader = ns["make_dataloader"](
        PILOT_PROJ_DIR,
        split="train",
        batch_size=16,
        shuffle=True,
        num_workers=0,
        buffer_size=128,
        seed=20261205,
        epoch=0,
        pin_memory=False,
    )
    assert isinstance(loader.dataset, IterableDataset)
    assert isinstance(loader.dataset, ns["ParquetShardDataset"])

    batch = next(iter(loader))
    expected_keys = set(REQUIRED_BATCH_TENSOR_SHAPES.keys()) | {"scenario_id", "window_class"}
    assert expected_keys.issubset(set(batch.keys())), (
        f"Missing batch keys: {sorted(expected_keys - set(batch.keys()))}"
    )

    bsz = int(batch["X_hist"].shape[0])
    assert bsz == 16
    for key, tail_shape in REQUIRED_BATCH_TENSOR_SHAPES.items():
        tensor = batch[key]
        assert isinstance(tensor, torch.Tensor), f"Batch[{key!r}] must be a Tensor"
        assert tuple(tensor.shape) == (bsz, *tail_shape), (
            f"Batch[{key!r}] shape {tuple(tensor.shape)} != {(bsz, *tail_shape)}"
        )
        if tensor.is_floating_point():
            assert torch.all(torch.isfinite(tensor)), f"Non-finite values in batch[{key!r}]"

    assert len(batch["scenario_id"]) == bsz
    assert len(batch["window_class"]) == bsz
    assert set(batch["window_class"]).issubset(set(WINDOW_CLASSES))

    # Normalization round-trip bijection checks on real Pilot-128 tensors
    x_hist_n = normalizer.norm_x_hist(batch["X_hist"].to(device))
    u_fut_n = normalizer.norm_u_fut(batch["U_fut"].to(device))
    assert x_hist_n.shape == (bsz, 13, 6) and torch.all(torch.isfinite(x_hist_n))
    assert u_fut_n.shape == (bsz, 168, 4) and torch.all(torch.isfinite(u_fut_n))

    theta_phys = batch["theta"].to(device)
    theta_rt = normalizer.denorm_theta(normalizer.norm_theta(theta_phys))
    assert torch.allclose(theta_rt, theta_phys, rtol=1e-5, atol=1e-5)

    df_phys = batch["delta_F_seg"].to(device)
    df_rt = normalizer.denorm_delta_f(normalizer.norm_delta_f(df_phys))
    assert torch.allclose(df_rt, df_phys, rtol=1e-5, atol=1e-4)

    lp_phys = batch["linepack_kg"].to(device)
    lp_rt = normalizer.denorm_linepack(normalizer.norm_linepack(lp_phys))
    assert torch.allclose(lp_rt, lp_phys, rtol=1e-5, atol=10.0)

    # 4. TorchPVTTable differentiable lookup & Pilot-128 parity gate (< 1e-4)
    pvt_table = ns["TorchPVTTable"](pvt_path).to(device)
    p_probe = torch.tensor([55.0e5, 65.0e5], dtype=torch.float32, device=device, requires_grad=True)
    t_probe = torch.tensor([300.0, 310.0], dtype=torch.float32, device=device)
    rho_probe, drho_dp_probe = pvt_table.lookup(p_probe, t_probe)
    assert rho_probe.shape == (2,) and torch.all(torch.isfinite(rho_probe)) and torch.all(rho_probe > 0.0)
    assert drho_dp_probe.shape == (2,) and torch.all(torch.isfinite(drho_dp_probe))
    assert torch.all(drho_dp_probe > 0.0)
    rho_probe.sum().backward()
    assert p_probe.grad is not None and torch.all(torch.isfinite(p_probe.grad))
    assert torch.all(p_probe.grad > 0.0)

    parity = ns["run_pvt_parity_gate"](
        PILOT_PROJ_DIR,
        pvt_table,
        PILOT_PROJ_DIR / "modal_basis.npz",
        device,
        tol=1.0e-4,
    )
    assert isinstance(parity, dict)
    if "passed" in parity:
        assert parity["passed"] is True, f"PVT parity gate failed: {parity}"
    max_rel_err = next(
        (
            float(parity[k])
            for k in ("max_rel_err", "max_m0_eos_rel_err", "max_rel_err_m0_eos")
            if k in parity
        ),
        None,
    )
    assert max_rel_err is not None, f"Missing max_rel_err key in parity report: {parity}"
    assert math.isfinite(max_rel_err) and max_rel_err < 1.0e-4, (
        f"TorchPVTTable parity max_rel_err={max_rel_err:.3e} >= 1e-4"
    )

    # 5. DSTIReconstructor orthonormality (< 1e-12) and (B, 168, 40) reconstruction
    dsti = ns["DSTIReconstructor"](PILOT_PROJ_DIR / "modal_basis.npz").to(device)
    psi_buf = next(
        (getattr(dsti, attr) for attr in ("psi", "Psi", "basis") if hasattr(dsti, attr)),
        None,
    )
    assert isinstance(psi_buf, torch.Tensor) and tuple(psi_buf.shape) == (38, 38)
    psi_f64 = psi_buf.detach().to(torch.float64)
    ortho_err = float(torch.max(torch.abs(psi_f64.T @ psi_f64 - torch.eye(38, dtype=torch.float64))))
    assert ortho_err < 1.0e-12, f"DST-I basis orthonormality error {ortho_err:.3e} >= 1e-12"

    p_nodes = dsti(batch["P_ends_fut"].to(device), batch["mode_psi"].to(device))
    assert tuple(p_nodes.shape) == (bsz, 168, 40)
    assert p_nodes.dtype == torch.float32
    assert torch.all(torch.isfinite(p_nodes))
    assert torch.allclose(p_nodes[..., 0], batch["P_ends_fut"][..., 0].to(device), atol=1e-5)
    assert torch.allclose(p_nodes[..., -1], batch["P_ends_fut"][..., 1].to(device), atol=1e-5)


# ==============================================================================
# Test 3 — 2-Step CPU Forward/Backward Smoke Test Across ALL 4 Architectures
# ==============================================================================


@pytest.mark.parametrize("arch", EXPECTED_ARCHS)
def test_all_four_architectures_2step_forward_backward_cpu(
    arch: str,
    nb_ns: Dict[str, Any],
    pilot_components: Dict[str, Any],
) -> None:
    """Run 2 full training steps on CPU with all 5 PhysicsInformedLoss terms active."""
    nb_ns["seed_everything"](20261205)
    device = pilot_components["device"]
    normalizer = pilot_components["normalizer"]
    pvt_table = pilot_components["pvt_table"]
    dsti = pilot_components["dsti"]

    # Verify warmup schedule behavior
    assert nb_ns["warmup_alpha"](0, e_start=5, e_ramp=10) == pytest.approx(0.0)
    assert nb_ns["warmup_alpha"](10, e_start=5, e_ramp=10) == pytest.approx(0.5)
    assert nb_ns["warmup_alpha"](15, e_start=5, e_ramp=10) == pytest.approx(1.0)

    batch = _collect_mixed_steady_transient_batch(nb_ns, n_steady=4, n_transient=4)
    batch_dev = {
        k: (v.to(device) if isinstance(v, torch.Tensor) else v)
        for k, v in batch.items()
    }
    bsz = int(batch_dev["X_hist"].shape[0])
    assert int((batch_dev["a_tau"] <= 1.0e-12).sum().item()) >= 4

    hparams = _compact_hparams(nb_ns, arch)
    model = nb_ns["build_model"](arch, hparams, normalizer, dsti, pvt_table=pvt_table).to(device)
    assert isinstance(model, nb_ns["BasePipelineSurrogate"])
    assert int(nb_ns["count_parameters"](model)) > 0

    criterion = nb_ns["PhysicsInformedLoss"](
        pvt_table,
        normalizer,
        w1=1.0,
        w2=0.25,
        w3=0.5,
        w4=1.0,
        w5=0.1,
        e_start=5,
        e_ramp=10,
        huber_delta_bar=0.5,
        steady_a_tau_thresh=1.0e-12,
        grad_subsample_frac=0.25,
        dt_s=3600.0,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=1.0e-5)

    model.train()
    for step_idx in range(2):
        optimizer.zero_grad(set_to_none=True)

        x_hist_n = normalizer.norm_x_hist(batch_dev["X_hist"])
        u_fut_n = normalizer.norm_u_fut(batch_dev["U_fut"])
        theta_n = normalizer.norm_theta(batch_dev["theta"])

        preds = model(x_hist_n, batch_dev["P_0_ends"], u_fut_n, theta_n)
        assert isinstance(preds, dict), f"{arch}: forward() must return dict"

        for out_key, tail_shape in REQUIRED_MODEL_OUTPUT_SHAPES.items():
            assert out_key in preds, f"{arch}: missing output key {out_key!r}"
            val = preds[out_key]
            assert isinstance(val, torch.Tensor)
            assert tuple(val.shape) == (bsz, *tail_shape), (
                f"{arch}: preds[{out_key!r}] shape {tuple(val.shape)} != {(bsz, *tail_shape)}"
            )
            assert torch.all(torch.isfinite(val)), f"{arch}: non-finite preds[{out_key!r}]"

        # epoch=15 => alpha_warm == 1.0 activating ALL 5 physics loss terms
        losses = criterion(
            preds,
            batch_dev,
            epoch=15,
            model=model,
            compute_grad_penalty=True,
        )
        for loss_key in ("total", "L_data", "L_modal", "L_eos", "L_mass", "L_grad", "alpha_warm"):
            assert loss_key in losses, f"{arch}: missing loss term {loss_key!r}"

        assert float(losses["alpha_warm"]) == pytest.approx(1.0)
        for term in ("total", "L_data", "L_modal", "L_eos", "L_mass", "L_grad"):
            t_val = losses[term]
            assert isinstance(t_val, torch.Tensor) and t_val.ndim == 0, (
                f"{arch}: {term} must be a scalar Tensor"
            )
            assert torch.isfinite(t_val), f"{arch} step {step_idx}: non-finite {term}={t_val}"
            assert float(t_val.item()) >= 0.0, f"{arch} step {step_idx}: negative {term}"
        assert float(losses["total"].item()) > 0.0

        losses["total"].backward()

        grad_norms: List[float] = []
        for pname, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if param.grad is not None:
                assert torch.all(torch.isfinite(param.grad)), (
                    f"{arch} step {step_idx}: non-finite gradient in {pname}"
                )
                grad_norms.append(float(param.grad.detach().norm().item()))

        assert len(grad_norms) > 0, f"{arch} step {step_idx}: no parameters received gradients"
        assert sum(grad_norms) > 0.0, f"{arch} step {step_idx}: all parameter gradients are zero"

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()


# ==============================================================================
# Test 4 — 2-Iteration L-BFGS MHE & Two-Layer CUSUM Anomaly Isolation
# ==============================================================================


def test_mhe_lbfgs_and_cusum_fault_isolation_cpu(
    nb_ns: Dict[str, Any],
    pilot_components: Dict[str, Any],
) -> None:
    """Validate excitation-gated MAP, cold/warm 2-iter L-BFGS MHE, and CUSUM fault isolation."""
    nb_ns["seed_everything"](20261205)
    device = pilot_components["device"]
    normalizer = pilot_components["normalizer"]
    pvt_table = pilot_components["pvt_table"]
    dsti = pilot_components["dsti"]

    # 1. Excitation-gated MAP weights: strong k_c anchoring at steady, relaxed under heavy transient
    lam_steady = nb_ns["excitation_map_weights"](0.0)
    lam_mild = nb_ns["excitation_map_weights"](1.0e-6)
    lam_heavy = nb_ns["excitation_map_weights"](1.0e-3)
    for tup in (lam_steady, lam_mild, lam_heavy):
        assert len(tup) == 3
        assert all(math.isfinite(float(x)) and float(x) > 0.0 for x in tup)
    assert float(lam_steady[1]) > float(lam_mild[1]) > float(lam_heavy[1]) > 0.0, (
        f"Expected lambda_kc(steady) > lambda_kc(mild) > lambda_kc(heavy), "
        f"got {lam_steady[1]}, {lam_mild[1]}, {lam_heavy[1]}"
    )

    # 2. Verify Cell 11 OnlineMHEEvaluator enforces L-BFGS strong_wolfe & freezes surrogate
    code_cells = _load_notebook_code_cells()
    cell_11_src = code_cells[10][1]
    assert "LBFGS" in cell_11_src and "strong_wolfe" in cell_11_src
    assert "cudnn" in cell_11_src

    hp = _compact_hparams(nb_ns, "pi_gru")
    model = nb_ns["build_model"]("pi_gru", hp, normalizer, dsti, pvt_table=pvt_table).to(device)

    # Instantiate OnlineMHEEvaluator directly to verify parameter freezing
    mhe_cls = nb_ns["OnlineMHEEvaluator"]
    sig = inspect.signature(mhe_cls.__init__)
    init_kwargs: Dict[str, Any] = {}
    if "window_hours" in sig.parameters:
        init_kwargs["window_hours"] = 48
    if "max_iter" in sig.parameters:
        init_kwargs["max_iter"] = 2
    if "line_search_fn" in sig.parameters:
        init_kwargs["line_search_fn"] = "strong_wolfe"
    mhe_eval = mhe_cls(model, normalizer, device, **init_kwargs)
    assert mhe_eval is not None
    assert not model.training, "OnlineMHEEvaluator must set surrogate model to eval() mode"
    assert all(not p.requires_grad for p in model.parameters()), (
        "OnlineMHEEvaluator must freeze all surrogate parameters (requires_grad=False)"
    )

    # 3. Run 2-iter cold-start + warm-start L-BFGS MHE on Pilot-128 ood_v4_0_corner_mhe (1 scenario = 6 origins)
    gate_c4 = nb_ns["load_gate_c4_baselines"](PILOT_PROJ_DIR)
    mhe_res = nb_ns["run_mhe_and_anomaly_benchmark"](
        model,
        PILOT_PROJ_DIR,
        normalizer,
        device,
        mhe_splits=("ood_v4_0_corner_mhe",),
        window_hours=48,
        max_iter=2,
        max_scenarios=1,
        gate_c4_baselines=gate_c4,
    )
    assert isinstance(mhe_res, dict)

    mhe_records = _extract_prediction_records(mhe_res, default_model_name="pi_gru_mhe")
    # Every Pilot-128 ood_v4_0_corner_mhe scenario has 6 origins -> origin 0 cold-start, origins 1..5 warm-start
    assert len(mhe_records) >= 2, (
        f"Expected >= 2 origins (cold-start + warm-start) in 1 corner_mhe scenario, got {len(mhe_records)}"
    )

    bounds = nb_ns["THETA_BOUNDS"]
    eps = 1.0e-5
    for rec in mhe_records:
        assert rec["split"] == "ood_v4_0_corner_mhe"
        a_hat = float(rec["alpha_eps_hat"])
        k_hat = float(rec["k_c_hat"])
        d_hat = float(rec["eps_drift_hat"])
        assert math.isfinite(a_hat) and bounds[0][0] - eps <= a_hat <= bounds[0][1] + eps, (
            f"alpha_eps_hat={a_hat} outside THETA_BOUNDS[0]={bounds[0]}"
        )
        assert math.isfinite(k_hat) and bounds[1][0] - eps <= k_hat <= bounds[1][1] + eps, (
            f"k_c_hat={k_hat} outside THETA_BOUNDS[1]={bounds[1]}"
        )
        assert math.isfinite(d_hat) and bounds[2][0] - eps <= d_hat <= bounds[2][1] + eps, (
            f"eps_drift_hat={d_hat} outside THETA_BOUNDS[2]={bounds[2]}"
        )
        p_pred = np.asarray(rec["P_ends_pred"], dtype=np.float32)
        lp_pred = np.asarray(rec["linepack_pred_kg"], dtype=np.float32)
        assert p_pred.size == 336 and np.all(np.isfinite(p_pred)), "Non-finite MHE 168h P_ends_pred"
        assert lp_pred.size == 168 and np.all(np.isfinite(lp_pred)), "Non-finite MHE 168h linepack"

    # 4. Verify inject_synthetic_sensor_fault on all 3 required fault types
    ood_loader = nb_ns["make_dataloader"](
        PILOT_PROJ_DIR,
        split="ood_v4_0_corner_mhe",
        batch_size=2,
        shuffle=False,
        num_workers=0,
        buffer_size=16,
        pin_memory=False,
    )
    ood_batch = next(iter(ood_loader))
    x_clean = ood_batch["X_hist"][0].clone()
    u_clean = ood_batch["U_fut"][0].clone()
    p_clean = ood_batch["P_ends_fut"][0].clone()

    for fault_type in ("step_meter_bias", "stuck_pressure", "stuck_temperature"):
        faulted = nb_ns["inject_synthetic_sensor_fault"](
            x_clean.clone(),
            u_clean.clone(),
            p_clean.clone(),
            fault_type=fault_type,
            start_step=12,
        )
        assert isinstance(faulted, tuple) and len(faulted) >= 3
        x_f, u_f, p_f = faulted[0], faulted[1], faulted[2]
        changed = (
            not torch.allclose(x_f, x_clean)
            or not torch.allclose(u_f, u_clean)
            or not torch.allclose(p_f, p_clean)
        )
        assert changed, f"inject_synthetic_sensor_fault({fault_type!r}) did not perturb any input tensor"

    # 5. Verify TwoLayerCUSUM detects large innovations and triggers freeze-and-shadow isolation
    cusum_cls = nb_ns["TwoLayerCUSUM"]
    cusum = cusum_cls()
    step_fn = next(
        (
            getattr(cusum, name)
            for name in ("update", "step", "process", "observe", "__call__")
            if callable(getattr(cusum, name, None))
        ),
        None,
    )
    assert step_fn is not None, "TwoLayerCUSUM must expose an update/step method"

    # Nominal zero residuals should NOT trigger an alarm
    nom_out = None
    for _ in range(5):
        nom_out = step_fn(0.0, 0.0)
    if isinstance(nom_out, Mapping):
        alarm_nom = bool(
            nom_out.get("alarm", False)
            or nom_out.get("freeze_mhe", False)
            or nom_out.get("freeze_and_shadow", False)
        )
        assert not alarm_nom, f"TwoLayerCUSUM false-alarmed on zero residuals: {nom_out}"

    # Persistent strong common-mode + differential fault residuals MUST trigger alarm + freeze
    triggered = False
    last_out: Any = None
    for _ in range(30):
        last_out = step_fn(3.0, 2.5)
        if isinstance(last_out, Mapping) and (
            last_out.get("alarm")
            or last_out.get("cm_alarm")
            or last_out.get("diff_alarm")
            or last_out.get("freeze_mhe")
            or last_out.get("freeze_and_shadow")
        ):
            triggered = True
            break
        if isinstance(last_out, bool) and last_out:
            triggered = True
            break
    assert triggered, f"TwoLayerCUSUM failed to trigger alarm/freeze on injected residual jump: {last_out}"

    # Verify benchmark anomaly report includes all 3 synthetic faults
    serialized_mhe = json.dumps(mhe_res, default=str)
    for fault_type in ("step_meter_bias", "stuck_pressure", "stuck_temperature"):
        assert fault_type in serialized_mhe, (
            f"Fault scenario {fault_type!r} missing from run_mhe_and_anomaly_benchmark output"
        )


# ==============================================================================
# Test 5 — Optuna Search Space, predictions_eval.parquet, eval_scorecard.json & eda_studio Round-Trip
# ==============================================================================


def test_export_schema_and_eda_studio_roundtrip(
    tmp_path: Path,
    nb_ns: Dict[str, Any],
    pilot_components: Dict[str, Any],
) -> None:
    """Validate §5.2 Optuna search space, Arrow/JSON exports, and eda_studio Tab 5 scoring."""
    nb_ns["seed_everything"](20261205)
    device = pilot_components["device"]
    normalizer = pilot_components["normalizer"]
    pvt_table = pilot_components["pvt_table"]
    dsti = pilot_components["dsti"]

    # 1. Optuna suggest_hparams SPEC-COLAB-BUDGET-V1.0 §3 tightened search spaces across all 4 architectures
    expected_specs: Dict[str, Dict[str, Any]] = {
        "pi_gru": {
            "cat": {
                "hidden_dim": {128, 192, 256},
                "num_layers": {2, 3},
            },
            "flt": {
                "dropout": (0.0, 0.15, False),
                "learning_rate": (5.0e-4, 3.0e-3, True),
            },
        },
        "pi_lstm": {
            "cat": {
                "hidden_dim": {128, 192, 256},
                "num_layers": {2, 3},
            },
            "flt": {
                "dropout": (0.0, 0.15, False),
                "learning_rate": (5.0e-4, 3.0e-3, True),
            },
        },
        "fno_film": {
            "cat": {
                "width": {64, 96, 128, 192},
                "num_layers": {3, 4},
                "fourier_modes": {16, 24, 32},
            },
            "flt": {
                "dropout": (0.0, 0.15, False),
                "learning_rate": (5.0e-4, 3.0e-3, True),
            },
        },
        "transformer": {
            "cat": {
                "d_model": {128, 192, 256},
                "num_layers": {3, 4},
                "n_heads": {4, 8},
            },
            "flt": {
                "dropout": (0.0, 0.15, False),
                "learning_rate": (5.0e-4, 3.0e-3, True),
            },
        },
    }
    physics_weight_bounds: Dict[str, Tuple[float, float]] = {
        "w2": (0.05, 0.50),
        "w3": (0.05, 0.50),
    }

    for arch, spec in expected_specs.items():
        trial = _MockOptunaTrial()
        hp = nb_ns["suggest_hparams"](trial, arch, batch_size=512)
        assert isinstance(hp, dict)

        # batch_size, weight_decay, w4, w5 must be fixed (NOT suggested to Optuna)
        assert "batch_size" not in trial.categoricals
        assert "weight_decay" not in trial.floats
        assert "w4" not in trial.floats
        assert "w5" not in trial.floats
        assert hp["batch_size"] == 512
        assert hp["weight_decay"] == pytest.approx(1.0e-4)
        assert hp["w1"] == pytest.approx(1.0)
        assert hp["w4"] == pytest.approx(1.0)
        assert hp["w5"] == pytest.approx(0.10)

        for cname, expected_set in spec["cat"].items():
            assert cname in trial.categoricals, f"{arch}: missing categorical hparam {cname!r}"
            assert set(trial.categoricals[cname]) == expected_set, (
                f"{arch}: {cname} choices {set(trial.categoricals[cname])} != {expected_set}"
            )
        for fname, (lo, hi, is_log) in spec["flt"].items():
            assert fname in trial.floats, f"{arch}: missing float hparam {fname!r}"
            got_lo, got_hi, got_log = trial.floats[fname]
            assert got_lo == pytest.approx(lo) and got_hi == pytest.approx(hi)
            assert got_log is is_log, f"{arch}: {fname} log={got_log} != {is_log}"
        for wname, (wlo, whi) in physics_weight_bounds.items():
            assert wname in trial.floats, f"{arch}: missing physics weight {wname!r}"
            got_lo, got_hi, _ = trial.floats[wname]
            assert got_lo == pytest.approx(wlo) and got_hi == pytest.approx(whi)

        # Verify both seeded default trials lie strictly inside the tightened search space
        seeded = nb_ns["SEEDED_DEFAULT_TRIALS"][arch]
        assert len(seeded) == 2
        for s_hp in seeded:
            for cname, expected_set in spec["cat"].items():
                assert s_hp[cname] in expected_set, f"{arch} seeded {cname}={s_hp[cname]} not in {expected_set}"
            for fname, (lo, hi, _is_log) in spec["flt"].items():
                assert lo <= float(s_hp[fname]) <= hi, f"{arch} seeded {fname}={s_hp[fname]} not in [{lo}, {hi}]"
            for wname, (wlo, whi) in physics_weight_bounds.items():
                assert wlo <= float(s_hp[wname]) <= whi, f"{arch} seeded {wname}={s_hp[wname]} not in [{wlo}, {whi}]"

        # Ensure build_model cleanly accepts every suggested hyperparameter dict
        built = nb_ns["build_model"](arch, hp, normalizer, dsti, pvt_table=pvt_table)
        assert isinstance(built, nb_ns["BasePipelineSurrogate"])

    # Verify exact §5.1 HPO objective formula
    mock_val = {
        "overall": {"rmse_bar": 0.40, "linepack_rmse_kg": 5.0e4},
        "heavy_transient": {"n_windows": 10, "rmse_bar": 0.80},
    }
    expected_j = 0.50 * 0.40 + 0.35 * 0.80 + 0.15 * (5.0e4 / 1.0e5)
    assert nb_ns["compute_hpo_objective"](mock_val) == pytest.approx(expected_j, rel=1e-6)

    # 2. Evaluate compact pi_gru on all 5 splits + run 2-iter MHE on ood_v4_0_corner_mhe
    hp_small = _compact_hparams(nb_ns, "pi_gru")
    model = nb_ns["build_model"]("pi_gru", hp_small, normalizer, dsti, pvt_table=pvt_table).to(device)
    model.eval()

    gate_c4 = nb_ns["load_gate_c4_baselines"](PILOT_PROJ_DIR)
    for sp in EVAL_SPLITS:
        assert sp in gate_c4, f"Missing Gate C.4 split {sp!r}"
        baselines_blk = gate_c4[sp].get("baselines", gate_c4[sp])
        for bname in GATE_C4_BASELINES:
            assert bname in baselines_blk, f"Missing baseline {bname!r} in Gate C.4 split {sp!r}"

    five_split = nb_ns["evaluate_all_five_splits"](
        model,
        PILOT_PROJ_DIR,
        normalizer,
        device,
        amp_dtype=None,
        batch_size=32,
        num_workers=0,
        model_name="pi_gru",
        max_batches=1,
    )
    mhe_res = nb_ns["run_mhe_and_anomaly_benchmark"](
        model,
        PILOT_PROJ_DIR,
        normalizer,
        device,
        mhe_splits=("ood_v4_0_corner_mhe",),
        window_hours=48,
        max_iter=2,
        max_scenarios=1,
        gate_c4_baselines=gate_c4,
    )

    base_records = _extract_prediction_records(five_split, default_model_name="pi_gru")
    mhe_records = _extract_prediction_records(mhe_res, default_model_name="pi_gru_mhe")
    assert len(base_records) > 0 and len(mhe_records) > 0
    for rec in base_records:
        assert rec.get("model_name") == "pi_gru"
        assert rec.get("alpha_eps_hat") is None
        assert rec.get("k_c_hat") is None
        assert rec.get("eps_drift_hat") is None
    mhe_model_names = {str(rec.get("model_name", "")) for rec in mhe_records}
    assert len(mhe_model_names) == 1
    mhe_model_name = next(iter(mhe_model_names))
    assert mhe_model_name != "pi_gru" and "mhe" in mhe_model_name.lower()
    combined_records = base_records + mhe_records

    # 3. Export predictions_eval.parquet and verify exact Arrow schema & footer metadata
    pred_pq_path = tmp_path / "predictions_eval.parquet"
    exported_pq = nb_ns["export_predictions_eval_parquet"](combined_records, pred_pq_path)
    assert Path(exported_pq).is_file()

    pf = pq.ParquetFile(pred_pq_path)
    schema = pf.schema_arrow
    assert schema.equals(nb_ns["PREDICTIONS_EVAL_SCHEMA"], check_metadata=True)

    meta = {k.decode(): v.decode() for k, v in (schema.metadata or {}).items()}
    assert meta["sml.schema_id"] == "sml-predictions-eval-v4.1"
    assert meta["sml.pressure_unit"] == "bar_abs"
    assert meta["sml.linepack_unit"] == "kg"
    assert meta["sml.p_ends_layout"] == "row_major_168x2_in_out"
    assert meta["sml.forecast_lf"] == "168"

    expected_fields = [
        ("scenario_id", pa.string(), False),
        ("t0_s", pa.int32(), False),
        ("split", pa.string(), False),
        ("window_class", pa.string(), False),
        ("model_name", pa.string(), False),
        ("P_ends_pred", pa.list_(pa.float32(), 336), False),
        ("linepack_pred_kg", pa.list_(pa.float32(), 168), False),
        ("alpha_eps_hat", pa.float32(), True),
        ("k_c_hat", pa.float32(), True),
        ("eps_drift_hat", pa.float32(), True),
    ]
    assert schema.names == [f[0] for f in expected_fields]
    for fname, ftype, fnull in expected_fields:
        field = schema.field(fname)
        assert field.type == ftype, f"Column {fname}: type {field.type} != {ftype}"
        assert field.nullable is fnull, f"Column {fname}: nullable {field.nullable} != {fnull}"

    tbl = pf.read()
    assert tbl.num_rows == len(combined_records)
    models_col = tbl.column("model_name").to_pylist()
    for hat_col in ("alpha_eps_hat", "k_c_hat", "eps_drift_hat"):
        vals = tbl.column(hat_col).to_pylist()
        for m_name, val in zip(models_col, vals):
            if m_name == "pi_gru":
                assert val is None, f"Non-MHE row must have null {hat_col}, got {val}"
            elif m_name == mhe_model_name:
                assert val is not None and math.isfinite(float(val)), (
                    f"MHE row must have finite {hat_col}, got {val}"
                )

    # 4. Round-trip through eda_studio Tab 5 (discover -> load -> scorecard) against Pilot-128
    eda_proj_root = tmp_path / "eda_projections"
    eval_dest = eda_proj_root / "eval_runs" / "test_pi_gru_run" / "predictions_eval.parquet"
    eval_dest.parent.mkdir(parents=True, exist_ok=True)
    eval_dest.write_bytes(pred_pq_path.read_bytes())

    discovered = discover_eval_runs(eda_proj_root)
    assert len(discovered) == 1
    assert discovered[0].run_id == "test_pi_gru_run"
    assert discovered[0].schema_id == "sml-predictions-eval-v4.1"
    assert discovered[0].has_linepack is True
    assert discovered[0].has_mhe_hats is True
    assert set(discovered[0].model_names) == {"pi_gru", mhe_model_name}
    assert set(discovered[0].splits) == set(EVAL_SPLITS)

    bundle = load_eval_predictions_table([discovered[0].file_path])
    assert bundle["n_rows"] == len(combined_records)
    assert bundle["P_ends_pred"].shape == (len(combined_records), 168, 2)
    assert bundle["linepack_pred_kg"] is not None
    assert bundle["linepack_pred_kg"].shape == (len(combined_records), 168)
    assert set(bundle["model_names"]) == {"pi_gru", mhe_model_name}

    sc_res = evaluate_eval_predictions_scorecard(bundle, PILOT_PROJ_DIR)
    assert sc_res["matched_rows"] == bundle["n_rows"]
    assert sc_res["unmatched_rows"] == 0

    sc_df = sc_res["scorecard_df"]
    assert not sc_df.empty
    assert set(sc_df.loc[sc_df["baseline"] == "pi_gru", "split"].unique()) == set(EVAL_SPLITS)
    assert "ood_v4_0_corner_mhe" in set(
        sc_df.loc[sc_df["baseline"] == mhe_model_name, "split"].unique()
    )
    for num_col in (
        "rmse_bar",
        "mae_bar",
        "p95_bar",
        "p_in_rmse_bar",
        "p_out_rmse_bar",
        "linepack_rmse_t",
    ):
        assert np.all(np.isfinite(sc_df[num_col].to_numpy(dtype=np.float64))), (
            f"Non-finite values in eda_studio scorecard column {num_col!r}"
        )
    assert bool(sc_df["predictions_all_finite"].all())

    mhe_df = sc_res["mhe_summary_df"]
    assert not mhe_df.empty
    assert mhe_model_name in set(mhe_df["model_name"].unique())
    for mcol in (
        "alpha_eps_mae",
        "alpha_eps_rmse",
        "k_c_mae",
        "k_c_rmse",
        "eps_drift_mae_kg_s",
        "eps_drift_rmse_kg_s",
    ):
        assert np.all(np.isfinite(mhe_df[mcol].to_numpy(dtype=np.float64))), (
            f"Non-finite values in eda_studio mhe_summary_df column {mcol!r}"
        )

    # 5. Export eval_scorecard.json and verify exact Gate C.4 structure
    scorecard_path = tmp_path / "eval_scorecard.json"
    cfg_copy = dict(nb_ns["CONFIG"])
    cfg_copy["ACTIVE_ARCH"] = "pi_gru"
    scorecard = nb_ns["build_and_export_eval_scorecard"](
        five_split,
        mhe_res,
        gate_c4,
        cfg_copy,
        scorecard_path,
    )
    assert scorecard_path.is_file()
    loaded_sc = json.loads(scorecard_path.read_text(encoding="utf-8"))
    assert isinstance(loaded_sc, dict) and isinstance(scorecard, dict)
    assert "splits" in loaded_sc
    assert "mhe_benchmark" in loaded_sc
    assert "gate_c4_reference" in loaded_sc

    required_metric_keys = {
        "n_windows",
        "rmse_bar",
        "mae_bar",
        "p95_bar",
        "p_in_rmse_bar",
        "p_out_rmse_bar",
        "linepack_rmse_t",
        "linepack_rel_rmse",
        "predictions_all_finite",
    }
    for sp in EVAL_SPLITS:
        assert sp in loaded_sc["splits"], f"Missing split {sp!r} in eval_scorecard.json"
        sp_baselines = loaded_sc["splits"][sp]["baselines"]
        assert "pi_gru" in sp_baselines, f"Missing 'pi_gru' under splits.{sp}.baselines"
        model_buckets = sp_baselines["pi_gru"]
        assert "overall" in model_buckets, f"Missing 'overall' bucket for pi_gru on {sp}"
        for wcls, metrics in model_buckets.items():
            assert wcls in ("overall", *WINDOW_CLASSES)
            assert required_metric_keys.issubset(set(metrics.keys())), (
                f"Missing metric keys for ({sp}, pi_gru, {wcls}): "
                f"{sorted(required_metric_keys - set(metrics.keys()))}"
            )
            assert int(metrics["n_windows"]) > 0
            assert metrics["predictions_all_finite"] is True
            for mk in (
                "rmse_bar",
                "mae_bar",
                "p95_bar",
                "p_in_rmse_bar",
                "p_out_rmse_bar",
                "linepack_rmse_t",
                "linepack_rel_rmse",
            ):
                assert math.isfinite(float(metrics[mk])), (
                    f"Non-finite {mk}={metrics[mk]} for ({sp}, pi_gru, {wcls})"
                )


# ==============================================================================
# Test 6 — SPEC-COLAB-BUDGET-V1.0 Auto-Hardware Profile & Budget Defaults
# ==============================================================================


def test_auto_hardware_profile_and_budget_defaults(nb_ns: Dict[str, Any]) -> None:
    """Verify SPEC-COLAB-BUDGET-V1.0 §2.1 hardware tiers, CONFIG defaults, and study naming."""
    auto_hw = nb_ns["auto_hardware_profile"]

    t4 = auto_hw(
        allow_cpu_fallback=True,
        gpu_name_override="Tesla T4",
        vram_gb_override=15.0,
        sm_major_override=7,
        bf16_supported_override=False,
        avail_ram_gib_override=12.5,
        enable_cuda_tuning=False,
    )
    assert t4["tier"] == "t4"
    assert t4["batch_size"] == 256
    assert t4["amp_dtype"] == torch.float16
    assert t4["use_scaler"] is True
    assert t4["use_torch_compile"] is False
    assert t4["preload_ram"] is False
    assert t4["num_workers"] == 2

    l4_hi = auto_hw(
        allow_cpu_fallback=True,
        gpu_name_override="NVIDIA L4",
        vram_gb_override=22.5,
        sm_major_override=8,
        bf16_supported_override=True,
        avail_ram_gib_override=50.0,
        enable_cuda_tuning=False,
    )
    assert l4_hi["tier"] == "l4"
    assert l4_hi["batch_size"] == 512
    assert l4_hi["amp_dtype"] == torch.bfloat16
    assert l4_hi["use_scaler"] is False
    assert l4_hi["use_torch_compile"] is True
    assert l4_hi["compile_mode"] == "reduce-overhead"
    assert l4_hi["preload_ram"] is True
    assert l4_hi["num_workers"] == 0

    l4_low_ram = auto_hw(
        allow_cpu_fallback=True,
        gpu_name_override="NVIDIA L4",
        vram_gb_override=22.5,
        sm_major_override=8,
        bf16_supported_override=True,
        avail_ram_gib_override=14.0,
        enable_cuda_tuning=False,
    )
    assert l4_low_ram["tier"] == "l4"
    assert l4_low_ram["preload_ram"] is False
    assert l4_low_ram["num_workers"] == 2

    a100 = auto_hw(
        allow_cpu_fallback=True,
        gpu_name_override="NVIDIA A100-SXM4-40GB",
        vram_gb_override=40.0,
        sm_major_override=8,
        bf16_supported_override=True,
        avail_ram_gib_override=80.0,
        enable_cuda_tuning=False,
    )
    assert a100["tier"] == "a100"
    assert a100["batch_size"] == 512
    assert a100["amp_dtype"] == torch.bfloat16
    assert a100["use_scaler"] is False
    assert a100["use_torch_compile"] is True
    assert a100["compile_mode"] == "reduce-overhead"
    assert a100["preload_ram"] is True
    assert a100["num_workers"] == 0

    # Verify SPEC-COLAB-BUDGET-V1.0 defaults in CONFIG & BUDGET_CONFIG
    cfg = nb_ns["CONFIG"]
    bcfg = nb_ns["BUDGET_CONFIG"]
    assert cfg["N_TRIALS"] == 12
    assert cfg["HPO_MIN_EPOCHS"] == 4
    assert cfg["HPO_MAX_EPOCHS"] == 18
    assert cfg["HPO_REDUCTION_FACTOR"] == 3
    assert cfg["HPO_TRAIN_FRACTION"] == pytest.approx(0.50)
    assert cfg["HPO_E_START"] == 3
    assert cfg["HPO_E_RAMP"] == 5
    assert cfg["STAGE_B_EPOCHS"] == 80
    assert cfg["EARLY_STOP_PATIENCE"] == 12
    assert cfg["GRAD_EVERY_N_STEPS"] == 4
    assert cfg["MAX_GRAD_SAMPLES"] == 32
    assert cfg["OPTUNA_STUDY_SUFFIX"] == "v1_budget"
    assert bcfg["MAX_SESSION_HOURS"] == pytest.approx(4.0)
    assert bcfg["SAFETY_MARGIN_HOURS"] == pytest.approx(0.5)
    assert bcfg["MAX_EPOCH_SECONDS_WARN"] == pytest.approx(150.0)
    json.dumps(cfg)  # CONFIG must remain strictly JSON-serializable

    # Study naming preserves legacy name when suffix is empty and appends _v1_budget otherwise
    assert nb_ns["resolve_optuna_study_name"](cfg).endswith("_v1_budget")
    legacy_cfg = {**cfg, "OPTUNA_STUDY_SUFFIX": ""}
    assert not nb_ns["resolve_optuna_study_name"](legacy_cfg).endswith("_v1_budget")


# ==============================================================================
# Test 7 — InMemoryTensorDataset & Deterministic 50% Stratified Subsetting Parity
# ==============================================================================


def test_in_memory_tensor_dataset_and_stratified_subsetting(nb_ns: Dict[str, Any]) -> None:
    """Verify InMemoryTensorDataset fast path & exact 50% stratified parity vs ParquetShardDataset."""
    nb_ns["clear_in_memory_dataset_cache"]()
    try:
        # 1. Full val split parity between streaming ParquetShardDataset and InMemoryTensorDataset
        stream_full = nb_ns["make_dataloader"](
            PILOT_PROJ_DIR,
            split="val",
            batch_size=64,
            shuffle=False,
            num_workers=0,
            preload_ram=False,
            subset_fraction=1.0,
        )
        ram_full = nb_ns["make_dataloader"](
            PILOT_PROJ_DIR,
            split="val",
            batch_size=64,
            shuffle=False,
            num_workers=2,  # Must be forced to 0 when preload_ram=True
            preload_ram=True,
            subset_fraction=1.0,
        )
        assert isinstance(ram_full.dataset, nb_ns["InMemoryTensorDataset"])
        assert ram_full.num_workers == 0
        assert len(ram_full.dataset) == len(stream_full.dataset)

        s_batches = list(stream_full)
        r_batches = list(ram_full)
        assert len(s_batches) == len(r_batches)
        for sb, rb in zip(s_batches, r_batches):
            assert sb["scenario_id"] == rb["scenario_id"]
            assert sb["window_class"] == rb["window_class"]
            for key in REQUIRED_BATCH_TENSOR_SHAPES:
                assert torch.equal(sb[key], rb[key]), f"Mismatch in {key!r} between stream and RAM loader"

        # 2. 50% deterministic class-stratified subset parity between BOTH loaders
        stream_half = nb_ns["make_dataloader"](
            PILOT_PROJ_DIR,
            split="val",
            batch_size=64,
            shuffle=False,
            num_workers=0,
            seed=20261205,
            preload_ram=False,
            subset_fraction=0.50,
        )
        ram_half = nb_ns["make_dataloader"](
            PILOT_PROJ_DIR,
            split="val",
            batch_size=64,
            shuffle=False,
            num_workers=0,
            seed=20261205,
            preload_ram=True,
            subset_fraction=0.50,
        )
        n_full = len(ram_full.dataset)
        n_half = len(ram_half.dataset)
        assert abs(n_half - n_full / 2.0) <= len(WINDOW_CLASSES)
        assert len(stream_half.dataset) == n_half

        sh_sids = [sid for b in stream_half for sid in b["scenario_id"]]
        rh_sids = [sid for b in ram_half for sid in b["scenario_id"]]
        sh_t0s = [int(t) for b in stream_half for t in b["t0_s"].tolist()]
        rh_t0s = [int(t) for b in ram_half for t in b["t0_s"].tolist()]
        assert sh_sids == rh_sids and sh_t0s == rh_t0s

        # Verify class stratification preserves every populated class at ~50%
        full_counts = {
            c: sum(1 for w in ram_full.dataset.window_class if w == c) for c in WINDOW_CLASSES
        }
        half_wcs = [w for b in ram_half for w in b["window_class"]]
        for cls_name, cnt in full_counts.items():
            if cnt > 0:
                got = sum(1 for w in half_wcs if w == cls_name)
                assert abs(got - round(0.5 * cnt)) <= 1

        # 3. Shuffled epoch order changes deterministically via set_epoch()
        ram_shuf = nb_ns["make_dataloader"](
            PILOT_PROJ_DIR,
            split="val",
            batch_size=32,
            shuffle=True,
            seed=20261205,
            epoch=1,
            preload_ram=True,
            subset_fraction=0.50,
        )
        ram_shuf.dataset.set_epoch(1)
        ep1_a = [int(t) for b in ram_shuf for t in b["t0_s"].tolist()]
        ram_shuf.dataset.set_epoch(1)
        ep1_b = [int(t) for b in ram_shuf for t in b["t0_s"].tolist()]
        ram_shuf.dataset.set_epoch(2)
        ep2 = [int(t) for b in ram_shuf for t in b["t0_s"].tolist()]
        assert ep1_a == ep1_b
        assert ep1_a != ep2
    finally:
        nb_ns["clear_in_memory_dataset_cache"]()


# ==============================================================================
# Test 8 — Subsampled L_grad Gating, Warmup No-Grad & Fused RNN Verification
# ==============================================================================


def test_subsampled_l_grad_and_warmup_no_grad(
    nb_ns: Dict[str, Any],
    pilot_components: Dict[str, Any],
) -> None:
    """Verify step_idx % 4 == 0 gating, max_grad_samples cap, 4x scaling, and alpha_warm==0 fast path."""
    nb_ns["seed_everything"](20261205)
    device = pilot_components["device"]
    normalizer = pilot_components["normalizer"]
    pvt_table = pilot_components["pvt_table"]
    dsti = pilot_components["dsti"]

    batch = _collect_mixed_steady_transient_batch(nb_ns, n_steady=4, n_transient=4)
    hp = _compact_hparams(nb_ns, "pi_gru")
    model = nb_ns["build_model"]("pi_gru", hp, normalizer, dsti, pvt_table=pvt_table).to(device)
    model.train()

    # Confirm PIGRU & PILSTM use fused nn.GRU / nn.LSTM without any Python time-step loop
    assert isinstance(model.encoder, torch.nn.GRU) and isinstance(model.decoder, torch.nn.GRU)
    lstm_m = nb_ns["build_model"]("pi_lstm", _compact_hparams(nb_ns, "pi_lstm"), normalizer, dsti, pvt_table)
    assert isinstance(lstm_m.encoder, torch.nn.LSTM) and isinstance(lstm_m.decoder, torch.nn.LSTM)
    assert nb_ns["maybe_compile_model"](model, enabled=True, device=device) is model
    assert nb_ns["unwrap_model"](model) is model

    criterion = nb_ns["PhysicsInformedLoss"](
        pvt_table,
        normalizer,
        w1=1.0,
        w2=0.25,
        w3=0.50,
        w4=1.0,
        w5=0.10,
        e_start=3,
        e_ramp=5,
        grad_every_n_steps=4,
        max_grad_samples=2,
        grad_subsample_frac=1.0,
    )

    x_n = normalizer.norm_x_hist(batch["X_hist"])
    u_n = normalizer.norm_u_fut(batch["U_fut"])
    th_n = normalizer.norm_theta(batch["theta"])
    preds = model(x_n, batch["P_0_ends"], u_n, th_n)

    # 1. Warmup epoch <= 3 => alpha_warm == 0.0: L_eos/L_mass diagnostic-only (no grad), L_grad == 0
    out_ep1 = criterion(preds, batch, epoch=1, model=model, compute_grad_penalty=True, step_idx=0)
    assert float(out_ep1["alpha_warm"]) == pytest.approx(0.0)
    assert out_ep1["L_eos"].requires_grad is False
    assert out_ep1["L_mass"].requires_grad is False
    assert float(out_ep1["L_grad"].item()) == pytest.approx(0.0)
    assert torch.isfinite(out_ep1["L_eos"]) and torch.isfinite(out_ep1["L_mass"])

    # 2. Epoch 4 (e_start=3, e_ramp=5) => alpha_warm == 0.20; L_grad active only on step_idx % 4 == 0
    for s_idx in (1, 2, 3):
        out_skip = criterion(preds, batch, epoch=4, model=model, compute_grad_penalty=True, step_idx=s_idx)
        assert float(out_skip["alpha_warm"]) == pytest.approx(0.20)
        assert out_skip["L_eos"].requires_grad is True
        assert out_skip["L_mass"].requires_grad is True
        assert float(out_skip["L_grad"].item()) == pytest.approx(0.0)
        assert out_skip["L_grad"].requires_grad is False

    # Spy on raw model batch size during L_grad double-backward to verify max_grad_samples=2 cap
    seen_sub_bsz: List[int] = []
    orig_forward = model.forward

    def _spy_forward(xh: torch.Tensor, p0: torch.Tensor, uf: torch.Tensor, th: torch.Tensor) -> Any:
        seen_sub_bsz.append(int(xh.shape[0]))
        return orig_forward(xh, p0, uf, th)

    model.forward = _spy_forward  # type: ignore[method-assign]
    try:
        out_act = criterion(preds, batch, epoch=4, model=model, compute_grad_penalty=True, step_idx=4)
    finally:
        model.forward = orig_forward  # type: ignore[method-assign]

    assert seen_sub_bsz == [2], f"Expected max_grad_samples=2 cap, observed steady slice sizes {seen_sub_bsz}"
    assert out_act["L_grad"].requires_grad is True
    assert torch.isfinite(out_act["L_grad"]) and float(out_act["L_grad"].item()) >= 0.0
    out_act["total"].backward()


# ==============================================================================
# Test 9 — Watchdog Gate (Stage-B Resume, Epoch Warning & Optuna Budget Callback)
# ==============================================================================


def test_watchdog_gate_hpo_and_stage_b_resume(
    tmp_path: Path,
    nb_ns: Dict[str, Any],
    pilot_components: Dict[str, Any],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify BUDGET_CONFIG watchdog math, ep_wall_s warning, Stage-B pause/resume, and HPO halt."""
    import sys
    import types

    get_bstat = nb_ns["get_session_budget_status"]

    # 1. Budget status math: default 4.0h/0.5h cutoff=3.5h, short 0.05h test clamps margin cleanly
    st_ok = get_bstat({"MAX_SESSION_HOURS": 4.0, "SAFETY_MARGIN_HOURS": 0.5}, session_start=1000.0, now=1000.0 + 3.4 * 3600.0)
    assert st_ok["cutoff_h"] == pytest.approx(3.5) and st_ok["exceeded"] is False
    st_over = get_bstat({"MAX_SESSION_HOURS": 4.0, "SAFETY_MARGIN_HOURS": 0.5}, session_start=1000.0, now=1000.0 + 3.6 * 3600.0)
    assert st_over["exceeded"] is True

    st_short_start = get_bstat({"MAX_SESSION_HOURS": 0.05, "SAFETY_MARGIN_HOURS": 0.5}, session_start=1000.0, now=1001.0)
    assert st_short_start["cutoff_h"] == pytest.approx(0.05) and st_short_start["exceeded"] is False
    st_short_done = get_bstat({"MAX_SESSION_HOURS": 0.05, "SAFETY_MARGIN_HOURS": 0.5}, session_start=1000.0, now=1000.0 + 200.0)
    assert st_short_done["exceeded"] is True

    # 2. Stage-B 1-epoch watchdog pause -> checkpoint_last.pt saved -> clean resume on re-run
    device = pilot_components["device"]
    normalizer = pilot_components["normalizer"]
    pvt_table = pilot_components["pvt_table"]
    dsti = pilot_components["dsti"]
    run_dir = tmp_path / "runs" / "stage_b_watchdog"
    hp = _compact_hparams(nb_ns, "pi_gru")
    hp["batch_size"] = 8

    # Deterministic clock helper so watchdog tests use exact MAX_SESSION_HOURS=0.05 without timing flakiness
    clock_now = [1000.0]
    monkeypatch.setattr(nb_ns["time"], "time", lambda: clock_now[0])

    orig_train_epoch = nb_ns["train_one_epoch"]

    def _advancing_train_epoch(*args: Any, **kwargs: Any) -> Dict[str, Any]:
        res = orig_train_epoch(*args, **kwargs)
        clock_now[0] += 200.0  # Advance 200 s (> 0.05 h = 180 s) during each trained epoch
        return res

    monkeypatch.setitem(nb_ns, "train_one_epoch", _advancing_train_epoch)

    cfg_pause = dict(nb_ns["CONFIG"])
    cfg_pause.update(
        {
            "ACTIVE_ARCH": "pi_gru",
            "STAGE_B_EPOCHS": 2,
            "EARLY_STOP_PATIENCE": 12,
            "BATCH_SIZE": 8,
            "EVAL_BATCH_SIZE": 16,
            "NUM_WORKERS": 0,
            "PRELOAD_RAM": False,
            "USE_TORCH_COMPILE": False,
            "BUDGET_CONFIG": {
                "MAX_SESSION_HOURS": 0.05,  # Exact Spec §6 Watchdog Gate value (180 s)
                "SAFETY_MARGIN_HOURS": 0.5,
                "MAX_EPOCH_SECONDS_WARN": 0.0001,  # Guarantees [THROUGHPUT WARN] diagnostic fires
            },
        }
    )
    paths = {
        "projection_dir": PILOT_PROJ_DIR,
        "run_dir": run_dir,
        "optuna_db_path": tmp_path / "runs" / "optuna_pi_gru.db",
    }

    _, res1 = nb_ns["run_stage_b_training"](
        cfg_pause,
        paths,
        normalizer,
        dsti,
        pvt_table,
        device,
        amp_dtype=None,
        use_scaler=False,
        hparams=hp,
        max_train_steps=1,
        max_val_batches=1,
        session_start=1000.0,
    )
    out1 = capsys.readouterr().out
    assert "[THROUGHPUT WARN]" in out1
    assert "ep 001/002" in out1
    assert res1["epochs_completed"] == 1
    assert res1["budget_stopped"] is True
    assert Path(res1["checkpoint_last_path"]).is_file()
    ckpt_last = torch.load(res1["checkpoint_last_path"], map_location="cpu", weights_only=False)
    assert "best_val_j" in ckpt_last and "model_state_dict" in ckpt_last

    # Resume with generous budget -> completes remaining epoch(s) seamlessly
    clock_now[0] = 2000.0
    cfg_resume = dict(cfg_pause)
    cfg_resume["BUDGET_CONFIG"] = {
        "MAX_SESSION_HOURS": 4.0,
        "SAFETY_MARGIN_HOURS": 0.5,
        "MAX_EPOCH_SECONDS_WARN": 150.0,
    }
    _, res2 = nb_ns["run_stage_b_training"](
        cfg_resume,
        paths,
        normalizer,
        dsti,
        pvt_table,
        device,
        amp_dtype=None,
        use_scaler=False,
        hparams=hp,
        max_train_steps=1,
        max_val_batches=1,
        session_start=2000.0,
    )
    assert res2["epochs_completed"] == 2
    assert res2["budget_stopped"] is False

    # 3. Watchdog Gate on run_optuna_hpo: halts cleanly before Trial 02, exports best_hparams.json, resumes
    fake_optuna = types.ModuleType("optuna")

    class _TrialPruned(Exception):
        pass

    class _TrialState:
        COMPLETE = "COMPLETE"
        PRUNED = "PRUNED"
        WAITING = "WAITING"

    class _FakeTrial:
        def __init__(self, number: int, enqueued: Optional[Dict[str, Any]] = None) -> None:
            self.number = number
            self.params: Dict[str, Any] = {}
            self.user_attrs: Dict[str, Any] = {}
            self.intermediate_values: Dict[int, float] = {}
            self.state = _TrialState.WAITING
            self.value: Optional[float] = None
            self._enqueued = dict(enqueued or {})

        def suggest_categorical(self, name: str, choices: Sequence[Any]) -> Any:
            val = self._enqueued.get(name, choices[0])
            self.params[name] = val
            return val

        def suggest_float(self, name: str, low: float, high: float, *, log: bool = False) -> float:
            val = float(self._enqueued.get(name, 0.5 * (low + high)))
            self.params[name] = val
            return val

        def report(self, value: float, step: int) -> None:
            self.intermediate_values[int(step)] = float(value)

        def should_prune(self) -> bool:
            return False

        def set_user_attr(self, key: str, value: Any) -> None:
            self.user_attrs[key] = value

    _study_registry: Dict[str, Any] = {}

    class _FakeStudy:
        def __init__(self, study_name: str) -> None:
            self.study_name = study_name
            self.trials: List[_FakeTrial] = []
            self._queue: List[Dict[str, Any]] = []
            self._stopped = False

        def enqueue_trial(self, params: Dict[str, Any]) -> None:
            self._queue.append(dict(params))

        def stop(self) -> None:
            self._stopped = True

        @property
        def best_trial(self) -> _FakeTrial:
            done = [t for t in self.trials if t.state == _TrialState.COMPLETE and t.value is not None]
            return min(done, key=lambda t: float(t.value))

        def optimize(self, func: Any, n_trials: int, gc_after_trial: bool = True, callbacks: Sequence[Any] = ()) -> None:
            self._stopped = False
            for _ in range(int(n_trials)):
                if self._stopped:
                    break
                enq = self._queue.pop(0) if self._queue else {}
                tr = _FakeTrial(len(self.trials), enqueued=enq)
                self.trials.append(tr)
                try:
                    tr.value = float(func(tr))
                    tr.state = _TrialState.COMPLETE
                except _TrialPruned:
                    tr.state = _TrialState.PRUNED
                for cb in callbacks:
                    cb(self, tr)
                if self._stopped:
                    break

    fake_optuna.TrialPruned = _TrialPruned
    fake_optuna.trial = types.SimpleNamespace(TrialState=_TrialState)
    fake_optuna.samplers = types.SimpleNamespace(TPESampler=lambda **kw: kw)
    fake_optuna.pruners = types.SimpleNamespace(HyperbandPruner=lambda **kw: kw)
    fake_optuna.importance = types.SimpleNamespace(get_param_importances=lambda study: {"learning_rate": 1.0})

    def _create_study(**kw: Any) -> _FakeStudy:
        key = f"{kw['storage']}::{kw['study_name']}"
        if key not in _study_registry:
            _study_registry[key] = _FakeStudy(kw["study_name"])
        return _study_registry[key]

    fake_optuna.create_study = _create_study
    monkeypatch.setitem(sys.modules, "optuna", fake_optuna)

    # Compact architecture dimensions during fake-optuna CPU run for speed
    orig_build = nb_ns["build_model"]

    def _fast_build(arch: str, hp_in: Any, norm: Any, d: Any, pvt_table: Any = None) -> Any:
        return orig_build(arch, _compact_hparams(nb_ns, arch), norm, d, pvt_table=pvt_table)

    monkeypatch.setitem(nb_ns, "build_model", _fast_build)

    hpo_run_dir = tmp_path / "runs" / "hpo_watchdog_run"
    hpo_paths = {
        "projection_dir": PILOT_PROJ_DIR,
        "run_dir": hpo_run_dir,
        "optuna_db_path": tmp_path / "runs" / "optuna_pi_gru.db",
    }
    clock_now[0] = 3000.0
    hpo_cfg = dict(cfg_pause)
    hpo_cfg.update(
        {
            "N_TRIALS": 2,
            "HPO_MIN_EPOCHS": 1,
            "HPO_MAX_EPOCHS": 1,
            "HPO_TRAIN_FRACTION": 0.50,
            "BUDGET_CONFIG": {
                "MAX_SESSION_HOURS": 0.05,  # Trial 0 advances clock by 200 s (> 180 s) -> halts before Trial 1
                "SAFETY_MARGIN_HOURS": 0.5,
                "MAX_EPOCH_SECONDS_WARN": 150.0,
            },
        }
    )
    hpo_res1 = nb_ns["run_optuna_hpo"](
        hpo_cfg,
        hpo_paths,
        normalizer,
        dsti,
        pvt_table,
        device,
        amp_dtype=None,
        use_scaler=False,
        max_train_steps=1,
        max_val_batches=1,
        session_start=3000.0,
    )
    assert hpo_res1["budget_stopped"] is True
    assert hpo_res1["n_complete"] == 1
    assert (hpo_run_dir / "best_hparams.json").is_file()
    assert hpo_res1["hparams"]["weight_decay"] == pytest.approx(1.0e-4)
    assert hpo_res1["hparams"]["w4"] == pytest.approx(1.0)
    assert hpo_res1["hparams"]["w5"] == pytest.approx(0.10)

    # Re-run with fresh budget -> resumes cleanly and completes Trial 2
    clock_now[0] = 4000.0
    hpo_cfg_resume = dict(hpo_cfg)
    hpo_cfg_resume["BUDGET_CONFIG"] = {
        "MAX_SESSION_HOURS": 4.0,
        "SAFETY_MARGIN_HOURS": 0.5,
        "MAX_EPOCH_SECONDS_WARN": 150.0,
    }
    hpo_res2 = nb_ns["run_optuna_hpo"](
        hpo_cfg_resume,
        hpo_paths,
        normalizer,
        dsti,
        pvt_table,
        device,
        amp_dtype=None,
        use_scaler=False,
        max_train_steps=1,
        max_val_batches=1,
        session_start=4000.0,
    )
    assert hpo_res2["budget_stopped"] is False
    assert hpo_res2["n_complete"] == 2

