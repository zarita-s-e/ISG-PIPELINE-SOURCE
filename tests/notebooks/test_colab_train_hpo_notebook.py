"""Automated pre-flight verification tests for ``notebooks/colab_gpu_train_hpo_v4_1.ipynb``.

Implements Section 8 of ``SPEC-COLAB-TRAIN-HPO-V1.0``:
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
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "colab_gpu_train_hpo_v4_1.ipynb"
PILOT_PROJ_DIR = (
    REPO_ROOT / "data" / "projections" / "pool-v4.1-pilot__proj_1h_lh13_lf168_modal_scada"
)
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
    1: ("CONFIG", "seed_everything", "detect_device_and_amp"),
    2: ("ensure_colab_dependencies",),
    3: ("stage_dataset_and_assets",),
    4: ("PipelineNormalizer", "ParquetShardDataset", "TorchPVTTable", "run_pvt_parity_gate"),
    5: ("DSTIReconstructor", "warmup_alpha", "PhysicsInformedLoss"),
    6: ("BasePipelineSurrogate", "PIGRU", "PILSTM", "FNOFiLM", "PipelineTransformer", "build_model"),
    7: ("train_one_epoch", "evaluate_split", "compute_hpo_objective", "fit_model"),
    8: ("suggest_hparams", "run_optuna_hpo"),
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
    if DIST_PVT_PATH.is_file():
        return DIST_PVT_PATH
    assert FALLBACK_PVT_PATH.is_file(), (
        f"Neither {DIST_PVT_PATH} nor fallback {FALLBACK_PVT_PATH} exists on disk."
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

    # 1. Optuna suggest_hparams §5.2 exact bounds & choices across all 4 architectures
    expected_specs: Dict[str, Dict[str, Any]] = {
        "pi_gru": {
            "cat": {
                "hidden_dim": {128, 192, 256, 384},
                "num_layers": {2, 3, 4},
                "batch_size": {64, 128, 256},
            },
            "flt": {
                "dropout": (0.0, 0.20, False),
                "learning_rate": (3.0e-4, 3.0e-3, True),
                "weight_decay": (1.0e-6, 1.0e-3, True),
            },
        },
        "pi_lstm": {
            "cat": {
                "hidden_dim": {128, 192, 256, 384},
                "num_layers": {2, 3, 4},
                "batch_size": {64, 128, 256},
            },
            "flt": {
                "dropout": (0.0, 0.20, False),
                "learning_rate": (3.0e-4, 3.0e-3, True),
                "weight_decay": (1.0e-6, 1.0e-3, True),
            },
        },
        "fno_film": {
            "cat": {
                "width": {64, 96, 128, 192},
                "num_layers": {3, 4, 6},
                "fourier_modes": {16, 24, 32, 48},
                "batch_size": {64, 128},
            },
            "flt": {
                "dropout": (0.0, 0.15, False),
                "learning_rate": (5.0e-4, 4.0e-3, True),
                "weight_decay": (1.0e-6, 1.0e-3, True),
            },
        },
        "transformer": {
            "cat": {
                "d_model": {128, 192, 256},
                "num_layers": {3, 4, 6},
                "n_heads": {4, 8},
                "batch_size": {64, 128},
            },
            "flt": {
                "dropout": (0.05, 0.25, False),
                "learning_rate": (1.0e-4, 1.5e-3, True),
                "weight_decay": (1.0e-5, 1.0e-2, True),
            },
        },
    }
    physics_weight_bounds: Dict[str, Tuple[float, float]] = {
        "w2": (0.05, 1.0),
        "w3": (0.05, 1.0),
        "w4": (0.2, 2.0),
        "w5": (0.0, 0.5),
    }

    for arch, spec in expected_specs.items():
        trial = _MockOptunaTrial()
        hp = nb_ns["suggest_hparams"](trial, arch)
        assert isinstance(hp, dict)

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
