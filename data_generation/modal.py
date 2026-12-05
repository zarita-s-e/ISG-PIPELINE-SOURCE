"""Full-rank 38-mode interior spatial modal basis & %02d naming helpers (SPEC-DG-V4.1 FIX-06 & §7.2).

Subtracting the linear endpoint chord across N=40 nodes forces r_0 = r_39 = 0,
leaving exactly 38 linearly independent interior degrees of freedom (i=1..38).
The default analytical orthonormal DST-I basis Psi in R^{38x38} satisfies
Psi^T Psi = Psi Psi^T = I_38 to machine precision (< 1e-14) with zero data
leakage and exact float64 nodal reconstruction (< 1e-12 bar).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

N_NODES: int = 40
N_INTERIOR_MODES: int = N_NODES - 2  # 38 interior DOFs (i = 1..38)
N_SEGMENTS: int = N_NODES - 1  # 39 staggered segments (j = 0..38)

VALID_MODAL_BASES: Tuple[str, ...] = ("dst_i_orthonormal", "train_pod_svd")


def mode_column_names(n_modes: int = N_INTERIOR_MODES) -> List[str]:
    """Return strict %02d zero-padded modal column names (`mode_psi_00`..`mode_psi_37`)."""
    if n_modes != N_INTERIOR_MODES and n_modes < 1:
        raise ValueError(f"n_modes must be >= 1, got {n_modes}")
    return [f"mode_psi_{m:02d}" for m in range(int(n_modes))]


def delta_flow_column_names(n_segments: int = N_SEGMENTS) -> List[str]:
    """Return strict %02d zero-padded segment flow deviation names (`delta_F_seg_00`..`delta_F_seg_38`)."""
    if n_segments < 1:
        raise ValueError(f"n_segments must be >= 1, got {n_segments}")
    return [f"delta_F_seg_{j:02d}" for j in range(int(n_segments))]


def node_pressure_column_names(n_nodes: int = N_NODES) -> List[str]:
    """Return strict %02d zero-padded nodal pressure names (`P_node_00`..`P_node_39`)."""
    return [f"P_node_{i:02d}" for i in range(int(n_nodes))]


def segment_flow_column_names(n_segments: int = N_SEGMENTS) -> List[str]:
    """Return strict %02d zero-padded segment flow names (`F_seg_00`..`F_seg_38`)."""
    return [f"F_seg_{j:02d}" for j in range(int(n_segments))]


def node_temperature_column_names(n_nodes: int = N_NODES) -> List[str]:
    """Return strict %02d zero-padded nodal temperature names (`T_node_00`..`T_node_39`)."""
    return [f"T_node_{i:02d}" for i in range(int(n_nodes))]


def verify_orthonormality(psi_basis: np.ndarray, tol: float = 1e-14) -> float:
    """Verify ||Psi^T Psi - I||_inf < tol and ||Psi Psi^T - I||_inf < tol; return max error."""
    psi = np.asarray(psi_basis, dtype=np.float64)
    if psi.ndim != 2 or psi.shape[0] != psi.shape[1]:
        raise ValueError(f"Modal basis Psi must be square 2-D, got shape {psi.shape}")
    eye = np.eye(psi.shape[0], dtype=np.float64)
    err_left = float(np.max(np.abs(psi.T @ psi - eye)))
    err_right = float(np.max(np.abs(psi @ psi.T - eye)))
    err = max(err_left, err_right)
    if not np.isfinite(err) or err >= tol:
        raise ValueError(
            f"Modal basis failed orthonormality check: max |Psi^T Psi - I| = {err:.3e} >= {tol:.3e}"
        )
    return err


def build_dst1_interior_basis(n_nodes: int = N_NODES) -> np.ndarray:
    """Construct the analytical orthonormal DST-I interior basis Psi in R^{(N-2)x(N-2)}.

    For N=40 (38 interior nodes i=1..38, modes m=0..37):
        Psi_{m, i-1} = sqrt(2 / 39) * sin((m + 1) * pi * i / 39)
    """
    if n_nodes < 3:
        raise ValueError(f"n_nodes must be >= 3 to have interior DOFs, got {n_nodes}")
    n_int = int(n_nodes) - 2
    denom = float(n_int + 1)
    m = np.arange(n_int, dtype=np.float64)[:, None]  # 0..n_int-1
    i = np.arange(1, n_int + 1, dtype=np.float64)[None, :]  # 1..n_int
    psi = np.sqrt(2.0 / denom) * np.sin((m + 1.0) * np.pi * i / denom)
    verify_orthonormality(psi, tol=1e-14)
    return psi


def fit_train_pod_svd_basis(
    residuals_int_train: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit an orthonormal full-rank interior POD basis via SVD strictly on train residuals.

    Parameters
    ----------
    residuals_int_train : np.ndarray
        Interior chord residuals of shape ``(..., 38)`` from the ``train`` split only.

    Returns
    -------
    psi_basis : np.ndarray
        Orthonormal ``(38, 38)`` float64 matrix whose rows are right singular vectors ``V^T``.
    singular_values : np.ndarray
        Singular values from the SVD.
    """
    arr = np.asarray(residuals_int_train, dtype=np.float64)
    if arr.ndim < 2:
        raise ValueError(f"Expected residuals array with ndim >= 2, got shape {arr.shape}")
    n_int = arr.shape[-1]
    mat = arr.reshape(-1, n_int)
    if mat.shape[0] < 1:
        raise ValueError("Cannot fit POD basis on empty training residual matrix.")
    if not np.all(np.isfinite(mat)):
        raise ValueError("Training residuals contain non-finite values.")

    _, singular_values, vt = np.linalg.svd(mat, full_matrices=True)
    psi = np.array(vt, dtype=np.float64, copy=True)

    # Canonicalize sign of each mode deterministically (largest-magnitude entry positive).
    for row_idx in range(psi.shape[0]):
        max_col = int(np.argmax(np.abs(psi[row_idx])))
        if psi[row_idx, max_col] < 0.0:
            psi[row_idx] *= -1.0

    verify_orthonormality(psi, tol=1e-13)
    return psi, np.asarray(singular_values, dtype=np.float64)


def compute_endpoint_chord(
    P_in: Union[float, np.ndarray],
    P_out: Union[float, np.ndarray],
    n_nodes: int = N_NODES,
) -> np.ndarray:
    """Compute the linear endpoint chord P_chord(x_i) = (1 - x_i/L) P_0 + (x_i/L) P_{N-1}."""
    s = np.linspace(0.0, 1.0, int(n_nodes), dtype=np.float64)
    p0 = np.asarray(P_in, dtype=np.float64)
    p1 = np.asarray(P_out, dtype=np.float64)
    return (1.0 - s) * p0[..., None] + s * p1[..., None]


def compute_chord_residual(P_nodes: np.ndarray) -> np.ndarray:
    """Subtract the linear endpoint chord from nodal pressures P_nodes (shape (..., N))."""
    P = np.asarray(P_nodes, dtype=np.float64)
    if P.ndim < 1 or P.shape[-1] < 3:
        raise ValueError(f"P_nodes must have last axis >= 3, got shape {P.shape}")
    chord = compute_endpoint_chord(P[..., 0], P[..., -1], n_nodes=P.shape[-1])
    residual = P - chord
    # Enforce exact zeros at endpoints (eliminating sub-ULP subtraction noise).
    residual[..., 0] = 0.0
    residual[..., -1] = 0.0
    return residual


def project_interior_modes(P_nodes: np.ndarray, psi_basis: np.ndarray) -> np.ndarray:
    """Project 40-node pressures onto the 38-mode interior basis: c = Psi @ r_int."""
    psi = np.asarray(psi_basis, dtype=np.float64)
    r_int = compute_chord_residual(P_nodes)[..., 1:-1]
    if r_int.shape[-1] != psi.shape[1]:
        raise ValueError(
            f"Interior node count {r_int.shape[-1]} does not match basis width {psi.shape[1]}."
        )
    return r_int @ psi.T


def project_pressure_profile(
    P_nodes: np.ndarray,
    psi_basis: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Decompose nodal pressures into endpoint pressures, overall drop dP, and 38 modal coeffs."""
    P = np.asarray(P_nodes, dtype=np.float64)
    P_ends = np.stack((P[..., 0], P[..., -1]), axis=-1)
    mode_dP_bar = P[..., 0] - P[..., -1]
    coeffs = project_interior_modes(P, psi_basis)
    return {
        "P_ends": P_ends,
        "mode_dP_bar": mode_dP_bar,
        "mode_coeffs": coeffs,
    }


def reconstruct_pressure_profile(
    P_ends: np.ndarray,
    mode_coeffs: np.ndarray,
    psi_basis: np.ndarray,
) -> np.ndarray:
    """Invert the 38-mode interior projection: P_int = P_chord_int + Psi^T c."""
    ends = np.asarray(P_ends, dtype=np.float64)
    coeffs = np.asarray(mode_coeffs, dtype=np.float64)
    psi = np.asarray(psi_basis, dtype=np.float64)
    if ends.shape[-1] != 2:
        raise ValueError(f"P_ends must have last axis 2, got shape {ends.shape}")
    if coeffs.shape[-1] != psi.shape[0]:
        raise ValueError(
            f"mode_coeffs last axis {coeffs.shape[-1]} does not match basis rows {psi.shape[0]}."
        )
    n_nodes = psi.shape[1] + 2
    chord = compute_endpoint_chord(ends[..., 0], ends[..., 1], n_nodes=n_nodes)
    P_rec = chord.copy()
    P_rec[..., 1:-1] = chord[..., 1:-1] + coeffs @ psi
    P_rec[..., 0] = ends[..., 0]
    P_rec[..., -1] = ends[..., 1]
    return P_rec


def save_modal_basis(
    path: Union[str, Path],
    psi_basis: np.ndarray,
    *,
    basis_type: str = "dst_i_orthonormal",
    singular_values: Optional[np.ndarray] = None,
    source_split: Optional[str] = None,
) -> Path:
    """Save modal basis matrix and metadata to `modal_basis.npz`."""
    if basis_type not in VALID_MODAL_BASES:
        raise ValueError(
            f"Unsupported modal_basis {basis_type!r}. Expected one of {VALID_MODAL_BASES}."
        )
    psi = np.asarray(psi_basis, dtype=np.float64)
    err = verify_orthonormality(psi, tol=1e-13 if basis_type == "train_pod_svd" else 1e-14)
    n_modes = psi.shape[0]
    n_nodes = psi.shape[1] + 2
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "psi": psi,
        "basis_type": np.asarray(basis_type),
        "n_nodes": np.asarray(n_nodes, dtype=np.int32),
        "n_modes": np.asarray(n_modes, dtype=np.int32),
        "mode_names": np.asarray(mode_column_names(n_modes)),
        "orthonormality_err": np.asarray(err, dtype=np.float64),
        "source_split": np.asarray(source_split if source_split is not None else "analytical"),
    }
    if singular_values is not None:
        payload["singular_values"] = np.asarray(singular_values, dtype=np.float64)
    np.savez(out_path, **payload)
    return out_path


def load_modal_basis(path: Union[str, Path]) -> Dict[str, Any]:
    """Load `modal_basis.npz` and return dict containing `psi` and metadata."""
    in_path = Path(path)
    with np.load(in_path, allow_pickle=False) as data:
        out: Dict[str, Any] = {
            "psi": np.asarray(data["psi"], dtype=np.float64),
            "basis_type": str(data["basis_type"].item()),
            "n_nodes": int(data["n_nodes"].item()),
            "n_modes": int(data["n_modes"].item()),
            "mode_names": [str(x) for x in data["mode_names"].tolist()],
            "orthonormality_err": float(data["orthonormality_err"].item()),
            "source_split": str(data["source_split"].item()),
        }
        if "singular_values" in data:
            out["singular_values"] = np.asarray(data["singular_values"], dtype=np.float64)
    return out
