# ==============================================================================
# MACHINE LEARNING WINDOW EXTRACTION
# ------------------------------------------------------------------------------
# Once a pipeline scenario is successfully simulated, the resulting continuous
# time-series is sliced into discrete "Windows" to train supervised ML models.
# This module implements the sliding window logic, strictly enforcing the
# separation of History (Lookback) and Future (Target/Horizon) to guarantee
# zero temporal data leakage.
#
# TARGETS USE ΔP (DELTA PRESSURE):
#   Future pressure targets are grounded as ΔP = P(t) − P(t₀), where t₀ is
#   the exact boundary between history and future (the last history timestep).
#   This ensures the model's first prediction is anchored to P₀ + ΔP.
#   Both boundary node pressures and internal spatial pressures (P_node_*)
#   are converted to ΔP.
# ==============================================================================

import pandas as pd
import numpy as np
from typing import List, Dict, Any
from dataclasses import dataclass, field
from ..config import WindowsConfig


@dataclass
class MLWindow:
    """
    A self-contained machine learning sample.
    Contains the input features (history) and the target labels (future).
    """

    scenario_id: str

    # Reference time 't' indicating the exact border between history and future
    t_start: float

    # Intended application: "forecasting" (predicting future state) or "what_if"
    mode: str

    # DataFrame of past states: time <= t_start
    history_df: pd.DataFrame

    # DataFrame of future states to predict: time > t_start
    target_df: pd.DataFrame

    # Dictionary containing contextual metadata (e.g., event labels)
    metadata: Dict[str, Any]

    # Classification of the window ('steady_state', 'mild_transient', 'heavy_transient')
    window_class: str = "unknown"

    # Conditioning parameters from the simulation sweep
    conditioning: Dict[str, float] = field(default_factory=dict)

    # Anchor pressures P₀ at the history/future boundary (for reconstructing absolute P)
    p0_anchors: Dict[str, float] = field(default_factory=dict)


# ---- Pressure column identification helpers ----

_BOUNDARY_PRESSURE_COLS = ["inlet_pressure_Pa", "outlet_pressure_Pa"]


def _identify_pressure_columns(df: pd.DataFrame) -> List[str]:
    """Return all pressure columns present in a DataFrame.

    Includes boundary pressures (inlet/outlet) and spatial node pressures
    (P_node_0, P_node_1, …) when save_full_state was enabled.
    """
    spatial = sorted([c for c in df.columns if c.startswith("P_node_")])
    boundary = [c for c in _BOUNDARY_PRESSURE_COLS if c in df.columns]
    return boundary + spatial


def _compute_delta_pressure(
    target_df: pd.DataFrame,
    p0_anchors: Dict[str, float],
    pressure_cols: List[str],
) -> pd.DataFrame:
    """Convert absolute pressure columns in *target_df* to ΔP = P(t) − P₀.

    The anchor values P₀ come from the **last** row of the history window
    (time = t_start) so that the first model prediction can be reconstructed
    as P₀ + ΔP without any data leakage.

    Original columns are renamed from ``<col>`` to ``delta_<col>`` so that
    downstream consumers can distinguish ΔP targets from absolute pressures
    in the history block.
    """
    df = target_df.copy()
    for col in pressure_cols:
        if col in df.columns and col in p0_anchors:
            df[f"delta_{col}"] = df[col] - p0_anchors[col]
            df.drop(columns=[col], inplace=True)
    return df


# ---- Conditioning parameter helpers ----

_CONDITIONING_COLS = ["roughness_multiplier", "kc_multiplier", "inlet_drift_kg_s"]


def _extract_conditioning(trajectory_df: pd.DataFrame) -> Dict[str, float]:
    """Read the (constant) conditioning scalars from the trajectory DataFrame."""
    cond: Dict[str, float] = {}
    for col in _CONDITIONING_COLS:
        if col in trajectory_df.columns:
            cond[col] = float(trajectory_df[col].iloc[0])
    return cond


def generate_windows(
    trajectory_df: pd.DataFrame,
    scenario_id: str,
    config: WindowsConfig,
    seed: int = None,
) -> List[MLWindow]:
    """
    Sweep a sliding window across a continuous trajectory to generate discrete ML samples.

    Context:
    The raw output from the SciPy ODE solver has variable time steps due to its adaptive
    nature. Machine learning models (like Transformers or LSTMs) typically require fixed
    time intervals. This function first interpolates the data onto a rigid, regular grid,
    and then slices it into History and Target blocks without causing target leakage.

    Target Grounding:
    All future pressure targets (boundary *and* spatial P_node_*) are converted from
    absolute pressure to ΔP = P(t) − P(t₀), where t₀ is the last history timestep.
    The P₀ anchor values are stored in the MLWindow for reconstruction.
    """

    rng = np.random.default_rng(seed)

    # Extract conditioning parameters (constant per trajectory)
    conditioning = _extract_conditioning(trajectory_df)

    # Drop conditioning columns from the time-series to avoid polluting features
    ts_cols_to_drop = [c for c in _CONDITIONING_COLS if c in trajectory_df.columns]
    df = trajectory_df.drop(columns=ts_cols_to_drop) if ts_cols_to_drop else trajectory_df

    t_min = df["time_s"].min()
    t_max = df["time_s"].max()

    dt = config.ml_sampling_dt_seconds

    # Create the rigid, regularly spaced time array
    target_times = np.arange(t_min, t_max + dt, dt)

    # Perform strictly causal interpolation using forward fill
    df_sorted = df.sort_values("time_s")
    target_df_times = pd.DataFrame({"time_s": target_times})

    # merge_asof finds the last value in df_sorted where time_s <= target_times
    resampled_df = pd.merge_asof(
        target_df_times, df_sorted, on="time_s", direction="backward"
    )

    resampled_df.set_index("time_s", inplace=True)

    # Identify all pressure columns for ΔP conversion (boundary + spatial)
    all_pressure_cols = _identify_pressure_columns(resampled_df)

    windows = []

    # Convert configuration parameters from minutes to seconds
    hist_len_s = config.history_length_minutes * 60.0
    fcst_len_s = config.forecast_horizon_minutes * 60.0
    stride_s = config.stride_minutes * 60.0

    # t_start is the earliest point where we have a full history buffer available
    t_start = t_min + hist_len_s

    # t_end is the latest point where we still have enough room for a full forecast horizon
    t_end = t_max - fcst_len_s

    current_t = t_start

    # Slide the window forward by `stride_s` until we run out of data
    while current_t <= t_end:
        # -------------------------------------------------------------
        # HISTORY SLICE (Features)
        # -------------------------------------------------------------
        # Slice bounds: [current_t - hist_len, current_t] (inclusive of current_t)
        # We use a 1e-6 tolerance to avoid floating-point edge exclusion errors.
        hist_mask = (resampled_df.index >= current_t - hist_len_s - 1e-6) & (
            resampled_df.index <= current_t + 1e-6
        )
        history_df = resampled_df.loc[hist_mask].copy()

        # -------------------------------------------------------------
        # TARGET SLICE (Labels)
        # -------------------------------------------------------------
        # Slice bounds: (current_t, current_t + fcst_len]
        # Crucially EXCLUSIVE of current_t. This guarantees strict causal separation.
        tgt_mask = (resampled_df.index > current_t + 1e-6) & (
            resampled_df.index <= current_t + fcst_len_s + 1e-6
        )
        target_df = resampled_df.loc[tgt_mask].copy()

        # Normalize time indices so that each window starts relatively at t=0
        history_df.index = history_df.index - current_t
        target_df.index = target_df.index - current_t

        # Ensure we actually grabbed data before appending
        if len(history_df) > 0 and len(target_df) > 0:

            # ---------------------------------------------------------
            # P₀ ANCHOR EXTRACTION
            # ---------------------------------------------------------
            # The last row of the history is at time t=0 (after normalization).
            # Its pressure values serve as the P₀ anchor for ΔP grounding.
            last_hist_row = history_df.iloc[-1]
            p0_anchors: Dict[str, float] = {}
            for col in all_pressure_cols:
                if col in last_hist_row.index:
                    p0_anchors[col] = float(last_hist_row[col])

            # ---------------------------------------------------------
            # ΔP CONVERSION (Target only)
            # ---------------------------------------------------------
            target_df = _compute_delta_pressure(target_df, p0_anchors, all_pressure_cols)

            # ---------------------------------------------------------
            # DATA LEAKAGE PREVENTION (EXCLUDE SPATIAL SENSORS)
            # ---------------------------------------------------------
            # Real-world ML models only observe boundary conditions.
            # Drop interior spatial states from history (inputs) and target (except delta_P).
            hist_drop = [c for c in history_df.columns if c.startswith("P_node_") or c.startswith("F_seg_") or c.startswith("T_node_")]
            history_df.drop(columns=hist_drop, inplace=True, errors='ignore')
            
            tgt_drop = [c for c in target_df.columns if c.startswith("F_seg_") or c.startswith("T_node_")]
            target_df.drop(columns=tgt_drop, inplace=True, errors='ignore')

            # -------------------------------------------------------------
            # CLASSIFICATION & FILTERING
            # ---------------------------------------------------------
            # Classification uses the absolute ΔP range in the target window.
            # Since targets are now stored as ΔP, the range is equivalent:
            # max(ΔP) − min(ΔP) == max(P) − min(P).
            if "delta_inlet_pressure_Pa" in target_df.columns:
                p_col = "delta_inlet_pressure_Pa"
            elif "delta_outlet_pressure_Pa" in target_df.columns:
                p_col = "delta_outlet_pressure_Pa"
            else:
                p_col = None

            p_delta = target_df[p_col].max() - target_df[p_col].min() if p_col else 0.0

            f_delta = 0.0
            for f_col in ["inlet_flow_kg_s", "outlet_flow_kg_s"]:
                if f_col in target_df.columns:
                    f_delta = max(
                        f_delta, target_df[f_col].max() - target_df[f_col].min()
                    )

            if p_delta > 300000.0 or f_delta > 15.0:
                w_class = "heavy_transient"
            elif p_delta < 50000.0 and f_delta <= 5.0:
                w_class = "steady_state"
            else:
                w_class = "mild_transient"

            # Filter steady state windows to prevent test benchmark skew by ss prediction domination.
            # Keep explicitly stable scenarios.
            keep_ratio = getattr(config, "keep_steady_state_ratio", 0.05)
            is_stable_scenario = (
                "stable" in scenario_id.lower()
                or getattr(config, "mode", "") == "stable"
            )

            if w_class == "steady_state" and not is_stable_scenario:
                if rng.random() > keep_ratio:
                    current_t += stride_s
                    continue

            window = MLWindow(
                scenario_id=scenario_id,
                t_start=current_t,
                mode=config.mode if hasattr(config, "mode") else "forecasting",
                history_df=history_df.reset_index(),  # Bring time_s back as a regular column
                target_df=target_df.reset_index(),
                metadata={},
                window_class=w_class,
                conditioning=conditioning,
                p0_anchors=p0_anchors,
            )
            windows.append(window)

        current_t += stride_s

    return windows


def save_windows(windows: List[MLWindow], output_path: str):
    """
    Serialize the generated ML Windows to disk using the highly compressed Parquet format.

    Context:
    To optimize downstream loading by PyTorch DataLoaders, the windows are flattened
    into a partitioned tabular structure: 'history', 'future_prescribed_inputs'
    (boundary conditions the model receives), and 'future_responses' (the labels it predicts).

    Conditioning parameters and P₀ anchor values are stored as scalar columns on
    every row so that downstream consumers can reconstruct absolute pressures and
    condition the model on simulation physics parameters.
    """
    if not windows:
        return

    import os

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    records = []
    for i, w in enumerate(windows):
        base_meta = {
            "window_id": i,
            "scenario_id": w.scenario_id,
            "window_t_start": w.t_start,
            "mode": w.mode,
            "window_class": w.window_class,
        }

        # Add conditioning parameters as scalar columns
        for cond_key, cond_val in w.conditioning.items():
            base_meta[f"cond_{cond_key}"] = cond_val

        # Add P₀ anchor values for absolute pressure reconstruction
        for p0_key, p0_val in w.p0_anchors.items():
            base_meta[f"p0_{p0_key}"] = p0_val

        # 1. History Block (All available states up to time t — absolute pressures)
        hist = w.history_df.copy()
        for k, v in base_meta.items():
            hist[k] = v
        hist["partition"] = "history"
        records.append(hist)

        # 2. Future Prescribed Inputs Block
        # These are the boundary flows that are *given* to the model for the future period.
        # The model needs to know what actions the operator takes to predict the response.
        input_cols = ["time_s"]
        for col in ["inlet_flow_kg_s", "outlet_flow_kg_s", "inlet_temperature_K", "outlet_temperature_K"]:
            if col in w.target_df.columns:
                input_cols.append(col)

        fut_in = w.target_df[input_cols].copy()
        for k, v in base_meta.items():
            fut_in[k] = v
        fut_in["partition"] = "future_prescribed_inputs"
        records.append(fut_in)

        # 3. Future Responses Block
        # These are the ΔP pressures (delta_*), temperatures, linepacks, and spatial
        # ΔP targets (delta_P_node_*) that the ML model is being trained to predict.
        response_cols = [
            c
            for c in w.target_df.columns
            if c not in ["inlet_flow_kg_s", "outlet_flow_kg_s", "inlet_temperature_K", "outlet_temperature_K"]
        ]
        tgt = w.target_df[response_cols].copy()
        for k, v in base_meta.items():
            tgt[k] = v
        tgt["partition"] = "future_responses"
        records.append(tgt)

    # Combine everything into a massive flat dataframe and compress
    df = pd.concat(records, ignore_index=True)
    df.to_parquet(output_path, index=False)
