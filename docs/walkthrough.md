# Walkthrough — GEO Capacitance Multiplier Calibration

## What Was Built

A standalone calibration script ([geo_kc_calibration.py](file:///home/zarita/Desktop/ISG/ISG%20Pipeline/KBA-HRM%20Pipeline%20Simulator%2031-03-26/geo_kc_calibration.py)) that finds the optimal capacitance multiplier k_c by comparing DCS flow-integrated linepack against PVT-predicted linepack. No existing files were modified.

## Three Progressive Models

| Model | Parameters | R² | RMSE |
|-------|-----------|-----|------|
| **M1**: Constant k_c | 1 | 0.767 | 771.5 t |
| **M2**: k_c + Drift | 2 | 0.986 | 186.6 t |
| **M3**: Adaptive k_c(P,T,\|dP/dt\|) + Drift | 5 | **0.996** | 97.2 t |

### Key Finding: Flow Meter Drift Dominates

The jump from M1 (R²=0.77) to M2 (R²=0.99) is almost entirely explained by a **systematic flow meter bias** of ~125 tonnes/day. This drift accumulates during steady-state periods where ΔM_th ≈ 0, causing the single-k_c model to "derail" as observed.

### Model 3 — Adaptive k_c Parameters

| Parameter | Value | Physical Meaning |
|-----------|-------|-----------------|
| k₀ (base) | 1.003 | Baseline capacitance ≈ 1.0 → PVT model is physically accurate |
| k_P (pressure) | +0.008 | Weak pressure sensitivity (normalized) |
| k_T (temperature) | −0.051 | Temperature profile errors slightly reduce effective storage |
| k_dP (\|dP/dt\|) | +0.001 | Near-zero →transient regime has negligible effect on k_c |
| b_drift | +5,248 kg/h | Systematic flow meter bias (~126 t/day) |

> [!IMPORTANT]
> The base k_c ≈ 1.00 with drift correction means the **pipeline geometry and PVT model are correct**. The original k_c = 0.73 was an artifact of flow meter bias being absorbed into the capacitance multiplier.

### k_c(t) Time Series
- Mean: 1.003 | Range: 0.877 – 1.106
- The variation is modest (±5%), confirming the PVT model captures the physics well once drift is removed.

## Output

- **Plot**: [geo_kc_calibration_result.html](file:///home/zarita/Desktop/ISG/ISG%20Pipeline/KBA-HRM%20Pipeline%20Simulator%2031-03-26/geo_kc_calibration_result.html) — 3-panel interactive Plotly visualization with dark theme
  - Panel 1: Cumulative linepack curves (DCS vs all 3 models)
  - Panel 2: Residuals comparison
  - Panel 3: Adaptive k_c(t) time series

## Verification

- Script runs successfully with `/home/zarita/anaconda3/bin/python geo_kc_calibration.py`
- R² = 0.996 for best model (excellent fit)
- k_c range [0.88 – 1.11] is physically reasonable
- HTML plot generated at 1700×1050 resolution
