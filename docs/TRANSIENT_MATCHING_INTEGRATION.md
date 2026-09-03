# Technical Documentation: Transient Matching & GEO Calibration Integration

This document explains how the **Global Event Optimization (GEO)** calibration results are linked to the **KBA-HRM Pipeline Digital Twin** simulation engine.

---

## 1. Parameters Determination
The parameters are determined in the `Transient Matching` tab via the `geo_kc_calibration.py` module, which performs a multivariate linear regression (OLS) against 371 hours of DCS data.

| Parameter | Symbol | Source | Physical Meaning |
|-----------|:------:|:-------|:-----------------|
| **Baseline k_c** | $k_0$ | OLS Intercept | Global volume/PVT correction factor. |
| **Drift ε** | $b$ | OLS Time-coeff | Systematic net flow meter bias [kg/h]. |
| **Sensitivities** | $\beta_i$ | OLS Coeffs | How $k_c$ adapts to pressure, temp, and rate-of-change. |

---

## 2. Sensor Drift Implementation
The drift $\varepsilon$ [kg/h] represents a systematic discrepancy between mass entering and leaving the pipeline. In the simulation, we apply this correction at the **Boundary Conditions**.

**Conversion**: $\text{eps}_{\text{sec}} = \text{Drift} / 3600 \quad [\text{kg/s}]$

### Allocation Policies:
Depending on your selection in the UI (Inlet, Outlet, or Split), the correction is applied as follows:

*   **Inlet Only**: $m_{\text{in, simulated}} = m_{\text{in, dcs}} - \text{eps}_{\text{sec}}$
*   **Outlet Only**: $m_{\text{out, simulated}} = m_{\text{out, dcs}} + \text{eps}_{\text{sec}}$
*   **Split (50/50)**: 
    - $m_{\text{in, simulated}} = m_{\text{in, dcs}} - 0.5 \cdot \text{eps}_{\text{sec}}$
    - $m_{\text{out, simulated}} = m_{\text{out, dcs}} + 0.5 \cdot \text{eps}_{\text{sec}}$

This ensures that the **Net Flow** used by the physics engine is adjusted by exactly the drift identified during calibration.

---

## 3. Capacitance Multiplier (k_c) Implementation
The effective capacitance of each node in the pipeline is scaled by the multiplier $k_c(t)$.

### Nodal Physics Equation:
$$\frac{\mathrm{d}P_i}{\mathrm{d}t} = \frac{\dot{m}_{\text{in, node}} - \dot{m}_{\text{out, node}}}{k_c(t) \cdot C_{\text{nom, } i}}$$

where $C_{\text{nom, } i} = V_{\text{node}} \cdot \frac{\partial \rho}{\partial P}$ is the theoretical nodal capacitance.

### Adaptive Model Evaluation (Model 3):
At every time-step of the ODE integrator, the engine re-evaluates the adaptive features to update $k_c(t)$:

1.  **Pressure**: Spatially averaged $P$ [bar].
2.  **Temperature**: Spatially averaged $T$ [°C].
3.  **Net Flow**: Instantaneous $\dot{m}_{\text{in}} - \dot{m}_{\text{out}}$ [kg/s].
4.  **dp/dt**: Absolute average pressure rate-of-change [bar/h], approximated from the net mass flow and current capacitance.

**Normalization**: The features are standardized using the exact means ($\mu$) and standard deviations ($\sigma$) found during your calibration dataset analysis.

---

## 4. Verification in Reports
When **Drift** and **k_c** are active, the simulation's progress metrics are updated:

1.  **Mass Conservation Analysis**: The target net flow for checking conservation is now the **drift-corrected** flow. 
2.  **Line Pack Analysis**: The total inventory $M(t)$ is calculated using $k_c \cdot \sum (\rho_i \cdot V_i)$, ensuring that the "Line Pack Change" matches your DCS matching expectations.

---

> [!NOTE]
> If the simulation results appear "not to change" significantly, it is likely because the calibrated $k_c$ is very close to 1.0 (e.g. 1.0065 = 0.65% change). Such a correction is physically significant for long-term mass balance but visually subtle in pressure plots.
