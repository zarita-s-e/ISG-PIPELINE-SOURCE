# Global Event Optimization for Pipeline Capacitance Calibration

**A Data-Driven Framework for Extracting the Effective Storage Capacity of Long-Distance Gas Transmission Pipelines from Operational SCADA Data**

---

*ISG HRM TECH-PUITS — KBA-HRM Pipeline Digital Twin*
*ZARITA Salah Eddine — April 2026*

---

## Abstract

We present a systematic methodology for calibrating the transient storage capacity of a 450 km natural gas pipeline digital twin against field measurements. The classical approach—computing an instantaneous capacitance multiplier $k_c$ at every time step via derivative matching—is shown to be numerically unstable due to division by noisy pressure derivatives. We develop instead a **Global Event Optimization (GEO)** framework that operates on *cumulative* mass balances, eliminating differentiation entirely. Three progressively refined models are formulated: (1) a single global $k_c$, (2) $k_c$ with a linear drift correction for systematic flow meter bias, and (3) an adaptive $k_c$ that varies with operational parameters (pressure, temperature, pressure rate-of-change) plus drift. Applied to 371 hours of DCS data from the KBA-HRM pipeline, the models achieve $R^2$ values of 0.767, 0.986, and 0.996, respectively. The analysis reveals that the dominant source of model-data mismatch is not capacitance error but a systematic flow meter bias of approximately 126 tonnes/day. Once this drift is corrected, the effective capacitance multiplier converges to $k_c \approx 1.00$, validating the pipeline geometry and PVT model.

---

## 1. Introduction

### 1.1 The Linepack Calibration Problem

Transmission gas pipelines store significant quantities of gas within their volume—a phenomenon known as **linepack**. The mass of gas stored at any instant is:

$$M(t) = \int_0^L \rho\bigl(P(x,t),\, T(x,t)\bigr) \cdot A \;\mathrm{d}x$$

where $\rho$ is the gas density (a function of local pressure $P$ and temperature $T$), $A$ is the pipe cross-sectional area, and $L$ is the pipeline length. For a digital twin to accurately predict transient behavior—surge dynamics, emergency depressurization, or demand-supply imbalances—the model's linepack response must match the physical pipeline.

In practice, the model's computed linepack may deviate from reality due to:

1. **Volume uncertainties**: Unknown exact inner diameter after manufacturing tolerances, weld intrusions, or liquid holdup.
2. **PVT model limitations**: Equation-of-state accuracy, compositional uncertainties, or lookup table interpolation error.
3. **Measurement errors**: Flow meters, pressure transmitters, and temperature sensors each carry systematic and random errors.
4. **Lumped-parameter averaging**: Using spatially averaged $P$ and $T$ rather than the full distributed profile.

To account for these effects collectively, we introduce a **capacitance multiplier** $k_c$ such that the model's effective storage volume is $k_c \cdot V_{\text{pipe}}$ rather than the nominal $V_{\text{pipe}}$.

### 1.2 Limitations of Local Derivative Matching

The conventional approach computes $k_c$ at every time step from the mass conservation equation:

$$k_c(t) = \frac{\dot{m}_{\text{in}}(t) - \dot{m}_{\text{out}}(t)}{C_{\text{pipe}}(t) \cdot \dfrac{\mathrm{d}\bar{P}}{\mathrm{d}t}}$$

where $C_{\text{pipe}} = V_{\text{pipe}} \cdot \partial\rho/\partial P$ is the theoretical pipeline capacitance and $\bar{P}$ is the mean pipeline pressure.

This formulation suffers from a fundamental numerical pathology: **when pressure is approximately constant** (steady-state or near-equilibrium conditions), the denominator $\mathrm{d}\bar{P}/\mathrm{d}t \to 0$, causing $k_c \to \pm\infty$. Even with aggressive signal conditioning (Savitzky-Golay filters, moving averages), the resulting $k_c$ time series exhibits:

- Extreme outliers (values of $10^2$ to $10^6$) near steady-state transitions
- Heavy dependence on filter width and polynomial order
- Ambiguous statistical reduction to a single representative value

### 1.3 Proposed Approach: Global Event Optimization

We reformulate the calibration as a **regression problem on cumulative mass balances**, replacing differentiation with integration. This transformation has three critical advantages:

1. **Noise immunity**: Integration is a smoothing operator; high-frequency sensor noise cancels algebraically over the integration window.
2. **No derivatives required**: The $\mathrm{d}\bar{P}/\mathrm{d}t \to 0$ singularity is structurally eliminated.
3. **Closed-form solution**: The optimal $k_c$ (and its extensions) can be computed exactly via ordinary least squares.

---

## 2. Mathematical Framework

### 2.1 System Description

Consider a pipeline of length $L$, internal diameter $D$, and cross-sectional area $A = \pi D^2 / 4$. The nominal pipe volume is:

$$V_{\text{pipe}} = A \cdot L$$

The pipeline is instrumented with flow meters ($\dot{m}_{\text{in}}$, $\dot{m}_{\text{out}}$), pressure transmitters ($P_{\text{in}}$, $P_{\text{out}}$), and temperature sensors ($T_{\text{in}}$, $T_{\text{out}}$) at the inlet and outlet.

Data is sampled at uniform intervals $\Delta t$ (here, $\Delta t = 3600$ s = 1 hour), giving discrete time indices $i = 0, 1, \ldots, N-1$.

### 2.2 DCS Cumulative Mass Change

The net mass flow into the pipeline at time $t_i$ is:

$$\dot{m}_{\text{net}}(t_i) = \dot{m}_{\text{in}}(t_i) - \dot{m}_{\text{out}}(t_i)$$

The cumulative mass accumulated in the pipeline (relative to $t_0$) is obtained by trapezoidal integration:

$$\Delta M_{\text{DCS}}(t_i) = \sum_{k=0}^{i-1} \frac{\dot{m}_{\text{net}}(t_k) + \dot{m}_{\text{net}}(t_{k+1})}{2} \cdot \Delta t \quad , \quad \Delta M_{\text{DCS}}(t_0) = 0$$

This quantity represents the **observed** linepack change, subject to flow meter accuracy. Any systematic bias $\varepsilon$ in the flow meters (e.g., $\dot{m}_{\text{measured}} = \dot{m}_{\text{true}} + \varepsilon$) causes $\Delta M_{\text{DCS}}$ to drift linearly in time:

$$\Delta M_{\text{DCS}}^{\text{biased}}(t) = \Delta M_{\text{DCS}}^{\text{true}}(t) + \varepsilon \cdot t$$

### 2.3 Model-Predicted Mass Change

Using a PVT model (here, a pre-computed lookup table from CoolProp), the density is evaluated at the spatially averaged conditions:

$$\bar{P}(t_i) = \frac{P_{\text{in}}(t_i) + P_{\text{out}}(t_i)}{2} \quad , \quad \bar{T}(t_i) = \frac{T_{\text{in}}(t_i) + T_{\text{out}}(t_i)}{2}$$

The theoretical mass change is:

$$\Delta M_{\text{th}}(t_i) = V_{\text{pipe}} \cdot \Bigl[\rho\bigl(\bar{P}(t_i),\, \bar{T}(t_i)\bigr) - \rho\bigl(\bar{P}(t_0),\, \bar{T}(t_0)\bigr)\Bigr]$$

Note that $\Delta M_{\text{th}}$ depends only on the **state** (P, T) at each time step, not on any time derivative. This is the key advantage: even if $P$ changes by only 0.01 bar over an hour, the density difference is computed without division by a near-zero quantity.

### 2.4 Lumped-Parameter Approximation

The use of spatially averaged $\bar{P}$ and $\bar{T}$ constitutes a **lumped-parameter** approximation of the distributed integral:

$$M(t) = \int_0^L \rho\bigl(P(x,t),\, T(x,t)\bigr) \cdot A \;\mathrm{d}x \;\approx\; V_{\text{pipe}} \cdot \rho\bigl(\bar{P}(t),\, \bar{T}(t)\bigr)$$

This approximation is valid when the pressure and temperature profiles are approximately linear along the pipeline, which holds for gas transmission systems under normal operating conditions. The capacitance multiplier $k_c$ partially absorbs the error introduced by this approximation.

---

## 3. Model Formulations

### 3.1 Model 1: Constant Capacitance Multiplier

**Formulation:**

$$\Delta M_{\text{model}}(t_i) = k_c \cdot \Delta M_{\text{th}}(t_i)$$

**Objective:**

$$\min_{k_c} \; J_1 = \sum_{i=1}^{N-1} \Bigl[\Delta M_{\text{DCS}}(t_i) - k_c \cdot \Delta M_{\text{th}}(t_i)\Bigr]^2$$

**Solution:**

Setting $\partial J_1 / \partial k_c = 0$:

$$-2 \sum_{i=1}^{N-1} \Bigl[\Delta M_{\text{DCS}}(t_i) - k_c \cdot \Delta M_{\text{th}}(t_i)\Bigr] \cdot \Delta M_{\text{th}}(t_i) = 0$$

$$k_c = \frac{\displaystyle\sum_{i=1}^{N-1} \Delta M_{\text{DCS}}(t_i) \cdot \Delta M_{\text{th}}(t_i)}{\displaystyle\sum_{i=1}^{N-1} \Bigl[\Delta M_{\text{th}}(t_i)\Bigr]^2}$$

Or in vector notation, defining $\mathbf{y} = [\Delta M_{\text{DCS}}(t_1), \ldots]^\top$ and $\mathbf{x} = [\Delta M_{\text{th}}(t_1), \ldots]^\top$:

$$\boxed{k_c = \frac{\mathbf{x}^\top \mathbf{y}}{\mathbf{x}^\top \mathbf{x}}}$$

This is the classical **zero-intercept linear regression** solution.

**Limitation:** If the flow meters carry a systematic bias $\varepsilon$, the cumulative mass $\Delta M_{\text{DCS}}$ drifts linearly. The constant $k_c$ attempts to absorb this drift by distorting the capacitance estimate.

---

### 3.2 Model 2: Capacitance Multiplier with Drift Correction

**Physical motivation:**

Flow meters in gas service are typically rated at ±0.5–2% of reading. For a pipeline carrying approximately 115 kg/s through both the inlet and outlet meters, a combined bias of 1.5 kg/s ≈ 5,400 kg/h ≈ 130 tonnes/day is plausible. Over a 15-day dataset, this accumulates to approximately 1,950 tonnes—comparable in magnitude to transient linepack variations.

**Formulation:**

$$\Delta M_{\text{model}}(t_i) = k_c \cdot \Delta M_{\text{th}}(t_i) + b \cdot t_i$$

where $b$ [kg/h] is the drift rate representing the net systematic meter bias.

**Objective:**

$$\min_{k_c,\, b} \; J_2 = \sum_{i=1}^{N-1} \Bigl[\Delta M_{\text{DCS}}(t_i) - k_c \cdot \Delta M_{\text{th}}(t_i) - b \cdot t_i\Bigr]^2$$

**Solution:**

This is a standard two-variable linear regression. Define the design matrix and target vector:

$$\mathbf{X} = \begin{bmatrix} \Delta M_{\text{th}}(t_1) & t_1 \\ \Delta M_{\text{th}}(t_2) & t_2 \\ \vdots & \vdots \\ \Delta M_{\text{th}}(t_{N-1}) & t_{N-1} \end{bmatrix} \quad , \quad \mathbf{y} = \begin{bmatrix} \Delta M_{\text{DCS}}(t_1) \\ \Delta M_{\text{DCS}}(t_2) \\ \vdots \\ \Delta M_{\text{DCS}}(t_{N-1}) \end{bmatrix}$$

The ordinary least squares (OLS) solution is:

$$\boxed{\boldsymbol{\beta} = \begin{pmatrix} k_c \\ b \end{pmatrix} = (\mathbf{X}^\top \mathbf{X})^{-1} \mathbf{X}^\top \mathbf{y}}$$

**Interpretation of drift rate $b$:**

The drift $b$ can be expressed as an equivalent flow meter error:

$$\varepsilon_{\text{meter}} = \frac{b}{3600} \;\; \text{[kg/s]}$$

and as a percentage of throughput:

$$\varepsilon_{\%} = \frac{\varepsilon_{\text{meter}}}{\bar{\dot{m}}_{\text{throughput}}} \times 100\%$$

---

### 3.3 Model 3: Adaptive Capacitance Multiplier with Operational Dependence

**Physical motivation:**

Even after drift correction, the effective pipeline capacitance may vary with operating conditions:

1. **Pressure dependence**: Gas compressibility $Z(P,T)$ is nonlinear. At higher pressures, $\partial\rho/\partial P$ decreases (the gas is less compressible), so the lumped-parameter approximation error changes with pressure level.

2. **Temperature dependence**: The assumed spatial temperature profile $T(x)$ may deviate from reality. Errors in the temperature model propagate through the density function and affect the computed $\Delta M_{\text{th}}$.

3. **Rate-of-change dependence**: During rapid transients ($|\mathrm{d}P/\mathrm{d}t|$ large), the lumped-parameter model may underestimate or overestimate storage because the spatial pressure profile departs from the assumed linear shape.

**Formulation:**

$$k_c(t_i) = k_0 + k_P \cdot \tilde{P}(t_i) + k_T \cdot \tilde{T}(t_i) + k_{dP} \cdot |\widetilde{\mathrm{d}P/\mathrm{d}t}|(t_i)$$

$$\Delta M_{\text{model}}(t_i) = k_c(t_i) \cdot \Delta M_{\text{th}}(t_i) + b \cdot t_i$$

where tildes denote standardized (zero-mean, unit-variance) operational parameters:

$$\tilde{P}(t_i) = \frac{\bar{P}(t_i) - \mu_P}{\sigma_P} \quad , \quad \tilde{T}(t_i) = \frac{\bar{T}(t_i) - \mu_T}{\sigma_T} \quad , \quad |\widetilde{\mathrm{d}P/\mathrm{d}t}|(t_i) = \frac{|\mathrm{d}\bar{P}/\mathrm{d}t|(t_i) - \mu_{dP}}{\sigma_{dP}}$$

Standardization ensures that the regression coefficients $k_P$, $k_T$, $k_{dP}$ are **directly comparable** in magnitude, and the intercept $k_0$ represents the capacitance at mean operating conditions.

**Expansion into linear form:**

Substituting and rearranging:

$$\Delta M_{\text{DCS}}(t_i) = k_0 \cdot \underbrace{\Delta M_{\text{th}}(t_i)}_{X_0} + k_P \cdot \underbrace{\tilde{P}_i \cdot \Delta M_{\text{th}}(t_i)}_{X_1} + k_T \cdot \underbrace{\tilde{T}_i \cdot \Delta M_{\text{th}}(t_i)}_{X_2} + k_{dP} \cdot \underbrace{|\widetilde{\mathrm{d}P/\mathrm{d}t}|_i \cdot \Delta M_{\text{th}}(t_i)}_{X_3} + b \cdot \underbrace{t_i}_{X_4}$$

This is a **standard multivariate linear regression** with 5 features and 5 parameters. The interaction terms ($\tilde{P}_i \cdot \Delta M_{\text{th}}$, etc.) are products of the operational parameter with the theoretical mass change—this structure ensures that the operational parameters modulate the capacitance effect proportionally to the density change magnitude.

**Design matrix:**

$$\mathbf{X} = \begin{bmatrix} \Delta M_{\text{th}}^{(1)} & \tilde{P}_1 \Delta M_{\text{th}}^{(1)} & \tilde{T}_1 \Delta M_{\text{th}}^{(1)} & |\widetilde{dP/dt}|_1 \Delta M_{\text{th}}^{(1)} & t_1 \\ \vdots & \vdots & \vdots & \vdots & \vdots \\ \Delta M_{\text{th}}^{(N-1)} & \tilde{P}_{N-1} \Delta M_{\text{th}}^{(N-1)} & \tilde{T}_{N-1} \Delta M_{\text{th}}^{(N-1)} & |\widetilde{dP/dt}|_{N-1} \Delta M_{\text{th}}^{(N-1)} & t_{N-1} \end{bmatrix}$$

**Solution:**

$$\boxed{\boldsymbol{\beta} = \begin{pmatrix} k_0 \\ k_P \\ k_T \\ k_{dP} \\ b \end{pmatrix} = (\mathbf{X}^\top \mathbf{X})^{-1} \mathbf{X}^\top \mathbf{y}}$$

**Reconstruction of time-varying $k_c$:**

Once $\boldsymbol{\beta}$ is determined, the full $k_c(t)$ series can be reconstructed:

$$k_c(t_i) = k_0 + k_P \cdot \tilde{P}_i + k_T \cdot \tilde{T}_i + k_{dP} \cdot |\widetilde{dP/dt}|_i$$

---

## 4. Quality Metrics

### 4.1 Coefficient of Determination ($R^2$)

$$R^2 = 1 - \frac{\displaystyle\sum_{i=1}^{N-1} \bigl[\Delta M_{\text{DCS}}(t_i) - \Delta M_{\text{model}}(t_i)\bigr]^2}{\displaystyle\sum_{i=1}^{N-1} \bigl[\Delta M_{\text{DCS}}(t_i) - \overline{\Delta M_{\text{DCS}}}\bigr]^2}$$

where $\overline{\Delta M_{\text{DCS}}}$ is the mean of the DCS cumulative mass.

- $R^2 = 1$: Perfect fit
- $R^2 = 0$: Model predicts no better than the mean
- $R^2 < 0$: Model is worse than the mean

### 4.2 Root Mean Squared Error (RMSE)

$$\text{RMSE} = \sqrt{\frac{1}{N-1}\sum_{i=1}^{N-1}\bigl[\Delta M_{\text{DCS}}(t_i) - \Delta M_{\text{model}}(t_i)\bigr]^2}$$

The RMSE has units of kg and represents the typical instantaneous mass prediction error.

### 4.3 Information-Theoretic Considerations

Adding parameters always improves in-sample $R^2$. To verify that Model 3's improvement over Model 2 is not merely overfitting, we note:

- Model 2 → Model 3 adds 3 parameters (from 2 to 5) against $N-1 = 370$ data points
- The ratio of parameters to observations is $5/370 = 1.4\%$, far below typical overfitting thresholds
- The $R^2$ improvement ($0.986 \to 0.996$) is accompanied by a 48% reduction in RMSE (187 t → 97 t)

---

## 5. Application: KBA-HRM Pipeline

### 5.1 System Parameters

| Parameter | Value | Unit |
|-----------|-------|------|
| Pipeline length $L$ | 450,000 | m |
| Internal diameter $D$ | 1.2192 (48 in) | m |
| Cross-sectional area $A$ | 1.1675 | m² |
| Nominal volume $V_{\text{pipe}}$ | 525,354 | m³ |
| Gas composition | CH₄ 96.4%, N₂ 2.2%, C₂H₆ 1.2% | mol% |
| PVT model | CoolProp multi-component EOS | — |
| PVT grid resolution | 50 × 30 (P × T) | — |
| Pressure range | 1.0 – 100.0 | bar |
| Temperature range | 260 – 350 | K |

### 5.2 Dataset

| Property | Value |
|----------|-------|
| Source | DCS/SCADA historian |
| File | `TRANSIENT.csv` |
| Duration | 2026-02-06 00:00 → 2026-02-21 10:00 (15.4 days) |
| Sample count | 371 hourly records |
| Inlet flow range | 41.99 – 150.72 kg/s |
| Outlet flow range | 109.82 – 118.00 kg/s |
| Inlet pressure range | 56.01 – 70.06 bar |
| Outlet pressure range | 50.69 – 64.78 bar |
| Mean pressure range | 54.15 – 67.42 bar |

The dataset contains multiple operational regimes: steady-state production, planned flow reductions, emergency shutdowns, and re-starts. This diversity is essential for a robust calibration because it exercises both transient and quasi-steady operating modes.

### 5.3 PVT Lookup Architecture

Gas density $\rho(P, T)$ is evaluated using a pre-computed lookup table generated from the CoolProp thermodynamic library. The table stores density values on a regular $(P, T)$ grid and provides bilinear interpolation for arbitrary query points.

The density evaluation chain:

$$P_{\text{bar}} \xrightarrow{\times 10^5} P_{\text{Pa}} \;\;,\;\; T_{°\text{C}} \xrightarrow{+273.15} T_{\text{K}} \;\;\longrightarrow\;\; \rho(P_{\text{Pa}}, T_{\text{K}}) \;\text{[kg/m³]}$$

This architecture is identical to the one used in the main pipeline simulator (`ISGpipelineModel.py`), ensuring physical consistency between the calibration tool and the digital twin.

---

## 6. Results

### 6.1 Model Comparison

| Model | Parameters | $k_c$ | $R^2$ | RMSE [t] | RMSE / max($\Delta M$) |
|-------|:----------:|:-----:|:-----:|:--------:|:---------------------:|
| M1: Constant $k_c$ | 1 | 0.7327 | 0.7671 | 771.5 | 16.3% |
| M2: $k_c$ + Drift | 2 | 1.0012 | 0.9864 | 186.6 | 3.9% |
| M3: Adaptive $k_c$ + Drift | 5 | 1.003 ± 0.050 | **0.9963** | **97.2** | **2.1%** |

### 6.2 Model 1 Results

$$k_c = 0.7327$$

The sub-unity value ($k_c < 1$) implies that the pipeline's effective storage volume is only 73% of the geometric volume. While conceivable for a pipeline with significant liquid holdup or internal obstructions, this contradicts engineering knowledge of the KBA-HRM system. The poor $R^2 = 0.767$ and the visible divergence during constant-rate periods (see Figure 1) indicate model misspecification rather than a physical phenomenon.

### 6.3 Model 2 Results

$$k_c = 1.0012 \quad , \quad b = +5{,}190 \;\text{kg/h} \;\;(\approx 125 \;\text{t/day})$$

**Key findings:**

1. **$k_c \approx 1.00$**: The capacitance multiplier converges to unity once the drift is accounted for. This validates both the pipeline geometry (diameter, length) and the PVT model (CoolProp multi-component EOS).

2. **Drift of 125 t/day**: The systematic net flow bias corresponds to approximately $\varepsilon = 5{,}190 / 3{,}600 = 1.44$ kg/s. With a mean throughput of approximately 115 kg/s, this represents a combined meter error of:

$$\varepsilon_\% = \frac{1.44}{115} \times 100\% = 1.25\%$$

This is within the typical ±1–2% accuracy specification for turbine or ultrasonic flow meters in gas service.

3. **$R^2 = 0.986$**: The single drift parameter explains 92% of the variance that Model 1 could not capture ($(0.986 - 0.767)/(1 - 0.767) = 0.94$).

### 6.4 Model 3 Results

| Parameter | Symbol | Value | Physical Interpretation |
|-----------|--------|-------|------------------------|
| Base capacitance | $k_0$ | +1.0034 | Pipeline geometry & PVT are accurate |
| Pressure sensitivity | $k_P$ | +0.0083 | Weak positive: higher P → slightly higher effective $k_c$ |
| Temperature sensitivity | $k_T$ | −0.0514 | Moderate negative: higher T → lower effective $k_c$ |
| Rate-of-change sensitivity | $k_{dP}$ | +0.0009 | Negligible: transient regime does not affect $k_c$ |
| Drift rate | $b$ | +5,248 kg/h | Consistent with M2, confirming meter bias |

**Time-varying $k_c(t)$ statistics:**

| Statistic | Value |
|-----------|-------|
| Mean | 1.003 |
| Standard deviation | 0.050 |
| Minimum | 0.877 |
| Maximum | 1.106 |
| Range | 0.229 |

**Interpretation of regression coefficients:**

Since the operational parameters are standardized, the coefficients represent the $k_c$ change per standard deviation:

- A one-standard-deviation increase in pressure raises $k_c$ by 0.008 (0.8%)
- A one-standard-deviation increase in temperature lowers $k_c$ by 0.051 (5.1%)
- Pressure rate-of-change has no statistically meaningful effect

The **temperature sensitivity** is the dominant operational factor. Physically, this can be attributed to the lumped-parameter temperature model: using $\bar{T} = (T_{\text{in}} + T_{\text{out}})/2$ underestimates the true spatial average when the temperature profile is nonlinear. At higher temperatures, the density is lower and more sensitive to temperature errors, amplifying this effect.

### 6.5 Drift Consistency Across Models

The drift rate is remarkably stable across Models 2 and 3:

$$b_{\text{M2}} = 5{,}190 \;\text{kg/h} \quad , \quad b_{\text{M3}} = 5{,}248 \;\text{kg/h}$$

The difference is less than 1.1%, confirming that the drift is a robust structural feature of the data (flow meter bias) rather than an artifact of model specification.

---

## 7. Discussion

### 7.1 Why the Constant $k_c$ Fails

The failure mode of Model 1 is now clear. Consider two limiting cases:

**Case A — Strong transient** ($|\Delta M_{\text{th}}| \gg |b \cdot t|$):

The linepack change from PVT dominates, and the drift is a small perturbation. Model 1's $k_c$ provides a reasonable fit in these regions.

**Case B — Steady state** ($|\Delta M_{\text{th}}| \approx 0$):

The density barely changes, so $\Delta M_{\text{th}} \approx 0$. But the flow meters continue to measure a small net flow (due to bias), causing $\Delta M_{\text{DCS}}$ to grow linearly. No value of $k_c$ can make $k_c \cdot 0 \approx b \cdot t$. The optimizer compromises by choosing $k_c = 0.73$, which undershoots the transient peaks but reduces the total squared error.

This explains the user's observation that the model "fits well in regions of high variability but derails during constant draft or storage."

### 7.2 Physical Significance of $k_c \approx 1$

The convergence of $k_c$ to unity (once drift is corrected) has several implications:

1. **Geometry is accurate**: The assumed diameter of 1.2192 m and length of 450 km produce the correct storage volume.
2. **PVT model is reliable**: The CoolProp-based multi-component equation of state correctly predicts the relationship between $(P, T)$ and density.
3. **Lumped-parameter validity**: The spatial averaging of $P$ and $T$ introduces errors of only ±5% in the effective capacitance, as captured by Model 3's parameter variations.

### 7.3 Recommendations for Flow Meter Reconciliation

The identified drift of ~1.44 kg/s (1.25% of throughput) should be investigated through:

1. **Meter proving**: Calibrate inlet and outlet meters against a transfer standard
2. **Cross-check**: Compare cumulative metered volumes against custody transfer records
3. **Bias allocation**: Determine whether the bias resides primarily in the inlet meter, the outlet meter, or both

Until the meters are recalibrated, digital twin simulations should apply the drift correction identified here to avoid systematic linepack prediction errors.

### 7.4 Applicability to Other Systems

The GEO framework generalizes to any pipeline system with:

- Inlet/outlet flow measurements
- Inlet/outlet pressure and temperature measurements  
- A PVT model (EOS, lookup table, or correlation)

The method is particularly valuable for:

- **Long-distance pipelines**: Where linepack is a significant operational variable
- **Poorly instrumented systems**: Where intermediate pressure/temperature measurements are unavailable
- **Historical data analysis**: The method works with standard SCADA historian data at any reasonable sampling rate

---

## 8. Conclusion

We have developed a three-tier Global Event Optimization (GEO) framework for calibrating the transient storage capacity of gas pipeline digital twins. Applied to 371 hours of DCS data from the 450 km KBA-HRM pipeline, the key findings are:

1. **A single constant $k_c$ is insufficient** ($R^2 = 0.77$) because it cannot distinguish between physical storage dynamics and systematic flow meter bias.

2. **Adding a linear drift correction** raises $R^2$ to 0.986 and reveals that $k_c \approx 1.00$, i.e., the pipeline geometry and PVT model are accurate.

3. **An adaptive $k_c(P, T, |\mathrm{d}P/\mathrm{d}t|)$** further improves to $R^2 = 0.996$, with temperature being the dominant operational factor ($k_T = -0.051$) and pressure rate-of-change having negligible effect.

4. **The primary source of model-data mismatch is flow meter drift** of approximately 125 tonnes/day (1.25% of throughput), consistent with typical meter accuracy specifications.

The methodology provides a robust, physically interpretable, and computationally trivial (closed-form OLS) calibration procedure that requires no iterative optimization, no derivative computation, and no signal filtering.

---

## Appendix A: Notation Summary

| Symbol | Description | Unit |
|--------|-------------|------|
| $L$ | Pipeline length | m |
| $D$ | Internal diameter | m |
| $A$ | Cross-sectional area | m² |
| $V_{\text{pipe}}$ | Nominal pipeline volume | m³ |
| $\rho$ | Gas density | kg/m³ |
| $P$ | Pressure | bar (DCS) / Pa (PVT) |
| $T$ | Temperature | °C (DCS) / K (PVT) |
| $\dot{m}$ | Mass flow rate | kg/s |
| $\Delta t$ | Sampling interval | s |
| $\Delta M_{\text{DCS}}$ | Cumulative mass from flow integration | kg |
| $\Delta M_{\text{th}}$ | Cumulative mass from PVT model | kg |
| $k_c$ | Capacitance multiplier | — |
| $b$ | Drift rate (meter bias) | kg/h |
| $k_0$ | Baseline capacitance multiplier | — |
| $k_P$ | Pressure sensitivity coefficient | — |
| $k_T$ | Temperature sensitivity coefficient | — |
| $k_{dP}$ | Rate-of-change sensitivity coefficient | — |
| $R^2$ | Coefficient of determination | — |

## Appendix B: Computational Implementation

The implementation is contained in a single Python script (`geo_kc_calibration.py`) with the following dependencies:

- `numpy` — Array operations and linear algebra
- `pandas` — CSV parsing and datetime handling
- `scipy.interpolate.RegularGridInterpolator` — PVT lookup table interpolation
- `plotly` — Interactive visualization

All three models are solved using `numpy.linalg.lstsq`, which computes the minimum-norm least squares solution via singular value decomposition (SVD). This is numerically stable even for ill-conditioned design matrices.

**Execution:**

```bash
/home/zarita/anaconda3/bin/python geo_kc_calibration.py
```

**Output:**

- Console: Model comparison table with all parameters and quality metrics
- File: `geo_kc_calibration_result.html` — Interactive Plotly visualization (3-panel)

---

*End of Document*
