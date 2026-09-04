# Pipeline Transit Time & Momentum Analysis
*Implications for ML Surrogate History Length*

To accurately determine the necessary "History Window" for the ML surrogate, we must understand the physical memory of the KBA-HRM pipeline. There are two fundamental speeds at which information and mass travel through the 450 km pipeline:
1. **Pressure Wave Speed (The Speed of Sound)**
2. **Bulk Velocity (The Speed of the Gas Molecules)**

Below are the exact calculations derived from a steady-state run of the high-fidelity mechanistic simulator at nominal conditions.

---

## 1. Operating Envelope States
Using the native Python steady-state physics solver, we can mathematically define the physical boundaries of the KBA-HRM pipeline.

### Nominal Steady State
- **Inlet (KBA) Pressure**: 70.0 barg (71.01 bar absolute)
- **Outlet (HRM) Pressure**: 64.7 barg (65.71 bar absolute)
- **Required Mass Flow**: **115.95 kg/s**
- **Nominal Linepack**: **28,271,052 kg** (~28.27 ktonnes)

### Maximum Pipeline State (Transient Packed)
By injecting gas at KBA faster than delivery at HRM until the inlet reaches the maximum allowable operating pressure (MAOP) of 71.5 barg:
- **Maximum Inlet Pressure**: 71.5 barg (72.51 bar absolute)
- **Corresponding Outlet Pressure**: 64.94 barg (65.95 bar absolute)
- **Resulting Base Mass Flow**: **115.95 kg/s**
- **Maximum Linepack**: **28,566,791 kg** (~28.57 ktonnes)

---

## 2. Simulation Parameters (Using Nominal Conditions)
- **Pipeline Length ($L$)**: 450,085 m (450 km)
- **Internal Diameter ($D$)**: 1.219 m
- **Roughness ($\epsilon$)**: 0.0747 mm (7.47e-5 m)
- **Cross-Sectional Area ($A$)**: 1.1671 m²
- **Nominal Mass Flow ($\dot{m}$)**: 115.95 kg/s

**State outputs from the PVT solver (Nominal):**
- **Inlet (KBA) Pressure ($P_{in}$)**: 71.01 bar
- **Outlet (HRM) Pressure ($P_{out}$)**: 65.71 bar
- **Inlet Density ($\rho_{in}$)**: 54.94 kg/m³
- **Outlet Density ($\rho_{out}$)**: 50.37 kg/m³

---

## 2. Bulk Gas Velocity (Mass Transfer)
The bulk velocity ($v$) represents how fast the actual gas molecules are traveling down the pipe. It is calculated via the continuity equation: $v = \frac{\dot{m}}{\rho \times A}$

- **Velocity at KBA**: $v_{in} = \frac{115.95}{54.94 \times 1.1671} \approx 1.81$ m/s
- **Velocity at HRM**: $v_{out} = \frac{115.95}{50.37 \times 1.1671} \approx 1.97$ m/s
- **Average Bulk Velocity**: $\approx 1.89$ m/s

**Bulk Transit Time**: 
$t_{bulk} = \frac{L}{v_{avg}} = \frac{450085}{1.89} \approx 238,140 \text{ seconds} \approx \textbf{66.1 hours}$

---

## 3. Pressure Wave Speed (Information Transfer)
When a valve is closed or a compressor trips at KBA, the resulting disturbance travels through the gas as a pressure wave (the speed of sound, $c$). It can be approximated across the pipeline using $c \approx \sqrt{\frac{\Delta P}{\Delta \rho}}$.

- $\Delta P = 7,101,325 - 6,571,325 = 530,000$ Pa
- $\Delta \rho = 54.94 - 50.48 = 4.46$ kg/m³
- **Speed of Sound ($c$)**: $\sqrt{\frac{530000}{4.46}} \approx \textbf{344.7 m/s}$

**Wave Transit Time**: 
$t_{wave} = \frac{L}{c} = \frac{450085}{344.7} \approx 1,305 \text{ seconds} \approx \textbf{21.8 minutes}$

---

## 4. Reasoning for ML Surrogate Design

These two calculations perfectly frame the "Hidden State" problem for the ML model:
1. **The Fast Response (22 Minutes)**: If a trip occurs at KBA, the pressure sensors at HRM will not register any physical change whatsoever for almost 22 minutes. The disturbance is completely "hidden" in the middle of the pipe during this time.
2. **The Slow Recovery (67.3 Hours)**: If the pipeline suffers a massive linepack depletion, it will take days (~67 hours) of continuous injection for that newly injected mass to physically travel the full length of the pipeline and reach a perfectly equalized stable state.

### Conclusion for `history_length_minutes`
You might assume that because the bulk gas takes 67 hours to travel the pipe, the ML model needs a 67-hour history window. However, the model does **not** need to track individual gas molecules. 

Instead, the model is tracking the **total mass inventory (linepack)** and **hydraulic pressure**. 
Because pressure waves propagate in 22 minutes, the boundary sensors at KBA and HRM will "feel" the effect of any mass imbalance (e.g. packing or drafting) very quickly. 

If the ML model's history window is shorter than **22 minutes**, it is physically impossible for the model to predict short-term transients because the pressure wave from a boundary action hasn't mathematically reached the opposite boundary yet. The model is blind to the wave traveling down the pipe.

However, a history length of **2 to 4 hours** provides the model with sufficient temporal context to observe multiple "bounces" of this 22-minute pressure wave. By observing how the KBA and HRM pressures rise or decay in response to the boundary flows over a few hours, the neural network can mathematically reconstruct the "hidden" linepack state without needing to look back 67 hours. 

*(Note: If the project goal was to track a gas composition change—like blending hydrogen at KBA and predicting when it arrives at HRM—you **would** need a 67-hour history window. But for hydraulic surrogate models, wave speed dictates the memory requirements).*
