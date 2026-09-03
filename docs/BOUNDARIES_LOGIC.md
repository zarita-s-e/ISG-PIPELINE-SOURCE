# Boundaries Logic: KBA-HRM Pipeline Simulator

The "Boundaries" tab is the core engine for defining transient scenarios, such as block valve closures, supply trips, or demand fluctuations.

## 1. Interaction & Data Entry
The interface uses two primary `QTableWidget` components for **Inlet** and **Outlet** conditions.

### Table Features
- **Datetime Pickers**: Each row uses a `QDateTimeEdit` widget for precise event timing.
- **Dynamic Rows**: Users can add or remove time points to build complex schedules.
- **Individual Transitions (New)**: A checkbox allows defining a specific transition time (ramping) for *each* event directly in the table, bypassing the global setting.
- **CSV Import**: Use the "Import CSV" button to bulk load boundary data. The system supports 2-column (Time, Value) or 3-column (Time, Value, Transition) formats.
- **Validation**: The system ensures times are sequential and stay within the global simulation start/end range defined in the "Simulation" tab.

## 2. Operation Modes
Users can choose between three modes via the `bc_mode_combo` selection:

| Mode | Input Type | Description |
| :--- | :--- | :--- |
| **Auto** | N/A | Uses constant values from the "Operating" tab for the entire simulation. |
| **Multiplier** | Factor (e.g., 0.7) | Scales the base flow/pressure from the "Operating" tab by the given factor. |
| **Absolute** | Physical (e.g., kg/h, barg) | Sets the boundary condition directly to the specified value. |

## 3. Data Transformation Flow
The transformation from UI table to simulation physics follows a multi-step process:

1. **Extraction**: `get_config_dict()` reads values from the table.
2. **Relative Conversion**: `validate_boundary_table()` calculates the number of seconds from the simulation start for each event.
3. **Ramping (Linear Interpolation)**: To prevent numerical shocks to the solver (which can cause divergence), the GUI implements a `transition_time` (ramping).
4. **Function Mapping**: In `SimulationThread.run()`, the `make_absolute_bc` helper creates a continuous piece-wise linear function that the ODE solver can sample at any time $t$.

### The Ramping Mechanism
Instead of instantaneous steps (which are physically impossible and mathematically difficult), the system linearizes the transition over a user-defined duration:
- **Event A**: $t = 0$ hr, Value = 1.0
- **Event B**: $t = 4$ hr, Value = 0.5, Transition = 0.167 hr (10 mins)
- **Result**: The value stays at 1.0 until $t = 4$, then ramps down to 0.5 between $t = 4.0$ and $t = 4.167$.

When "Individual Transitions" are enabled, each row's transition time is used independently. If disabled, the global "Transition Time" input at the bottom of each group is used for all steps.

## 4. Repository Integration
- **`GUI.py`**: Manages the tables, validates chronological order, parses CSVs, and generates the interpolation functions.
- **`ISGpipelineModel.py`**: Receives these functions or arrays as `BoundaryConditions` objects and calls them during each iteration of the ODE solver.

---
*Note: Ensure `transition_time` is sufficiently large (e.g., > 1 minute) for steep changes to maintain solver stability.*
