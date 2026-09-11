# ISG Scenario Configurator Reference Guide

This document serves as a comprehensive reference for every adjustable parameter available in the Scenario Configurator Dashboard.

---

## 1. Global Parameters

### Simulation Settings
* **Scenario Length (hours):** The total physical duration of the generated pipeline simulation (translates to `t_end` in the simulation solver). This defines the length of the time-series boundary schedules.

### History Patterns
These are **auto-normalizing probabilities** determining the shape of the pipeline's operational history prior to the main event.
* **stable:** The pipeline operates at a steady, unchanging baseline flow.
* **slow_drift:** The flow slowly and constantly drifts away from the baseline.
* **ramp:** A steady, linear ramp up or down leading up to the main event.
* **oscillation:** Periodic cyclic behavior (e.g., repeating peaks and troughs).
* **multiple_disturbances:** A noisy sequence of previous small events that occurred before the main tracked event.
* **recovery_before_event:** The pipeline starts out recovering from an older, unrecorded disturbance.
* **near_boundary:** The pipeline is operating very close to its upper or lower safety/physical limits before the event starts.

* **History duration possibilities (minutes):** A comma-separated list of valid durations for the pre-event historical warmup period.

---

## 2. Event Probabilities

### Event Family Weights
These **auto-normalizing probabilities** dictate the likelihood of each specific type of transient event occurring when a random scenario is generated.
* **inlet_shutdown:** Complete, sudden stoppage of gas injection at the inlet.
* **inlet_reduction:** A partial, non-critical drop in inlet injection.
* **inlet_recovery:** A sudden increase in inlet flow, usually representing a compressor coming back online.
* **outlet_withdrawal_change:** A significant shift in consumer demand at the delivery node.
* **combined_disturbance:** Simultaneous disturbances occurring at both the inlet and the outlet.
* **maintenance_intervention:** A planned event involving a controlled ramp down, a hold period (maintenance), and a controlled ramp up.
* **no_event_control:** A baseline control scenario where no transient events occur.
* **fsm_continuous:** A highly volatile, continuous stochastic sequence modeled via a Finite State Machine (FSM) over the entire scenario duration.

* **Ramp Durations (minutes):** A comma-separated list of valid choices for how long the primary transition (ramp) of an event will take.

---

## 3. Operating Envelope
These parameters define the strict physical bounds and nominal steady-state targets for the PDE solver. 
* **inlet / outlet_flow_kg_s (Min, Nominal, Max):** Limits for the mass flow rate at the respective boundaries.
* **inlet / outlet_pressure_Pa (Min, Nominal, Max):** Limits for the fluid pressure at the respective boundaries.
* **inlet / outlet_temperature_K (Min, Nominal, Max):** Limits for the gas temperature at the respective boundaries.
* **outlet_trip_pressure_barg:** The critical low-pressure threshold at the delivery node. If pressure drops below this limit, a safety "trip" is recorded.

---

## 4. Specific Event Parameters
Each event type has its own physical bounds. When the generator constructs a scenario, it randomly draws physical characteristics from within these bounds.

### `inlet_shutdown`
* **target_value:** The absolute mass flow rate to shut down to (typically `0.0` kg/s).
* **min / max_ramp_hr:** The time window in hours within which the shutdown ramp must complete.

### `inlet_reduction`
* **max_target_fraction:** The maximum allowable reduction (e.g., `0.8` means the flow will not drop below 80% of nominal).
* **min / max_ramp_hr:** The bounds for how fast the reduction occurs.

### `inlet_recovery`
* **min / max_target_fraction:** The fractional bounds relative to nominal (e.g., `1.05` to `1.20` means flow surges to 105%-120% of normal).
* **min / max_ramp_hr:** The bounds for how fast the surge occurs.

### `outlet_withdrawal_change`
* **high_baseline_target_fraction:** Determines the target reduction if the baseline demand was already high.
* **low_baseline_target_fraction:** Determines the target surge if the baseline demand was already low.
* **min / max_ramp_hr:** Bounds for the consumer demand transition time.

### `combined_disturbance`
* **max_target_fraction:** The maximum deviation allowed for both boundaries simultaneously.
* **min / max_ramp_hr:** Transition bounds for the disturbance.

### `maintenance_intervention`
* **min / max_ramp_hr:** How quickly the system ramps down for maintenance, and ramps back up afterwards.
* **min / max_hold_hr:** The duration the system is kept at the maintenance flow rate before recovery begins.

### `fsm_continuous`
The Finite State Machine (FSM) is a continuous stochastic generator that randomly bounces between different operational states over the entire scenario length.
* **dt_minutes:** The temporal resolution of the FSM evaluation.
* **state_probs:** Auto-normalizing probabilities determining which state the FSM jumps to next (State 0: Nominal, State 1: Draft, State 2: Cycle, State 3: Trip).
* **flow_severe_low (range):** The absolute flow limits for drafting/low states.
* **flow_severe_high (range):** The absolute flow limits for peaking/repacking states.
* **flow_trip_low (range):** The extreme low flow limits triggered during a simulated compressor trip.
* **flow_nominal_var (range):** The minor stochastic noise/variance allowed during "stable" nominal operation.
* **dur_nominal (range):** How long (in minutes) the FSM stays in the Nominal state before rolling the dice again.
* **dur_draft (range):** How long the FSM stays in a Draft state.
* **dur_cycle_hold (range):** How long the FSM holds a peak/trough during a Cycle state.
* **dur_trip_down (range):** How long a simulated Trip lasts before recovery begins.
* **ramp_nominal:** The transition time (minutes) back to nominal conditions.
* **ramp_draft_down:** Transition time (minutes) into a draft state.
* **ramp_cycle_down / up:** Transition times (minutes) for cyclic oscillations.
* **ramp_trip_crash:** Transition time (minutes) for a sudden shutdown trip.
* **ramp_trip_recover:** Transition time (minutes) recovering from a trip.
* **cycle_count (range):** The number of times the system will oscillate when the Cycle state is drawn.
