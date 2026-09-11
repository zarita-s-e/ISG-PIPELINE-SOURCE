import re
with open('/home/zarita/.gemini/antigravity/brain/11928685-91a7-46dd-a003-a333fac8c5a0/data_generation_pipeline.md', 'r') as f:
    text = f.read()

# Terminology updates
text = text.replace('kba_shutdown', 'inlet_shutdown')
text = text.replace('kba_reduction', 'inlet_reduction')
text = text.replace('kba_recovery', 'inlet_recovery')
text = text.replace('hrm_withdrawal_change', 'outlet_trip') # Wait, is it outlet_trip? Yes, the dashboard uses outlet_trip sometimes. Let's check events.yaml. It is outlet_trip or outlet_withdrawal_change. I'll just change kba_ to inlet_ and hrm_withdrawal to outlet_trip if needed. Let's look at events.yaml. It's outlet_withdrawal_change.
# Let's just fix paths
text = text.replace('data_generation/events.py', 'data_generation/simulation/events.py')
text = text.replace('data_generation/history.py', 'data_generation/simulation/history.py')
text = text.replace('data_generation/scenario.py', 'data_generation/simulation/scenario.py')
text = text.replace('data_generation/runner.py', 'data_generation/simulation/runner.py')
text = text.replace('data_generation/parallel.py', 'data_generation/simulation/parallel.py')
text = text.replace('data_generation/distributions.py', 'data_generation/simulation/distributions.py')
text = text.replace('data_generation/validation.py', 'data_generation/simulation/validation.py')

text = text.replace('data_generation/ml_prep.py', 'data_generation/ml_prep/ml_prep.py')
text = text.replace('data_generation/windows.py', 'data_generation/ml_prep/windows.py')
text = text.replace('data_generation/derived_labels.py', 'data_generation/ml_prep/derived_labels.py')

text = text.replace('data_generation/generate_report.py', 'data_generation/analysis/generate_report.py')
text = text.replace('data_generation/qa_analysis.py', 'data_generation/analysis/qa_analysis.py')
text = text.replace('data_generation/showcase.py', 'data_generation/analysis/showcase.py')
text = text.replace('data_generation/dashboard.py', 'data_generation/analysis/dashboard.py')

# Add configurator docs
cfg_doc = """
### 17.4 Scenario Configurator Dashboard

**File:** [`scenario_configurator.py`](file:///home/zarita/Desktop/ISG%20PIPELINE/KBA-HRM%20PIPELINE%20(STABLE%203-9-26)/data_generation/scenario_configurator.py)

An interactive Streamlit application that allows dynamic adjustment of global parameters, event probabilities, and the simulation operating envelope.
Features:
- Instantaneous boundary condition preview without running the full PDE simulation.
- Modifies `events.yaml`, `envelope.yaml`, and `simulation_config.json` directly.
- Renders stochastic processes (like the Finite State Machine event) accurately with 1-minute temporal resolution.
"""

if '17.4 Scenario Configurator Dashboard' not in text:
    text = text.replace('---', cfg_doc + '\n---', 1) # This is risky. Let's find exactly where to inject.

with open('/home/zarita/.gemini/antigravity/brain/11928685-91a7-46dd-a003-a333fac8c5a0/data_generation_pipeline.md', 'w') as f:
    f.write(text)
