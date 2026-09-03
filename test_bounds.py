import numpy as np
from data_generation.config import load_generation_config
from data_generation.events import generate_event
from data_generation.history import generate_history
from data_generation.distributions import _get_steady_state_flow_bounds

config = load_generation_config('data_generation/configs/main.yaml')
rng = np.random.default_rng(42)
max_hrm = 0
min_hrm = 1000
for _ in range(10000):
    baseline = float(rng.uniform(110, 120))
    family = "hrm_withdrawal_change"
    event = generate_event(rng, family, baseline, config.envelope, 1.0, 5.0, parameters=config.events.parameters)
    max_hrm = max(max_hrm, event.target_value)
    if event.recovery_target is not None:
        max_hrm = max(max_hrm, event.recovery_target)
    min_hrm = min(min_hrm, event.target_value)
    
    pattern = rng.choice(list(config.history.patterns.keys()))
    t, v, tr = generate_history(rng, pattern, 2.0, 0.5, baseline, _get_steady_state_flow_bounds(config.envelope))
    max_hrm = max(max_hrm, max(v))
    min_hrm = min(min_hrm, min(v))
    
print(f"HRM Min: {min_hrm}, HRM Max: {max_hrm}")
