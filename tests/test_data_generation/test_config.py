import pytest
from data_generation.config import load_generation_config, validate_config
from pathlib import Path
import os

def test_config_loading_and_validation():
    # Make sure we're running from the root of the repo, or provide an absolute path to the config
    config_path = Path(__file__).parent.parent.parent / "configs" / "training_data.yaml"
    
    if not config_path.exists():
        pytest.skip(f"Config file not found at {config_path}")
        
    config = load_generation_config(config_path)
    
    assert config.simulator.n_nodes == 80
    assert config.splitting.train == 0.70
    
    # Validation should pass
    validate_config(config)
    
    # Test invalid config
    config.splitting.train = 0.5
    with pytest.raises(ValueError, match="sum to 1.0"):
        validate_config(config)
