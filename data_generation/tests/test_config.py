import pytest
from pathlib import Path
from data_generation.config import load_generation_config, validate_config, GenerationConfig

def test_config_load_and_validate():
    config_path = Path(__file__).parent.parent / "configs" / "main.yaml"
    config = load_generation_config(config_path)
    assert isinstance(config, GenerationConfig)
    validate_config(config)
