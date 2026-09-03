import pandas as pd
from pathlib import Path
import json
import hashlib
from typing import Dict, Any, List
from .scenario import Scenario
from .validation import ValidationResult
import os

class ManifestManager:
    """Manages the generation manifest (append-only ledger of cases)."""
    
    def __init__(self, output_dir: Path, generator_version: str = "1.0.0", simulator_version: str = "unknown", config_hash: str = ""):
        self.output_dir = output_dir
        self.manifest_path = output_dir / "manifest.parquet"
        self._cache = None
        self.generator_version = generator_version
        self.simulator_version = simulator_version
        self.config_hash = config_hash
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def _load(self) -> pd.DataFrame:
        if self._cache is not None:
            return self._cache
            
        if self.manifest_path.exists():
            self._cache = pd.read_parquet(self.manifest_path)
        else:
            self._cache = pd.DataFrame(columns=[
                'scenario_id', 'seed', 'scenario_family', 'history_pattern',
                'generator_version', 'simulator_version', 'config_hash',
                'event_time', 'simulation_end', 'history_duration', 'forecast_horizon',
                'status', 'validation_status', 
                'reason', 'output_path', 'split'
            ])
            
        return self._cache
        
    def append(self, scenario: Scenario, val_result: ValidationResult, output_file: str, labels: Dict[str, Any] = None):
        """Append a new record to the manifest."""
        
        record = {
            'scenario_id': scenario.scenario_id,
            'seed': scenario.seed,
            'scenario_family': scenario.scenario_family,
            'history_pattern': scenario.history_pattern,
            'generator_version': self.generator_version,
            'simulator_version': self.simulator_version,
            'config_hash': self.config_hash,
            'event_time': scenario.event_time,
            'simulation_end': scenario.simulation_end,
            'history_duration': scenario.event_time, # By definition in this spec
            'forecast_horizon': scenario.simulation_end - scenario.event_time,
            'status': val_result.status,
            'validation_status': "PASS" if val_result.status == "ACCEPTED" else "FAIL",
            'reason': val_result.reason,
            'output_path': str(output_file),
            'split': scenario.split
        }
        if labels:
            record.update(labels)
        
        df = self._load()
        # Create a new DataFrame for the single record
        new_row = pd.DataFrame([record])
        # Concatenate and handle empty/all-NA cases gracefully
        if df.empty or df.isna().all().all():
            self._cache = new_row
        else:
            self._cache = pd.concat([df, new_row], ignore_index=True)
            
        # For a production system with many workers, this would need a lock or database.
        # Since we're writing from the main orchestrator process after workers return,
        # simple pandas write is fine.
        self._cache.to_parquet(self.manifest_path)
        
    def is_completed(self, scenario_id: str) -> bool:
        """Check if a scenario was already generated and accepted."""
        df = self._load()
        if df.empty:
            return False
        
        mask = (df['scenario_id'] == scenario_id) & (df['status'] == 'ACCEPTED')
        return mask.any()
        
    def get_statistics(self) -> Dict[str, Any]:
        df = self._load()
        if df.empty:
            return {"total": 0}
            
        stats = {
            "total": len(df),
            "accepted": len(df[df['status'] == 'ACCEPTED']),
            "rejected": len(df[df['status'] == 'REJECTED']),
        }
        
        if stats["total"] > 0:
            stats["acceptance_rate"] = stats["accepted"] / stats["total"]
            stats["by_family"] = df[df['status'] == 'ACCEPTED']['scenario_family'].value_counts().to_dict()
            
        return stats

def compute_config_hash(config_dict: Dict[str, Any]) -> str:
    """Compute a deterministic hash of the generation configuration."""
    config_str = json.dumps(config_dict, sort_keys=True)
    return hashlib.md5(config_str.encode()).hexdigest()
