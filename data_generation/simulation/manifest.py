# ==============================================================================
# MANIFEST LEDGER MANAGER
# ------------------------------------------------------------------------------
# The Manifest serves as an append-only database (ledger) tracking the outcome
# of every single scenario simulation attempt. It provides crucial capabilities:
# 1. Resume capability: Prevents re-running simulations if a job crashes.
# 2. Metadata storage: Stores seeds, versions, config hashes for 100% reproducibility.
# 3. Analytics: Tracks dataset acceptance/rejection rates.
# ==============================================================================

import pandas as pd
from pathlib import Path
import json
import hashlib
from typing import Dict, Any, List
from .scenario import Scenario
from .validation import ValidationResult
import os


class ManifestManager:
    """
    Manages reading and writing to the `manifest.parquet` file.
    """

    def __init__(
        self,
        output_dir: Path,
        generator_version: str = "1.0.0",
        simulator_version: str = "unknown",
        config_hash: str = "",
    ):
        self.output_dir = output_dir
        self.manifest_path = output_dir / "manifest.parquet"
        self._cache = None
        self._pending_records = []
        self._completed_ids = None
        self.generator_version = generator_version
        self.simulator_version = simulator_version
        self.config_hash = config_hash

        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _load(self) -> pd.DataFrame:
        """Load the manifest from disk into memory, creating it if it doesn't exist."""
        if self._cache is None:
            if self.manifest_path.exists():
                self._cache = pd.read_parquet(self.manifest_path, engine="fastparquet")
            else:
                self._cache = pd.DataFrame(
                    columns=[
                        "scenario_id",
                        "seed",
                        "scenario_family",
                        "history_pattern",
                        "generator_version",
                        "simulator_version",
                        "config_hash",
                        "event_time",
                        "simulation_end",
                        "history_duration",
                        "forecast_horizon",
                        "status",
                        "validation_status",
                        "reason",
                        "output_path",
                        "generation_time_s",
                        "timestamp",
                        "hostname",
                        "worker_pid",
                        "initial_conditions_json",
                        "pre_event_schedule_json",
                        "event_schedule_json",
                        "post_event_schedule_json",
                        "scenario_metadata_json",
                    ]
                )
            if self._completed_ids is None:
                if not self._cache.empty and "status" in self._cache.columns:
                    accepted_df = self._cache[self._cache["status"] == "ACCEPTED"]
                    self._completed_ids = set(accepted_df["scenario_id"].values)
                else:
                    self._completed_ids = set()

        return self._cache

    def flush(self):
        """Commit pending records to the Parquet manifest on disk."""
        if not self._pending_records:
            return

        df = self._load()
        new_df = pd.DataFrame(self._pending_records)
        self._pending_records.clear()

        if df.empty or df.isna().all().all():
            self._cache = new_df
        else:
            self._cache = pd.concat([df, new_df], ignore_index=True)

        self._cache.to_parquet(self.manifest_path)

    def append(
        self,
        scenario: Scenario,
        val_result: ValidationResult,
        output_file: str,
        metadata: Dict[str, Any] = None,
    ):
        """
        Append a new simulation outcome record to the manifest.

        Context:
        Because we run in parallel, this function is called from the main orchestrator
        thread sequentially as workers yield results, preventing concurrent write corruption.
        """
        record = {
            "scenario_id": scenario.scenario_id,
            "seed": scenario.seed,
            "scenario_family": scenario.scenario_family,
            "history_pattern": scenario.history_pattern,
            "generator_version": self.generator_version,
            "simulator_version": self.simulator_version,
            "config_hash": self.config_hash,
            "event_time": scenario.event_time,
            "simulation_end": scenario.simulation_end,
            "history_duration": scenario.event_time,
            "forecast_horizon": scenario.simulation_end - scenario.event_time,
            "status": val_result.status,
            "validation_status": "PASS" if val_result.status == "ACCEPTED" else "FAIL",
            "reason": val_result.reason,
            "output_path": str(output_file),
            "initial_conditions_json": json.dumps(scenario.initial_conditions),
            "pre_event_schedule_json": json.dumps(scenario.pre_event_schedule),
            "event_schedule_json": json.dumps(scenario.event_schedule),
            "post_event_schedule_json": json.dumps(scenario.post_event_schedule),
            "scenario_metadata_json": json.dumps(scenario.metadata),
        }

        if metadata:
            record.update(metadata)

        if self._completed_ids is None:
            self._load()

        if val_result.status == "ACCEPTED":
            self._completed_ids.add(scenario.scenario_id)

        self._pending_records.append(record)

        # Commit back to disk as highly compressed Parquet every 50 records
        if len(self._pending_records) >= 50:
            self.flush()

    def is_completed(self, scenario_id: str) -> bool:
        """Check if a scenario was already generated AND successfully validated."""
        if self._completed_ids is None:
            self._load()
        return scenario_id in self._completed_ids

    def get_statistics(self) -> Dict[str, Any]:
        """Returns analytical stats regarding generation success rates."""
        df = self._load()
        if df.empty:
            return {"total": 0}

        stats = {
            "total": len(df),
            "accepted": len(df[df["status"] == "ACCEPTED"]),
            "rejected": len(df[df["status"] == "REJECTED"]),
        }

        if stats["total"] > 0:
            stats["acceptance_rate"] = stats["accepted"] / stats["total"]
            stats["by_family"] = (
                df[df["status"] == "ACCEPTED"]["scenario_family"]
                .value_counts()
                .to_dict()
            )

        return stats


def compute_config_hash(config_dict: Dict[str, Any]) -> str:
    """
    Compute a deterministic MD5 hash of the entire generation configuration.
    This guarantees that we know exactly which config generated which datasets.
    """
    config_str = json.dumps(config_dict, sort_keys=True)
    return hashlib.md5(config_str.encode()).hexdigest()
