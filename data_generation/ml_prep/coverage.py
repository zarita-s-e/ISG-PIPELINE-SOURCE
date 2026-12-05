# ==============================================================================
# DATASET COVERAGE ANALYTICS
# ------------------------------------------------------------------------------
# Analyzes the final generated dataset (via the manifest) to compute summary
# statistics regarding class imbalances, generation success rates, and
# scenario diversity distributions.
# ==============================================================================

import pandas as pd
from pathlib import Path
from typing import Dict, Any
import json
from ..simulation.manifest import ManifestManager


def compute_coverage_report(manifest: ManifestManager) -> Dict[str, Any]:
    """
    Compute deep statistics on the generated dataset based on the ledger records.
    """
    df = manifest._load()
    if df.empty:
        return {"error": "No data"}

    stats = {
        "total_cases": len(df),
        "status_counts": df["status"].value_counts().to_dict(),
    }

    accepted = df[df["status"] == "ACCEPTED"]
    if len(accepted) > 0:
        stats["accepted_cases"] = len(accepted)
        # Calculate percentage distributions of the events and patterns
        stats["family_distribution"] = (
            accepted["scenario_family"].value_counts(normalize=True).to_dict()
        )
        stats["history_distribution"] = (
            accepted["history_pattern"].value_counts(normalize=True).to_dict()
        )
        stats["split_distribution"] = accepted["split"].value_counts().to_dict()

        # Load normalization.json to embed runtime/distribution metrics if it exists
        norm_file = manifest.output_dir / "metadata" / "normalization.json"
        if norm_file.exists():
            try:
                with open(norm_file, "r") as f:
                    stats["distributions"] = json.load(f)
            except Exception:
                pass

    return stats


def save_coverage_report(report: Dict[str, Any], output_path: Path) -> None:
    """Save the generated coverage report dictionary to disk as a JSON file."""
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2)
