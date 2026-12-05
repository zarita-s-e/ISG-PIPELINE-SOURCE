# ==============================================================================
# EVENT FAMILY SHOWCASE GENERATOR
# ------------------------------------------------------------------------------
# A utility script that bypasses the bulk generation parameters to forcefully
# synthesize exactly one scenario for every single defined event family.
# Automatically plots and saves the reports into an isolated `event_showcase/`
# directory for rapid visual inspection by subject matter experts.
# ==============================================================================

import subprocess
import shutil
from pathlib import Path

# The definitive list of all supported transient anomalies
FAMILIES = [
    "inlet_shutdown",
    "inlet_reduction",
    "inlet_recovery",
    "outlet_withdrawal_change",
    "combined_disturbance",
    "maintenance_intervention",
    "no_event_control",
    "fsm_continuous",
]


def main():
    """
    Iterate over the families, invoke the CLI to generate 1 scenario,
    and invoke the reporting engine to plot it.
    """
    base_out = Path("data_generation/event_showcase")

    # Purge old showcase to ensure freshness
    if base_out.exists():
        shutil.rmtree(base_out)

    for family in FAMILIES:
        print(f"==================================================")
        print(f"Generating showcase for {family}...")
        print(f"==================================================")

        out_dir = base_out / family
        out_dir.mkdir(parents=True, exist_ok=True)

        # 1. Execute the main data generation pipeline natively via Python
        cmd_gen = [
            "python",
            "-m",
            "data_generation",
            "generate",
            "--config",
            "data_generation/configs/simulation.yaml",
            "--output",
            str(out_dir),
            "--n-scenarios",
            "1",
            "--scenario-family",
            family,
        ]

        try:
            subprocess.run(cmd_gen, check=True)
        except subprocess.CalledProcessError as e:
            print(f"Failed to generate for {family}: {e}")
            continue

        # 2. Automatically generate the plots and summary text
        cmd_rep = [
            "python",
            "-m",
            "data_generation.analysis.generate_report",
            "--dir",
            str(out_dir),
        ]

        try:
            subprocess.run(cmd_rep, check=True)
        except subprocess.CalledProcessError as e:
            print(f"Failed to plot for {family}: {e}")
            continue

        print(f"Completed showcase for {family} -> {out_dir}\n")


if __name__ == "__main__":
    main()
