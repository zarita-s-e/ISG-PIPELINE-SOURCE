import subprocess
import shutil
from pathlib import Path

FAMILIES = [
    "kba_shutdown",
    "kba_reduction",
    "kba_recovery",
    "hrm_withdrawal_change",
    "combined_disturbance",
    "maintenance_intervention",
    "no_event_control"
]

def main():
    base_out = Path("data_generation/event_showcase")
    if base_out.exists():
        shutil.rmtree(base_out)
    
    for family in FAMILIES:
        print(f"==================================================")
        print(f"Generating showcase for {family}...")
        print(f"==================================================")
        
        out_dir = base_out / family
        out_dir.mkdir(parents=True, exist_ok=True)
        
        # 1. Generate a single scenario of the target family
        cmd_gen = [
            "python", "-m", "data_generation", "generate",
            "--config", "data_generation/configs/main.yaml",
            "--output", str(out_dir),
            "--n-scenarios", "1",
            "--scenario-family", family
        ]
        
        try:
            subprocess.run(cmd_gen, check=True)
        except subprocess.CalledProcessError as e:
            print(f"Failed to generate for {family}: {e}")
            continue
            
        # 2. Plot the scenario report
        cmd_rep = [
            "python", "-m", "data_generation.generate_report",
            "--dir", str(out_dir)
        ]
        
        try:
            subprocess.run(cmd_rep, check=True)
        except subprocess.CalledProcessError as e:
            print(f"Failed to plot for {family}: {e}")
            continue
            
        print(f"Completed showcase for {family} -> {out_dir}\n")

if __name__ == "__main__":
    main()
