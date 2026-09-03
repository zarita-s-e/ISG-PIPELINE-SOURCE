import pandas as pd
from pathlib import Path
manifest = pd.read_parquet('data/test_20_runs/manifest.parquet')
for p in manifest['output_path']:
    path = Path(p)
    if not path.is_absolute():
        if not str(path).startswith("data/test_20_runs"):
            path = Path("data/test_20_runs") / path
    df = pd.read_parquet(path)
    if df['hrm_flow_kg_s'].max() > 150:
        print(f"File {p} max hrm_flow: {df['hrm_flow_kg_s'].max()}, max kba_flow: {df['kba_flow_kg_s'].max()}")
