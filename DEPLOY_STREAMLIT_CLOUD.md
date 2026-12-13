# Deploying PipeTwin-450 EDA Studio to Streamlit Community Cloud

The `deploy/streamlit-cloud` branch packages all three interactive pages of **PipeTwin-450 EDA Studio** alongside a self-contained Cloud Data Pack (`< 50 MiB` per tracked file, CPU-only PyTorch wheels, zero post-processing phase).

## 1. Review & Push `deploy/streamlit-cloud`

This branch is currently prepared locally so you can review commits before pushing:

```bash
git log -n 3 --stat
git push -u origin deploy/streamlit-cloud
```

*(Check your remote with `git remote get-url origin`.)*

## 2. Streamlit Community Cloud App Settings

In [share.streamlit.io](https://share.streamlit.io/) -> **Create app** -> **Deploy a public app from GitHub**, enter:

- **Repository:** `<your-github-owner>/<your-repo>` (from `git remote get-url origin`)
- **Branch:** `deploy/streamlit-cloud`
- **Main file path:** `streamlit_app.py`
- **Python version (Advanced settings):** `3.12`

No `st.secrets` or environment variables are required (`streamlit_app.py` defaults to `data/physics_pool`, `data/projections`, `pool-v4.1-pilot`, and single-threaded BLAS/Numba execution).

## 3. Included Pages & Data Pack

1. **Page 1 — `Dataset explorer` (`dataset_explorer`):**
   - Loads `data/physics_pool/` (`pool-v4.1-pilot` view + 3 OOD packs) and `data/projections/pool-v4.1-pilot__proj_1h_lh13_lf168_modal_scada/`.
2. **Page 2 — `Model benchmarks & diagnostics` (`model_benchmarks`):**
   - Loads `data/projections/eval_runs/pipetwin-v4-1-bench-final-multi-arch/` (`master_scorecard.json`, `master_leaderboard.csv`, compact `master_predictions.parquet`, and 300-DPI diagnostics), `calibration_bench_pi_gru_v2-3-r2/`, and all 4 v2.3 training run scorecards & convergence histories (`PI-GRU`, `PI-LSTM`, `FNO-FiLM`, `Transformer`).
3. **Page 3 — `Online deployment simulation` (`online_deployment`):**
   - Loads `data/scada_transient_317h.csv` (371h Raw SCADA field telemetry), precomputed benchmark bundles under `data/projections/eval_runs/scada_371h_online_comparison_pi_lstm_vs_pi_gru/`, and frozen `PI-GRU` / `PI-LSTM` `checkpoint_best.pt` weights + normalizer / DST-I basis / GERG-2008 PVT lookup table for live causal simulation (`Online M6_iukf`, `Oracle θ*`, and `Custom θ what-if`).

## 4. Local Smoke Launch (Cloud Mode)

```bash
./venv/bin/streamlit run streamlit_app.py
```
