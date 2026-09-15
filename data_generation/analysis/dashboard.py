import streamlit as st
import pandas as pd
import duckdb
from pathlib import Path
import plotly.graph_objects as go
import plotly.express as px
from PIL import Image

st.set_page_config(page_title="ISG PIPELINE SML Dataset Explorer", layout="wide")

script_dir = Path(__file__).resolve().parent
assets_path = script_dir.parent / "assets" / "In-Salah-Gas-Bordered.png"
if assets_path.exists():
    img = Image.open(assets_path)
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.image(img, use_container_width=True)

st.markdown(
    "<h1 style='text-align: center;'>ISG PIPELINE SML Dataset Explorer</h1>",
    unsafe_allow_html=True,
)
st.markdown("---")

default_sim_path = "dataset_output"
default_ml_path = "dataset_output_ml"

col_sim, col_ml, col_split = st.columns([2, 2, 1])
with col_sim:
    sim_path = st.text_input("Sim Dataset Path", value=default_sim_path)
with col_ml:
    ml_path = st.text_input("ML Dataset Path", value=default_ml_path)
with col_split:
    splits = ["raw_simulation", "train", "validation", "test", "rejected"]
    split = st.selectbox("Select Split for Trajectories/Windows", splits)
    
project_root = Path(__file__).resolve().parent.parent.parent

sim_dir = Path(sim_path)
if not sim_dir.exists() and (project_root / sim_path).exists():
    sim_dir = project_root / sim_path

ml_dir = Path(ml_path)
if not ml_dir.exists() and (project_root / ml_path).exists():
    ml_dir = project_root / ml_path

if not sim_dir.exists():
    st.error(f"Simulation Directory not found: {sim_dir} (searched CWD and {project_root / sim_path})")
    st.stop()
if not ml_dir.exists():
    st.error(f"ML Directory not found: {ml_dir} (searched CWD and {project_root / ml_path})")
    st.stop()


# --- Common Loading Functions ---
@st.cache_data
def load_parquet_duckdb(filepath):
    try:
        return duckdb.query(f"SELECT * FROM '{filepath}'").df()
    except Exception as e:
        return pd.DataFrame()


@st.cache_data
def aggregate_window_classes(dataset_dir: str):
    """Scan all window parquet files and aggregate ML class distributions."""
    class_counts = {"steady_state": 0, "mild_transient": 0, "heavy_transient": 0}
    total_windows = 0
    ds_path = Path(dataset_dir)
    for split_dir in ds_path.iterdir():
        if split_dir.is_dir() and split_dir.name in ["train", "validation", "test"]:
            win_dir = split_dir / "windows"
            if win_dir.exists():
                for w_file in win_dir.glob("*_windows.parquet"):
                    try:
                        query = f"SELECT window_class, COUNT(DISTINCT window_id) as cnt FROM read_parquet('{str(w_file)}') GROUP BY window_class"
                        res = duckdb.query(query).df()
                        for _, row in res.iterrows():
                            c_name = row["window_class"]
                            if c_name in class_counts:
                                class_counts[c_name] += row["cnt"]
                            else:
                                class_counts[c_name] = row["cnt"]
                            total_windows += row["cnt"]
                    except Exception:
                        pass
    return class_counts, total_windows


m_df = pd.DataFrame()
ml_df = pd.DataFrame()
manifest_path = sim_dir / "manifest.parquet"
ml_manifest_path = ml_dir / "ml_manifest.parquet"

if manifest_path.exists():
    m_df = load_parquet_duckdb(str(manifest_path))
if ml_manifest_path.exists():
    ml_df = load_parquet_duckdb(str(ml_manifest_path))

# Create tabs
tab_global, tab_rej, tab_traj, tab_windows, tab_config = st.tabs(
    [
        "Global Overview",
        "Rejection & QA Analytics",
        "Scenario Trajectories",
        "Window Explorer",
        "Configuration Parameters",
    ]
)

# ==========================================
# TAB 1: GLOBAL OVERVIEW
# ==========================================
with tab_global:
    st.header("Dataset Global Overview")
    if not m_df.empty:
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Scenarios", len(m_df))

        success_rate = (len(m_df[m_df["status"] == "ACCEPTED"]) / len(m_df)) * 100
        col2.metric("Simulation Success Rate", f"{success_rate:.1f}%")

        col3.metric("Dataset Families", len(m_df["scenario_family"].unique()))

        st.markdown("---")
        # Row 1 of charts
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("### Family Distribution (Accepted Only)")
            accepted_df = m_df[m_df["status"] == "ACCEPTED"]
            if not accepted_df.empty:
                fam_counts = accepted_df["scenario_family"].value_counts().reset_index()
                fam_counts.columns = ["Family", "Count"]
                fig_fam = px.pie(
                    fam_counts,
                    values="Count",
                    names="Family",
                    hole=0.4,
                    color_discrete_sequence=px.colors.sequential.Teal,
                )
                st.plotly_chart(fig_fam, use_container_width=True)
            else:
                st.info("No accepted scenarios.")

        with c2:
            st.markdown("### Scenario Pre-Event History Pattern")
            if not accepted_df.empty and "pattern" in accepted_df.columns:
                pat_counts = accepted_df["pattern"].value_counts().reset_index()
                pat_counts.columns = ["Pattern", "Count"]
                fig_pat = px.bar(pat_counts, x="Pattern", y="Count", color="Pattern")
                st.plotly_chart(fig_pat, use_container_width=True)
            else:
                st.info("Pattern data not available.")

        # Row 2 of charts (Splits and Rejections)
        c3, c4 = st.columns(2)
        with c3:
            st.markdown("### Split Distribution")
            if not ml_df.empty and "split" in ml_df.columns:
                split_counts = ml_df["split"].value_counts().reset_index()
                split_counts.columns = ["Split", "Count"]
                fig_split = px.pie(
                    split_counts,
                    values="Count",
                    names="Split",
                    hole=0.4,
                    color_discrete_sequence=px.colors.sequential.Plotly3,
                )
                st.plotly_chart(fig_split, use_container_width=True)
            else:
                st.info("Split column not present in manifest.")

        with c4:
            st.markdown("### Rejection Reasons")
            rejected_df = m_df[m_df["status"] == "REJECTED"]
            if not rejected_df.empty and "reason" in rejected_df.columns:
                # Some reasons are pipe separated if multiple failed
                all_reasons = []
                for r in rejected_df["reason"].dropna():
                    all_reasons.extend(r.split("|"))
                if all_reasons:
                    reason_df = pd.Series(all_reasons).value_counts().reset_index()
                    reason_df.columns = ["Reason", "Count"]
                    fig_reason = px.bar(
                        reason_df,
                        x="Count",
                        y="Reason",
                        orientation="h",
                        color="Count",
                        color_continuous_scale="Reds",
                    )
                    fig_reason.update_layout(yaxis={"categoryorder": "total ascending"})
                    st.plotly_chart(fig_reason, use_container_width=True)
                else:
                    st.info("No specific rejection reasons logged.")
            else:
                st.info("No rejected scenarios.")

        st.markdown("---")
        st.markdown("## ML Window Analytics")
        st.markdown(
            "Aggregated statistics across all generated sliding windows used for ML training."
        )
        with st.spinner(
            "Aggregating window statistics... this may take a moment on first load."
        ):
            class_counts, total_windows = aggregate_window_classes(str(ml_dir))

        col_w1, col_w2 = st.columns([1, 2])
        col_w1.metric("Total ML Windows Generated", f"{total_windows:,}")

        with col_w2:
            if total_windows > 0:
                win_df = pd.DataFrame(
                    list(class_counts.items()), columns=["Class", "Count"]
                )
                fig_win = px.pie(
                    win_df,
                    values="Count",
                    names="Class",
                    hole=0.4,
                    color_discrete_sequence=px.colors.sequential.Viridis,
                )
                st.plotly_chart(fig_win, use_container_width=True)
            else:
                st.info(
                    "No ML windows found. Ensure data generation created the windows."
                )

        st.markdown("### Raw Manifest Data")
        st.markdown("**Simulation Manifest (Phase 1)**")
        st.dataframe(m_df.head(100))
        st.markdown("**ML Manifest (Phase 2)**")
        st.dataframe(ml_df.head(100))
    else:
        st.warning("Manifest file is empty or not found.")

# ==========================================
# TAB 2: REJECTION & QA ANALYTICS
# ==========================================
with tab_rej:
    st.header("Comprehensive Rejection & QA Diagnostics")
    st.markdown(
        "In-depth physical rejection metrics, category distributions, failure mode histograms, and scenario family vulnerability analysis."
    )
    if not m_df.empty:
        rejected_df = m_df[m_df["status"] == "REJECTED"].copy()
        accepted_df = m_df[m_df["status"] == "ACCEPTED"].copy()
        
        # Metric Summary Cards
        r_col1, r_col2, r_col3, r_col4 = st.columns(4)
        total_rej = len(rejected_df)
        total_scen = len(m_df)
        rej_rate = (total_rej / total_scen * 100) if total_scen > 0 else 0
        r_col1.metric("Total Rejected Scenarios", total_rej)
        r_col2.metric("Rejection Rate", f"{rej_rate:.1f}%")
        r_col3.metric("Accepted Scenarios", len(accepted_df))
        
        # Parse individual rejection reasons
        all_reasons = []
        parsed_reason_counts = {}
        for r in rejected_df.get("reason", pd.Series()).dropna():
            parts = [p.strip() for p in str(r).split("|") if p.strip()]
            for p in parts:
                all_reasons.append(p)
                cat = p.split(":")[0] if ":" in p else p
                parsed_reason_counts[cat] = parsed_reason_counts.get(cat, 0) + 1
                
        most_common_cat = (
            max(parsed_reason_counts, key=parsed_reason_counts.get)
            if parsed_reason_counts
            else "None"
        )
        r_col4.metric("Top Failure Category", most_common_cat)
        
        st.markdown("---")
        
        # Row 1: Charts (Rejection Category Pie Chart & Rejection by Family Stacked Bar)
        rc1, rc2 = st.columns(2)
        with rc1:
            st.markdown("### Rejection Categories Distribution")
            if parsed_reason_counts:
                cat_df = pd.DataFrame(
                    list(parsed_reason_counts.items()), columns=["Category", "Count"]
                )
                fig_cat_pie = px.pie(
                    cat_df,
                    values="Count",
                    names="Category",
                    hole=0.4,
                    color_discrete_sequence=px.colors.sequential.Reds_r,
                )
                st.plotly_chart(fig_cat_pie, use_container_width=True)
            else:
                st.info("No detailed rejection categories logged.")

        with rc2:
            st.markdown("### Acceptance vs Rejection by Scenario Family")
            if "scenario_family" in m_df.columns:
                fam_status_df = (
                    m_df.groupby(["scenario_family", "status"])
                    .size()
                    .reset_index(name="Count")
                )
                fig_fam_stack = px.bar(
                    fam_status_df,
                    x="scenario_family",
                    y="Count",
                    color="status",
                    barmode="stack",
                    color_discrete_map={"ACCEPTED": "#00CC96", "REJECTED": "#EF553B"},
                )
                fig_fam_stack.update_layout(xaxis_title="Scenario Family")
                st.plotly_chart(fig_fam_stack, use_container_width=True)
            else:
                st.info("Scenario family metadata not available.")

        st.markdown("---")
        
        # Row 2: Fine-grained Reason Bar Chart & Pre-Event Pattern Stacked Bar
        rc3, rc4 = st.columns(2)
        with rc3:
            st.markdown("### Top Specific Rejection Root Causes")
            if all_reasons:
                reason_series = pd.Series(all_reasons).value_counts().reset_index()
                reason_series.columns = ["Detailed Reason", "Count"]
                fig_reason_bar = px.bar(
                    reason_series.head(10),
                    x="Count",
                    y="Detailed Reason",
                    orientation="h",
                    color="Count",
                    color_continuous_scale="Reds",
                )
                fig_reason_bar.update_layout(yaxis={"categoryorder": "total ascending"})
                st.plotly_chart(fig_reason_bar, use_container_width=True)
            else:
                st.info("No specific rejection details found.")

        with rc4:
            st.markdown("### Rejection Distribution by Pre-Event Pattern")
            if "pattern" in m_df.columns:
                pat_status_df = (
                    m_df.groupby(["pattern", "status"])
                    .size()
                    .reset_index(name="Count")
                )
                fig_pat_stack = px.bar(
                    pat_status_df,
                    x="pattern",
                    y="Count",
                    color="status",
                    barmode="group",
                    color_discrete_map={"ACCEPTED": "#2CA02C", "REJECTED": "#D62728"},
                )
                st.plotly_chart(fig_pat_stack, use_container_width=True)
            else:
                st.info("History pattern data not available.")

        # Row 3: Rejection Data Table & Inspector
        st.markdown("---")
        st.markdown("### Interactive Rejected Scenario Inspector")
        if not rejected_df.empty:
            sel_families = st.multiselect(
                "Filter by Scenario Family",
                options=sorted(rejected_df["scenario_family"].unique()),
                default=[],
            )
            search_query = st.text_input("Search Scenario ID or Reason", "")

            filtered_rej = rejected_df.copy()
            if sel_families:
                filtered_rej = filtered_rej[
                    filtered_rej["scenario_family"].isin(sel_families)
                ]
            if search_query:
                q = search_query.lower()
                filtered_rej = filtered_rej[
                    filtered_rej["scenario_id"].astype(str).str.lower().str.contains(q)
                    | filtered_rej["reason"].astype(str).str.lower().str.contains(q)
                ]

            st.markdown(f"**Showing {len(filtered_rej)} of {len(rejected_df)} Rejected Scenarios**")
            cols_to_show = [
                c
                for c in ["scenario_id", "scenario_family", "pattern", "reason", "seed"]
                if c in filtered_rej.columns
            ]
            st.dataframe(filtered_rej[cols_to_show], use_container_width=True)
        else:
            st.success("🎉 No scenarios rejected in this dataset!")
    else:
        st.warning("Manifest file is empty or not loaded.")

# ==========================================
# (Sidebar controls moved to top header)
# ==========================================
# ==========================================
# TAB 3: SCENARIO TRAJECTORIES
# ==========================================
with tab_traj:
    st.header("Raw Physics Trajectories")
    if split == "raw_simulation":
        traj_dir = sim_dir / "trajectories"
    elif split == "rejected":
        traj_dir = sim_dir / "rejected" / "trajectories"
    else:
        traj_dir = ml_dir / split / "trajectories"
    if not traj_dir.exists():
        st.warning(f"No trajectories directory found at {traj_dir}")
    else:
        traj_files = list(traj_dir.glob("*.parquet"))
        if not traj_files:
            st.warning(f"No parquet files found in {traj_dir}")
        else:
            traj_files = sorted(traj_files, key=lambda x: x.stem)
            traj_names = [f.stem for f in traj_files]

            import random

            # Mapping scenario_id -> scenario_family
            id_to_family = {}
            if not m_df.empty and "scenario_id" in m_df.columns and "scenario_family" in m_df.columns:
                id_to_family = dict(zip(m_df["scenario_id"], m_df["scenario_family"]))

            # Family filter list
            all_traj_families = ["All Families"]
            if id_to_family:
                families_present = sorted(list(set(id_to_family.get(s, "Unknown") for s in traj_names)))
                all_traj_families.extend(families_present)

            col_fam_t, col_sel_t, col_btn_t = st.columns([2, 3, 1])
            with col_fam_t:
                selected_traj_fam = st.selectbox(
                    "Filter by Family", all_traj_families, key="traj_fam_filter"
                )

            if selected_traj_fam != "All Families":
                filtered_traj_names = [
                    s for s in traj_names if id_to_family.get(s, "Unknown") == selected_traj_fam
                ]
            else:
                filtered_traj_names = traj_names

            if not filtered_traj_names:
                st.warning(f"No trajectories match family '{selected_traj_fam}' in split '{split}'.")
            else:
                current_traj_select = st.session_state.get("traj_select", None)
                default_traj_idx = (
                    filtered_traj_names.index(current_traj_select)
                    if current_traj_select in filtered_traj_names
                    else 0
                )

                with col_btn_t:
                    st.write("")
                    st.write("")
                    if st.button("🎲 Random Scenario", key="btn_rand_traj"):
                        st.session_state.traj_select = random.choice(filtered_traj_names)

                with col_sel_t:
                    selected_traj_name = st.selectbox(
                        "Select Trajectory",
                        filtered_traj_names,
                        index=default_traj_idx,
                        key="traj_select",
                    )

                t_file = traj_dir / f"{selected_traj_name}.parquet"
                with st.spinner(f"Loading {selected_traj_name}..."):
                    t_df = load_parquet_duckdb(str(t_file))

                if not t_df.empty:
                    scenario_type = "Unknown"
                    scenario_pattern = "Unknown"
                    scenario_split = "Unknown"
                    rejection_reason = None
                    if not m_df.empty:
                        m_row = m_df[m_df["scenario_id"] == selected_traj_name]
                        if not m_row.empty:
                            scenario_type = m_row.iloc[0]["scenario_family"]
                            if "pattern" in m_row.columns:
                                scenario_pattern = m_row.iloc[0]["pattern"]
                                
                            if not ml_df.empty:
                                ml_row = ml_df[ml_df["scenario_id"] == selected_traj_name]
                                if not ml_row.empty and "split" in ml_row.columns:
                                    scenario_split = ml_row.iloc[0]["split"]
                                    
                            if m_row.iloc[0]["status"] != "ACCEPTED":
                                rejection_reason = m_row.iloc[0].get(
                                    "reason", "Unknown failure"
                                )

                    st.markdown(f"### Exploring Scenario: {selected_traj_name}")
                    if rejection_reason:
                        st.error(f"🚨 **REJECTED SCENARIO:** {rejection_reason}")
                    st.markdown(
                        f"**Family:** {scenario_type} | **Pattern:** {scenario_pattern} | **Split:** {scenario_split}"
                    )

                    col1, col2 = st.columns(2)
                    col1.metric("Total Datapoints (Simulation Steps)", len(t_df))
                    col2.metric(
                        "Simulation Duration (Hours)",
                        f"{t_df['time_s'].max() / 3600.0:.2f}",
                    )

                    # Plot Continuous Physics
                    def plot_continuous(df, y_cols, title, y_label, scale=1.0):
                        fig = go.Figure()
                        colors = ["#00BFFF", "#FF8C00", "#00FF7F", "#FF1493"]
                        valid_cols = [c for c in y_cols if c in df.columns]
                        if not valid_cols:
                            return None

                        for i, col in enumerate(valid_cols):
                            fig.add_trace(
                                go.Scatter(
                                    x=df["time_s"] / 3600.0,
                                    y=df[col] * scale,
                                    mode="lines",
                                    name=col,
                                    line=dict(color=colors[i % len(colors)]),
                                )
                            )
                        fig.update_layout(
                            title=title,
                            xaxis_title="Time (hours)",
                            yaxis_title=y_label,
                            template="plotly_dark",
                            height=400,
                            margin=dict(l=20, r=20, t=40, b=20),
                        )
                        return fig

                    fig_p = plot_continuous(
                        t_df,
                        ["inlet_pressure_Pa", "outlet_pressure_Pa"],
                        "Continuous Pressures (bar)",
                        "Pressure (bar)",
                        scale=1e-5,
                    )
                    if fig_p:
                        st.plotly_chart(fig_p, use_container_width=True)

                    fig_f = plot_continuous(
                        t_df,
                        ["inlet_flow_kg_s", "outlet_flow_kg_s"],
                        "Continuous Mass Flow (tonnes/hour)",
                        "Flow (tonnes/hour)",
                        scale=3.6,
                    )
                    if fig_f:
                        st.plotly_chart(fig_f, use_container_width=True)

                    fig_l = plot_continuous(
                        t_df,
                        ["linepack_kg"],
                        "Continuous Linepack (tonnes)",
                        "Linepack (tonnes)",
                        scale=1e-3,
                    )
                    if fig_l:
                        st.plotly_chart(fig_l, use_container_width=True)

# ==========================================
# TAB 4: WINDOW EXPLORER
# ==========================================
with tab_windows:
    st.header("ML Windows Explorer")
    win_split = split if split in ["train", "validation", "test"] else "train"
    if split in ["raw_simulation", "rejected"]:
        st.info(
            f"ℹ️ ML sliding windows are created during Phase 2 ML preparation for ML splits ('train', 'validation', 'test'). Currently displaying **{win_split}** split windows."
        )
    windows_dir = ml_dir / win_split / "windows"
    if not windows_dir.exists():
        st.warning(f"No windows directory found at {windows_dir}")
    else:
        window_files = list(windows_dir.glob("*_windows.parquet"))
        if not window_files:
            st.warning(f"No parquet files found in {windows_dir}")
        else:
            window_files = sorted(window_files, key=lambda x: x.stem)
            scenario_names = [f.stem for f in window_files]

            import random

            # Mapping scenario_id -> scenario_family
            id_to_family = {}
            if not m_df.empty and "scenario_id" in m_df.columns and "scenario_family" in m_df.columns:
                id_to_family = dict(zip(m_df["scenario_id"], m_df["scenario_family"]))

            # Available families present in this split's window files
            win_families = ["All Families"]
            if id_to_family:
                families_present = sorted(list(set(
                    id_to_family.get(s.replace("_windows", ""), "Unknown") for s in scenario_names
                )))
                win_families.extend(families_present)

            col_fam_w, col_sel_s, col_btn_s = st.columns([2, 3, 1])
            with col_fam_w:
                selected_win_fam = st.selectbox(
                    "Filter by Family", win_families, key="win_fam_filter"
                )

            if selected_win_fam != "All Families":
                filtered_scenario_names = [
                    s for s in scenario_names
                    if id_to_family.get(s.replace("_windows", ""), "Unknown") == selected_win_fam
                ]
            else:
                filtered_scenario_names = scenario_names

            if not filtered_scenario_names:
                st.warning(f"No window files match family '{selected_win_fam}' in the '{win_split}' split.")
            else:
                current_win_select = st.session_state.get("win_select", None)
                if current_win_select in filtered_scenario_names:
                    default_idx = filtered_scenario_names.index(current_win_select)
                elif "selected_traj_name" in locals() and f"{selected_traj_name}_windows" in filtered_scenario_names:
                    default_idx = filtered_scenario_names.index(f"{selected_traj_name}_windows")
                else:
                    default_idx = 0

                with col_btn_s:
                    st.write("")
                    st.write("")
                    if st.button("🎲 Global Random Window", key="btn_rand_global_win"):
                        st.session_state.win_select = random.choice(filtered_scenario_names)
                        st.session_state.force_random_win = True

                with col_sel_s:
                    selected_scenario_name = st.selectbox(
                        "Select Scenario Window File",
                        filtered_scenario_names,
                        index=default_idx,
                        key="win_select",
                    )

                w_file = windows_dir / f"{selected_scenario_name}.parquet"
                with st.spinner(f"Loading {selected_scenario_name}..."):
                    df = load_parquet_duckdb(str(w_file))

                if not df.empty and "window_id" in df.columns:
                    # Optional Class Filter within scenario
                    available_classes = ["All Classes"]
                    if "window_class" in df.columns:
                        available_classes.extend(sorted(df["window_class"].dropna().unique().tolist()))

                    col_cls_w, col_sel_w, col_btn_w = st.columns([2, 3, 1])
                    with col_cls_w:
                        selected_class = st.selectbox(
                            "Filter by Window Class", available_classes, key="win_class_filter"
                        )

                    if selected_class != "All Classes" and "window_class" in df.columns:
                        sub_df = df[df["window_class"] == selected_class]
                    else:
                        sub_df = df

                    window_ids = sorted(sub_df["window_id"].unique().tolist()) if not sub_df.empty else []

                    if not window_ids:
                        st.warning(f"No windows match class '{selected_class}' in scenario '{selected_scenario_name}'.")
                    else:
                        if st.session_state.get("force_random_win", False):
                            st.session_state.win_id_select = random.choice(window_ids)
                            st.session_state.force_random_win = False

                        current_win_id = st.session_state.get("win_id_select", None)
                        default_win_id_idx = (
                            window_ids.index(current_win_id)
                            if current_win_id in window_ids
                            else 0
                        )

                        with col_btn_w:
                            st.write("")
                            st.write("")
                            if st.button(
                                "🎲 Random Window (Current)", key="btn_rand_win"
                            ):
                                st.session_state.win_id_select = random.choice(window_ids)

                        with col_sel_w:
                            selected_window = st.selectbox(
                                "Select Window ID",
                                window_ids,
                                index=default_win_id_idx,
                                key="win_id_select",
                            )

                w_df = df[df["window_id"] == selected_window]

                scenario_id = selected_scenario_name.replace("_windows", "")
                scenario_type = "Unknown"
                if not m_df.empty:
                    m_row = m_df[m_df["scenario_id"] == scenario_id]
                    if not m_row.empty:
                        scenario_type = m_row.iloc[0]["scenario_family"]
                st.markdown(
                    f"### Exploring Window: {selected_window} | Scenario Type: {scenario_type}"
                )

                col1, col2, col3 = st.columns(3)
                w_class_display = (
                    w_df["window_class"].iloc[0]
                    if "window_class" in w_df.columns
                    else "N/A (Old Format)"
                )
                mode_display = (
                    w_df["mode"].iloc[0]
                    if "mode" in w_df.columns
                    else "N/A (Old Format)"
                )
                col1.metric("Window Class", w_class_display)
                col2.metric("Scenario Mode", mode_display)
                col3.metric("Total Datapoints", len(w_df))

                def plot_timeseries(df, y_cols, title, y_label, scale=1.0):
                    fig = go.Figure()
                    if "partition" in df.columns:
                        partitions = df["partition"].unique()
                        colors = ["#00BFFF", "#FF8C00", "#00FF7F", "#FF1493"]
                        for i, col in enumerate(y_cols):
                            if col not in df.columns:
                                continue
                            for part in partitions:
                                part_df = df[df["partition"] == part]
                                dash = (
                                    "solid"
                                    if part == "history"
                                    else (
                                        "dashdot"
                                        if part == "future_prescribed_inputs"
                                        else "dot"
                                    )
                                )
                                fig.add_trace(
                                    go.Scatter(
                                        x=part_df["time_s"] / 3600.0,
                                        y=part_df[col] * scale,
                                        mode="lines",
                                        name=f"{col} ({part})",
                                        line=dict(
                                            color=colors[i % len(colors)],
                                            dash=dash,
                                            width=2,
                                        ),
                                    )
                                )
                        hist_df = df[df["partition"] == "history"]
                        if not hist_df.empty:
                            cutoff_time = hist_df["time_s"].max() / 3600.0
                            fig.add_vline(
                                x=cutoff_time,
                                line_width=2,
                                line_dash="dash",
                                line_color="red",
                            )
                            fig.add_annotation(
                                x=cutoff_time,
                                y=1,
                                yref="paper",
                                text="Future Prediction Starts",
                                showarrow=False,
                                bgcolor="red",
                                font=dict(color="white"),
                            )
                    else:
                        for col in y_cols:
                            if col in df.columns:
                                fig.add_trace(
                                    go.Scatter(
                                        x=df["time_s"] / 3600.0,
                                        y=df[col] * scale,
                                        mode="lines",
                                        name=col,
                                    )
                                )
                    fig.update_layout(
                        title=title,
                        xaxis_title="Time (hours relative to window start)",
                        yaxis_title=y_label,
                        template="plotly_dark",
                        height=400,
                        margin=dict(l=20, r=20, t=40, b=20),
                    )
                    return fig

                p_cols = [
                    c
                    for c in ["inlet_pressure_Pa", "outlet_pressure_Pa"]
                    if c in w_df.columns
                ]
                if p_cols:
                    st.plotly_chart(
                        plot_timeseries(
                            w_df,
                            p_cols,
                            "Pressure Timeseries",
                            "Pressure (bar)",
                            scale=1e-5,
                        ),
                        use_container_width=True,
                    )

                f_cols = [
                    c
                    for c in ["inlet_flow_kg_s", "outlet_flow_kg_s"]
                    if c in w_df.columns
                ]
                if f_cols:
                    st.plotly_chart(
                        plot_timeseries(
                            w_df,
                            f_cols,
                            "Mass Flow Timeseries",
                            "Flow (tonnes/hour)",
                            scale=3.6,
                        ),
                        use_container_width=True,
                    )

                l_cols = [c for c in ["linepack_kg"] if c in w_df.columns]
                if l_cols:
                    st.plotly_chart(
                        plot_timeseries(
                            w_df,
                            l_cols,
                            "Linepack Timeseries",
                            "Linepack (tonnes)",
                            scale=1e-3,
                        ),
                        use_container_width=True,
                    )

# ==========================================
# TAB 4: CONFIGURATION PARAMETERS
# ==========================================
with tab_config:
    st.header("Pipeline Generation Configuration")
    st.markdown(
        "Detailed parameter boundaries and physics constraints used during data generation."
    )

    import json

    # Locate the embedded metadata config that was saved at generation time
    metadata_config_path = sim_dir / "metadata" / "generation_config.json"

    if metadata_config_path.exists():
        try:
            with open(metadata_config_path, "r") as f:
                config_data = json.load(f)

            # Create sub-tabs for refined metadata
            tab_env, tab_val, tab_sim, tab_ml, tab_norm, tab_raw = st.tabs(
                [
                    "Envelope & Events",
                    "Physics Validation",
                    "Simulator Settings",
                    "ML Pipeline",
                    "Normalization Statistics",
                    "Raw JSON Config",
                ]
            )

            gen_config = config_data.get("generator_config", {})
            sim_config = config_data.get("simulator_config", {})

            with tab_env:
                st.subheader("Operating Envelope & Scenarios")
                
                env = gen_config.get("envelope", {})
                if env:
                    st.markdown("#### Baseline Envelope (Nominal Values)")
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Inlet Flow (kg/s)", env.get("inlet_flow_kg_s", {}).get("nominal"))
                    c2.metric("Inlet Pressure (bar)", round(env.get("inlet_pressure_Pa", {}).get("nominal", 0) / 1e5, 2))
                    c3.metric("Inlet Temp (K)", env.get("inlet_temperature_K", {}).get("nominal"))
                    
                    c4, c5, c6 = st.columns(3)
                    c4.metric("Outlet Flow (kg/s)", env.get("outlet_flow_kg_s", {}).get("nominal"))
                    c5.metric("Outlet Pressure (bar)", round(env.get("outlet_pressure_Pa", {}).get("nominal", 0) / 1e5, 2))
                    c6.metric("Outlet Temp (K)", env.get("outlet_temperature_K", {}).get("nominal"))
                
                events = gen_config.get("events", {})
                if events and "weights" in events:
                    st.markdown("#### Scenario Family Distribution Weights")
                    weights_df = pd.DataFrame.from_dict(events["weights"], orient="index", columns=["Probability"])
                    st.dataframe(weights_df, use_container_width=True)

            with tab_val:
                st.subheader("Physics & Numeric Validation Constraints")
                constraints = {
                    "Pressure Bounds (bar)": f"{gen_config.get('pressure_bounds', {}).get('min_Pa', 0)/1e5} - {gen_config.get('pressure_bounds', {}).get('max_Pa', 0)/1e5}",
                    "Flow Max (kg/s)": str(gen_config.get("flow_bounds", {}).get("max_absolute_kg_s", "N/A")),
                    "Temp Bounds (K)": f"{gen_config.get('temperature_bounds', {}).get('min_K', 0)} - {gen_config.get('temperature_bounds', {}).get('max_K', 0)}",
                    "Linepack Enabled": str(gen_config.get("linepack_bounds", {}).get("enabled", False)),
                    "Linepack Bounds (tonnes)": f"{gen_config.get('linepack_bounds', {}).get('min_tonnes', 0)} - {gen_config.get('linepack_bounds', {}).get('max_tonnes', 0)}",
                    "Numeric Instability Enabled": str(gen_config.get("numeric_instability", {}).get("enabled", False)),
                }
                st.dataframe(pd.DataFrame([(k, str(v)) for k, v in constraints.items()], columns=["Constraint", "Value"]), use_container_width=True)
                
                thresholds = gen_config.get("numeric_instability", {}).get("thresholds", {})
                if thresholds:
                    st.markdown("#### Numeric Instability Thresholds")
                    thresh_df = pd.DataFrame.from_dict(thresholds, orient="index")
                    st.dataframe(thresh_df, use_container_width=True)

            with tab_sim:
                st.subheader("Fluid Dynamics Simulator Config")
                c1, c2, c3 = st.columns(3)
                c1.metric("Diameter (m)", sim_config.get("diameter"))
                c2.metric("Roughness", sim_config.get("roughness"))
                c3.metric("Spatial Nodes", sim_config.get("n_nodes"))
                
                c4, c5, c6 = st.columns(3)
                c4.metric("Fluid", sim_config.get("fluid_name"))
                c5.metric("Rel Tol", sim_config.get("rtol"))
                c6.metric("Abs Tol", sim_config.get("atol"))
                
                gas = sim_config.get("gas_composition", {})
                if gas:
                    st.markdown("#### Gas Composition")
                    gas_df = pd.DataFrame.from_dict(gas, orient="index", columns=["Fraction"])
                    st.dataframe(gas_df[gas_df["Fraction"] > 0], use_container_width=True)
                    
            with tab_ml:
                st.subheader("Machine Learning Window Extraction")
                import yaml
                windows_yaml_path = script_dir.parent / "configs" / "windows.yaml"
                if windows_yaml_path.exists():
                    try:
                        with open(windows_yaml_path, "r") as fy:
                            ml_conf = yaml.safe_load(fy)
                        
                        w = ml_conf.get("windows", {})
                        c1, c2, c3, c4 = st.columns(4)
                        c1.metric("History Context (min)", w.get("history_length_minutes"))
                        c2.metric("Forecast Horizon (min)", w.get("forecast_horizon_minutes"))
                        c3.metric("Window Stride (min)", w.get("stride_minutes"))
                        c4.metric("Sampling DT (sec)", w.get("ml_sampling_dt_seconds"))
                        
                        splits = ml_conf.get("splitting", {})
                        if splits:
                            st.markdown("#### Dataset Splitting Ratios")
                            splits_df = pd.DataFrame.from_dict(splits, orient="index", columns=["Ratio"])
                            st.dataframe(splits_df, use_container_width=True)
                    except Exception as e:
                        st.error(f"Failed to load ML config: {e}")
                else:
                    st.info(f"Could not locate {windows_yaml_path} to render ML configurations.")

            with tab_norm:
                st.subheader("Dataset Normalization Statistics")
                st.markdown("These statistics are calculated across the entire Training split and are used to scale data for ML models.")
                norm_path_1 = ml_dir / "metadata" / "normalization.json"
                norm_path_2 = ml_dir / "metadata" / "normalization_stats.json"
                norm_path = norm_path_1 if norm_path_1.exists() else norm_path_2
                
                if norm_path.exists():
                    try:
                        with open(norm_path, "r") as f:
                            norm_data = json.load(f)
                        if norm_data:
                            norm_df = pd.DataFrame.from_dict(norm_data, orient="index")
                            st.dataframe(norm_df, use_container_width=True)
                        else:
                            st.info("Normalization stats file is empty.")
                    except Exception as e:
                        st.error(f"Failed to load normalization stats: {e}")
                else:
                    st.info(f"No normalization stats found in {ml_dir / 'metadata'}.")

            with tab_raw:
                st.subheader("Raw Generation Metadata")
                with st.expander("View Generator Config"):
                    st.json(config_data.get("generator_config", {}), expanded=True)
                with st.expander("View Simulator Config"):
                    st.json(config_data.get("simulator_config", {}), expanded=True)

        except Exception as e:
            st.error(f"Failed to parse generation config: {e}")
    else:
        st.warning(
            f"No generation configuration found embedded in the dataset at {metadata_config_path}. Was this dataset generated with an older version of the pipeline?"
        )
