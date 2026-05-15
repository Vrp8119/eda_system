from __future__ import annotations
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
import pandas as pd
import json

from core import DataContext, AnalysisConfig
from modules import (
    HierarchyBuilderModule, HierarchyExecutorModule,
    DataScopeModule, ScalingModule, CorrelationFilteringModule,
    VIFPruningModule, MannWhitneyUModule, KruskalWallisModule,
    ChiSquareTestModule, MutualInformationModule, PCAModule,
    DistributionPlotsModule, BivariatePlotsModule, PCAVizModule, HeatmapModule,
    HierarchySummaryModule, RobustFeatureSummaryModule,
    StatisticalResultsSummaryModule, NarrativeReportModule,
)
from ui import render_sidebar, render_artifacts_by_type

st.set_page_config(page_title="EDA System", page_icon="🔬", layout="wide")
st.title("🔬 Modular EDA & Statistical Analysis Platform")

# ── File upload ──────────────────────────────────────────────────────────────
uploaded = st.file_uploader("Upload a CSV file to begin", type=["csv"])

if uploaded is None:
    st.info("Upload a CSV file to configure and run the analysis pipeline.")
    st.stop()

@st.cache_data
def load_df(file) -> pd.DataFrame:
    return pd.read_csv(file)

df = load_df(uploaded)

# ── Sidebar configuration ────────────────────────────────────────────────────
config = render_sidebar(df)

# ── Main tabs ────────────────────────────────────────────────────────────────
tab_preview, tab_config, tab_log, tab_artifacts, tab_metadata, tab_reports = st.tabs([
    "Data Preview", "Configuration", "Execution Log", "Artifacts", "Metadata", "Reports"
])

with tab_preview:
    st.subheader("Dataset Preview")
    st.write(f"Shape: **{df.shape[0]} rows × {df.shape[1]} columns**")
    st.dataframe(df.head(50), use_container_width=True)
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Column Types")
        dtype_df = pd.DataFrame({"column": df.columns, "dtype": df.dtypes.values,
                                  "nulls": df.isnull().sum().values,
                                  "unique": [df[c].nunique() for c in df.columns]})
        st.dataframe(dtype_df, use_container_width=True)
    with col2:
        st.subheader("Descriptive Statistics")
        st.dataframe(df.describe(include="all").T, use_container_width=True)

with tab_config:
    st.subheader("Current Analysis Configuration")
    config_dict = {
        "target_column": config.target_column,
        "selected_numerical_features": list(config.selected_numerical_features),
        "selected_categorical_features": list(config.selected_categorical_features),
        "hierarchy_definition": list(config.hierarchy_definition),
        "row_filters": [{"column": f.column, "operator": f.operator,
                          "value": str(f.value), "enabled": f.enabled}
                        for f in config.row_filters],
        "scaling": {"enabled": config.scaling_enabled, "method": config.scaling_method},
        "correlation": {"enabled": config.correlation_enabled,
                         "method": config.correlation_method,
                         "threshold": config.correlation_threshold,
                         "strategy": config.correlation_removal_strategy},
        "vif": {"enabled": config.vif_enabled, "threshold": config.vif_threshold,
                 "max_iterations": config.vif_max_iterations,
                 "excluded_features": list(config.vif_excluded_features)},
        "statistical_tests": {"mann_whitney": config.mann_whitney_enabled,
                               "kruskal_wallis": config.kruskal_wallis_enabled,
                               "chi_square": config.chi_square_enabled,
                               "mutual_information": config.mutual_info_enabled},
        "pca": {"enabled": config.pca_enabled, "strategy": config.pca_strategy,
                 "n_components": config.pca_n_components,
                 "variance_threshold": config.pca_variance_threshold},
        "statistical_thresholds": {"alpha": config.significance_level,
                                    "multiple_testing_correction": config.multiple_testing_correction,
                                    "correction_method": config.multiple_testing_method},
        "min_samples": {"total": config.min_total_samples,
                         "per_class": config.min_samples_per_class,
                         "per_group": config.min_samples_per_group},
    }
    st.json(config_dict)
    config_json = json.dumps(config_dict, indent=2).encode("utf-8")
    st.download_button("Download config.json", config_json,
                       file_name="analysis_config.json", mime="application/json")

# ── Run Analysis button ──────────────────────────────────────────────────────
run_clicked = st.sidebar.button("▶ Run Analysis", type="primary", use_container_width=True)

if not run_clicked:
    with tab_log:
        st.info("Configure the analysis in the sidebar, then click **Run Analysis**.")
    st.stop()

# ── Pipeline execution ────────────────────────────────────────────────────────
with tab_log:
    log_container = st.container()

def log(msg: str, level: str = "info"):
    with log_container:
        if level == "warning":
            st.warning(msg)
        elif level == "error":
            st.error(msg)
        elif level == "success":
            st.success(msg)
        else:
            st.write(f"ℹ {msg}")

log("Starting EDA pipeline...")

# Build initial DataContext
initial_ctx = DataContext(
    df=df.copy(),
    target=config.target_column,
    numerical_features=list(config.selected_numerical_features),
    categorical_features=list(config.selected_categorical_features),
)

all_artifacts = []
execution_log = []

# Step 1: DataScopeModule (FIRST — before hierarchy)
log("Running DataScopeModule (row filtering)...")
data_scope = DataScopeModule()
val = data_scope.validate(initial_ctx, config)
if not val.valid:
    for err in val.errors:
        log(f"DataScopeModule validation error: {err}", "error")
    st.stop()

scoped_ctx, scope_arts = data_scope.run(initial_ctx, config)
all_artifacts.extend(scope_arts)
rows_after = scoped_ctx.metadata.get("rows_after_filtering", len(scoped_ctx.df))
log(f"DataScopeModule: {rows_after} rows after filtering.")

if rows_after == 0:
    log("Dataset is empty after filtering. Analysis stopped.", "error")
    st.stop()

# Step 2: Build hierarchy nodes
log("Building hierarchy nodes...")
hierarchy_builder = HierarchyBuilderModule()
val = hierarchy_builder.validate(scoped_ctx, config)
if not val.valid:
    for err in val.errors:
        log(f"HierarchyBuilder error: {err}", "error")
    st.stop()

nodes = hierarchy_builder.build_nodes(scoped_ctx, config)
log(f"HierarchyBuilder: {len(nodes)} node(s) created.")

# Step 3: Build per-node pipeline
per_node_modules = []
if config.scaling_enabled or config.pca_enabled:
    per_node_modules.append(ScalingModule())
if config.correlation_enabled:
    per_node_modules.append(CorrelationFilteringModule())
if config.vif_enabled:
    per_node_modules.append(VIFPruningModule())
if config.mann_whitney_enabled:
    per_node_modules.append(MannWhitneyUModule())
if config.kruskal_wallis_enabled:
    per_node_modules.append(KruskalWallisModule())
if config.chi_square_enabled:
    per_node_modules.append(ChiSquareTestModule())
if config.mutual_info_enabled:
    per_node_modules.append(MutualInformationModule())
if config.pca_enabled:
    per_node_modules.append(PCAModule())
if config.visualization_enabled:
    per_node_modules.extend([DistributionPlotsModule(), BivariatePlotsModule(), PCAVizModule()])

# Step 4: Execute all nodes
log(f"Executing {len(per_node_modules)} module(s) across {len(nodes)} node(s)...")
executor = HierarchyExecutorModule()
result_nodes, node_artifacts, execution_log = executor.execute_nodes(
    nodes, config, per_node_modules, min_samples=config.min_total_samples
)
all_artifacts.extend(node_artifacts)

executed = [e for e in execution_log if e.get("status") == "executed"]
skipped = [e for e in execution_log if e.get("status") == "skipped"]
log(f"Execution complete: {len(executed)} node(s) executed, {len(skipped)} skipped.", "success")
for e in skipped:
    log(f"Skipped node {e['hierarchy_path']}: {e.get('skip_reason', '')}", "warning")

# Step 5: Cross-node heatmap
if config.visualization_enabled:
    heatmap_module = HeatmapModule()
    heatmap_arts = heatmap_module.run_cross_node(result_nodes, all_artifacts, config)
    all_artifacts.extend(heatmap_arts)

# Step 6: Reporting
report_artifacts = []
if config.reporting_enabled:
    log("Generating reports...")
    global_path = {}

    hier_summary = HierarchySummaryModule()
    report_artifacts.extend(hier_summary.run_from_log(execution_log, config, global_path))

    robust = RobustFeatureSummaryModule()
    report_artifacts.extend(robust.run_from_artifacts(all_artifacts, config, global_path))

    stats_summary = StatisticalResultsSummaryModule()
    report_artifacts.extend(stats_summary.run_from_artifacts(all_artifacts, config, global_path))

    narrative = NarrativeReportModule()
    report_artifacts.extend(narrative.run_from_artifacts(
        all_artifacts, execution_log, config, scoped_ctx, global_path
    ))

log("Pipeline finished.", "success")

# ── Display results ──────────────────────────────────────────────────────────
with tab_artifacts:
    st.subheader(f"Analysis Artifacts ({len(all_artifacts)} total)")
    render_artifacts_by_type(all_artifacts)

with tab_metadata:
    st.subheader("Metadata per Hierarchy Node")
    for node in result_nodes:
        path_label = (", ".join(f"{k}={v}" for k, v in node.hierarchy_path.items())
                      if node.hierarchy_path else "root")
        # Serialize non-JSON-safe types
        safe_meta = {}
        for k, v in node.metadata.items():
            if hasattr(v, "to_dict"):
                safe_meta[k] = v.to_dict()
            elif hasattr(v, "tolist"):
                safe_meta[k] = v.tolist()
            else:
                safe_meta[k] = v
        with st.expander(f"Node: {path_label} | {node.metadata.get('number_of_samples', len(node.df))} samples"):
            st.json(safe_meta)

    # Global (scoped) metadata
    with st.expander("Global metadata (post data-scope)"):
        safe_global = {}
        for k, v in scoped_ctx.metadata.items():
            if hasattr(v, "to_dict"):
                safe_global[k] = v.to_dict()
            elif hasattr(v, "tolist"):
                safe_global[k] = v.tolist()
            else:
                safe_global[k] = v
        st.json(safe_global)

with tab_reports:
    st.subheader("Analysis Reports")
    if not report_artifacts:
        st.info("Enable 'Reporting' in the sidebar to generate reports.")
    else:
        render_artifacts_by_type(report_artifacts)
