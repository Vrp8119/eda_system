from __future__ import annotations
import streamlit as st
import pandas as pd
from core import AnalysisConfig, RowFilter


def render_sidebar(df: pd.DataFrame) -> AnalysisConfig | None:
    """Render the full configuration sidebar. Returns AnalysisConfig or None if not ready."""
    st.sidebar.title("EDA System Configuration")

    all_cols = list(df.columns)
    num_cols = df.select_dtypes(include="number").columns.tolist()
    cat_cols = df.select_dtypes(exclude="number").columns.tolist()

    # --- Target ---
    st.sidebar.header("1. Target & Features")
    target_col = st.sidebar.selectbox("Target column", all_cols, key="target_col")

    remaining_num = [c for c in num_cols if c != target_col]
    remaining_cat = [c for c in cat_cols if c != target_col]

    selected_num = st.sidebar.multiselect(
        "Numerical features", remaining_num, default=remaining_num, key="num_feats")
    selected_cat = st.sidebar.multiselect(
        "Categorical features", remaining_cat, default=remaining_cat, key="cat_feats")

    # --- Hierarchy ---
    st.sidebar.header("2. Hierarchy Definition")
    hierarchy_cols = st.sidebar.multiselect(
        "Hierarchy columns (order matters)", selected_cat, key="hierarchy_cols")

    # --- Row Filters ---
    st.sidebar.header("3. Row Filters")
    n_filters = st.sidebar.number_input("Number of filters", min_value=0, max_value=10,
                                         value=0, step=1, key="n_filters")
    row_filters = []
    for i in range(int(n_filters)):
        with st.sidebar.expander(f"Filter {i+1}", expanded=True):
            enabled = st.checkbox("Enabled", value=True, key=f"f_enabled_{i}")
            f_col = st.selectbox("Column", all_cols, key=f"f_col_{i}")
            f_op = st.selectbox("Operator", ["==", "in", ">=", "<=", "between", "bool"], key=f"f_op_{i}")
            f_val_raw = st.text_input("Value (use comma for 'in' / 'between')", key=f"f_val_{i}")
            parsed_val = _parse_filter_value(f_op, f_val_raw, df, f_col)
            if parsed_val is not None or f_op == "bool":
                row_filters.append(RowFilter(column=f_col, operator=f_op,
                                              value=parsed_val, enabled=enabled))

    # --- Sample Size ---
    st.sidebar.header("4. Sample Size Thresholds")
    min_total = st.sidebar.number_input("Min total samples", min_value=1, value=10, key="min_total")
    min_per_class = st.sidebar.number_input("Min samples per class", min_value=1, value=5, key="min_class")
    min_per_group = st.sidebar.number_input("Min samples per group (KW)", min_value=1, value=5, key="min_group")

    # --- Scaling ---
    st.sidebar.header("5. Scaling")
    scaling_enabled = st.sidebar.toggle("Enable scaling", value=False, key="scaling_en")
    scaling_method = "StandardScaler"
    if scaling_enabled:
        scaling_method = st.sidebar.selectbox(
            "Scaler", ["StandardScaler", "RobustScaler", "MinMaxScaler"], key="scaler")

    # --- Correlation ---
    st.sidebar.header("6. Correlation Filtering")
    corr_enabled = st.sidebar.toggle("Enable correlation filtering", value=False, key="corr_en")
    corr_method = "spearman"
    corr_threshold = 0.9
    corr_strategy = "none"
    if corr_enabled:
        corr_method = st.sidebar.selectbox("Method", ["spearman", "pearson"], key="corr_method")
        corr_threshold = st.sidebar.slider("Threshold", 0.0, 1.0, 0.9, 0.01, key="corr_thresh")
        corr_strategy = st.sidebar.radio("Removal strategy", ["none", "pairwise_remove_one"], key="corr_strat")

    # --- VIF ---
    st.sidebar.header("7. VIF Pruning")
    vif_enabled = st.sidebar.toggle("Enable VIF pruning", value=False, key="vif_en")
    vif_threshold = 10.0
    vif_max_iter = 100
    vif_excluded = []
    if vif_enabled:
        vif_threshold = st.sidebar.number_input("VIF threshold", min_value=1.01, value=10.0,
                                                  step=0.5, key="vif_thresh")
        vif_max_iter = st.sidebar.number_input("Max iterations", min_value=1, value=100,
                                                step=1, key="vif_iter")
        vif_excluded = st.sidebar.multiselect("Protected features (never remove)",
                                               selected_num, key="vif_excl")

    # --- Statistical tests ---
    st.sidebar.header("8. Statistical Tests")
    mwu_enabled = st.sidebar.toggle("Mann-Whitney U", value=False, key="mwu_en")
    kw_enabled = st.sidebar.toggle("Kruskal-Wallis", value=False, key="kw_en")
    chi_enabled = st.sidebar.toggle("Chi-Square", value=False, key="chi_en")
    chi_min_freq = 5.0
    if chi_enabled:
        chi_min_freq = st.sidebar.number_input("Min expected frequency", min_value=1.0,
                                                value=5.0, step=0.5, key="chi_freq")
    mi_enabled = st.sidebar.toggle("Mutual Information", value=False, key="mi_en")
    mi_top_n = 10
    if mi_enabled:
        mi_top_n = st.sidebar.number_input("Top N features", min_value=1, value=10,
                                            step=1, key="mi_topn")

    # --- Multiple testing correction ---
    st.sidebar.header("9. Multiple Testing Correction")
    alpha = st.sidebar.number_input("Significance level (α)", min_value=0.001,
                                     max_value=0.5, value=0.05, step=0.005,
                                     format="%.3f", key="alpha")
    mtc_enabled = st.sidebar.toggle("Apply correction", value=False, key="mtc_en")
    mtc_method = "fdr_bh"
    if mtc_enabled:
        mtc_method = st.sidebar.selectbox("Method", ["fdr_bh", "bonferroni"], key="mtc_method")

    # --- PCA ---
    st.sidebar.header("10. PCA")
    pca_enabled = st.sidebar.toggle("Enable PCA", value=False, key="pca_en")
    pca_strategy = "variance"
    pca_n_comp = 2
    pca_var_thresh = 0.90
    if pca_enabled:
        pca_strategy = st.sidebar.radio("Strategy", ["variance", "fixed"], key="pca_strat")
        if pca_strategy == "fixed":
            pca_n_comp = st.sidebar.number_input("n_components", min_value=1, value=2, key="pca_n")
        else:
            pca_var_thresh = st.sidebar.slider("Variance threshold", 0.5, 1.0, 0.90, 0.01, key="pca_var")
        if pca_enabled and not scaling_enabled:
            st.sidebar.error("PCA requires scaling to be enabled.")

    # --- Visualization & Reporting ---
    st.sidebar.header("11. Visualization & Reporting")
    viz_enabled = st.sidebar.toggle("Enable visualizations", value=True, key="viz_en")
    report_enabled = st.sidebar.toggle("Enable reports", value=True, key="rep_en")
    robustness_frac = st.sidebar.slider(
        "Robustness fraction (% nodes significant)", 0.0, 1.0, 1.0, 0.05, key="robust_frac")

    return AnalysisConfig(
        target_column=target_col,
        selected_numerical_features=tuple(selected_num),
        selected_categorical_features=tuple(selected_cat),
        hierarchy_definition=tuple(hierarchy_cols),
        row_filters=tuple(row_filters),
        min_total_samples=int(min_total),
        min_samples_per_class=int(min_per_class),
        min_samples_per_group=int(min_per_group),
        scaling_enabled=scaling_enabled,
        scaling_method=scaling_method,
        correlation_enabled=corr_enabled,
        correlation_method=corr_method,
        correlation_threshold=float(corr_threshold),
        correlation_removal_strategy=corr_strategy,
        vif_enabled=vif_enabled,
        vif_threshold=float(vif_threshold),
        vif_max_iterations=int(vif_max_iter),
        vif_excluded_features=tuple(vif_excluded),
        mann_whitney_enabled=mwu_enabled,
        kruskal_wallis_enabled=kw_enabled,
        chi_square_enabled=chi_enabled,
        chi_square_min_expected_freq=float(chi_min_freq),
        mutual_info_enabled=mi_enabled,
        mutual_info_top_n=int(mi_top_n),
        pca_enabled=pca_enabled,
        pca_strategy=pca_strategy,
        pca_n_components=int(pca_n_comp),
        pca_variance_threshold=float(pca_var_thresh),
        visualization_enabled=viz_enabled,
        reporting_enabled=report_enabled,
        significance_level=float(alpha),
        multiple_testing_correction=mtc_enabled,
        multiple_testing_method=mtc_method,
        robustness_fraction=float(robustness_frac),
    )


def _parse_filter_value(op: str, raw: str, df: pd.DataFrame, col: str):
    if op == "bool":
        return True
    if not raw.strip():
        return None
    if op == "in":
        return [v.strip() for v in raw.split(",")]
    if op == "between":
        parts = [v.strip() for v in raw.split(",")]
        if len(parts) == 2:
            try:
                return (float(parts[0]), float(parts[1]))
            except ValueError:
                return (parts[0], parts[1])
    if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
        try:
            return float(raw.strip())
        except ValueError:
            pass
    return raw.strip()
