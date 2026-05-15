from __future__ import annotations
from typing import List, Tuple
import pandas as pd
import numpy as np

from core import DataContext, AnalysisConfig, Artifact, BaseModule, ValidationResult


class HierarchySummaryModule(BaseModule):
    name = "HierarchySummaryModule"
    category = "analysis_modules/reporting"
    version = "1.0.0"
    required_inputs = ["execution_log"]
    optional_inputs = []

    def validate(self, context: DataContext, config: AnalysisConfig) -> ValidationResult:
        return ValidationResult(valid=True)

    def run(self, context: DataContext, config: AnalysisConfig) -> Tuple[DataContext, List[Artifact]]:
        return context.copy(), []

    def run_from_log(self, execution_log: List[dict], config: AnalysisConfig,
                     hierarchy_path: dict) -> List[Artifact]:
        if not execution_log:
            return []
        df = pd.DataFrame([{
            "hierarchy_path": e["hierarchy_path"],
            "n_samples": e["n_samples"],
            "status": e["status"],
            "modules_run": ", ".join(e.get("modules_run", [])),
            "modules_failed": len(e.get("modules_failed", [])),
            "skip_reason": e.get("skip_reason", ""),
        } for e in execution_log])
        return [Artifact(
            type="table", origin_module=self.name,
            hierarchy_path=hierarchy_path,
            payload=df, export_format="csv",
            title="Hierarchy Execution Summary",
        )]


class RobustFeatureSummaryModule(BaseModule):
    name = "RobustFeatureSummaryModule"
    category = "analysis_modules/reporting"
    version = "1.0.0"
    required_inputs = ["all_artifacts"]
    optional_inputs = []

    def validate(self, context: DataContext, config: AnalysisConfig) -> ValidationResult:
        return ValidationResult(valid=True)

    def run(self, context: DataContext, config: AnalysisConfig) -> Tuple[DataContext, List[Artifact]]:
        return context.copy(), []

    def run_from_artifacts(self, all_artifacts: List[Artifact], config: AnalysisConfig,
                           hierarchy_path: dict) -> List[Artifact]:
        stat_tables = [a for a in all_artifacts
                       if a.type == "table"
                       and a.origin_module in ("MannWhitneyUModule", "KruskalWallisModule", "ChiSquareTestModule")
                       and isinstance(a.payload, pd.DataFrame)
                       and "feature_name" in (a.payload.columns if hasattr(a.payload, "columns") else [])
                       and "significance_flag" in (a.payload.columns if hasattr(a.payload, "columns") else [])]

        if not stat_tables:
            return []

        feature_stats: dict = {}
        for art in stat_tables:
            df = art.payload
            for _, row in df.iterrows():
                feat = row["feature_name"]
                if feat not in feature_stats:
                    feature_stats[feat] = {"n_nodes_tested": 0, "n_nodes_significant": 0, "supporting_modules": set()}
                feature_stats[feat]["n_nodes_tested"] += 1
                if row.get("significance_flag", False):
                    feature_stats[feat]["n_nodes_significant"] += 1
                feature_stats[feat]["supporting_modules"].add(art.origin_module)

        rows = []
        for feat, stats in feature_stats.items():
            ratio = stats["n_nodes_significant"] / max(stats["n_nodes_tested"], 1)
            rows.append({
                "feature_name": feat,
                "n_nodes_tested": stats["n_nodes_tested"],
                "n_nodes_significant": stats["n_nodes_significant"],
                "robustness_flag": ratio >= config.robustness_fraction,
                "supporting_modules": ", ".join(sorted(stats["supporting_modules"])),
            })

        rows.sort(key=lambda r: (-r["n_nodes_significant"], r["feature_name"]))
        df = pd.DataFrame(rows)
        return [Artifact(
            type="table", origin_module=self.name,
            hierarchy_path=hierarchy_path,
            payload=df, export_format="csv",
            title="Robust Feature Summary",
            description=f"Robustness criterion: significant in ≥{config.robustness_fraction*100:.0f}% of nodes",
        )]


class StatisticalResultsSummaryModule(BaseModule):
    name = "StatisticalResultsSummaryModule"
    category = "analysis_modules/reporting"
    version = "1.0.0"
    required_inputs = ["all_artifacts"]
    optional_inputs = []

    def validate(self, context: DataContext, config: AnalysisConfig) -> ValidationResult:
        return ValidationResult(valid=True)

    def run(self, context: DataContext, config: AnalysisConfig) -> Tuple[DataContext, List[Artifact]]:
        return context.copy(), []

    def run_from_artifacts(self, all_artifacts: List[Artifact], config: AnalysisConfig,
                           hierarchy_path: dict) -> List[Artifact]:
        stat_modules = ("MannWhitneyUModule", "KruskalWallisModule", "ChiSquareTestModule", "MutualInformationModule")
        rows = []
        for art in all_artifacts:
            if art.type != "table" or art.origin_module not in stat_modules:
                continue
            if not isinstance(art.payload, pd.DataFrame) or art.payload.empty:
                continue
            df = art.payload
            path_label = "_".join(f"{k}={v}" for k, v in art.hierarchy_path.items()) or "root"
            n_tested = len(df)
            n_sig = int(df["significance_flag"].sum()) if "significance_flag" in df.columns else "N/A"
            rows.append({
                "hierarchy_path": path_label,
                "module": art.origin_module,
                "artifact": art.title,
                "features_tested": n_tested,
                "features_significant": n_sig,
            })

        if not rows:
            return []
        result_df = pd.DataFrame(rows)
        return [Artifact(
            type="table", origin_module=self.name,
            hierarchy_path=hierarchy_path,
            payload=result_df, export_format="csv",
            title="Statistical Results Summary",
        )]


class NarrativeReportModule(BaseModule):
    name = "NarrativeReportModule"
    category = "analysis_modules/reporting"
    version = "1.0.0"
    required_inputs = ["all_artifacts", "execution_log"]
    optional_inputs = []

    def validate(self, context: DataContext, config: AnalysisConfig) -> ValidationResult:
        return ValidationResult(valid=True)

    def run(self, context: DataContext, config: AnalysisConfig) -> Tuple[DataContext, List[Artifact]]:
        return context.copy(), []

    def run_from_artifacts(self, all_artifacts: List[Artifact], execution_log: List[dict],
                           config: AnalysisConfig, source_context: DataContext,
                           hierarchy_path: dict) -> List[Artifact]:
        lines = []
        lines.append("# EDA Analysis Narrative Report\n")

        # Dataset overview
        lines.append("## Dataset Overview")
        rows_after = source_context.metadata.get("rows_after_filtering",
                                                  source_context.metadata.get("rows_before_filtering", "N/A"))
        rows_before = source_context.metadata.get("rows_before_filtering", "N/A")
        lines.append(f"- Rows before filtering: **{rows_before}**")
        lines.append(f"- Rows after filtering: **{rows_after}**")
        lines.append(f"- Target column: **{source_context.target}**")
        lines.append(f"- Numerical features selected: **{len(source_context.numerical_features)}**")
        lines.append(f"- Categorical features selected: **{len(source_context.categorical_features)}**")
        lines.append(f"- Hierarchy levels: **{', '.join(config.hierarchy_definition) if config.hierarchy_definition else 'None (flat analysis)'}**\n")

        # Hierarchy structure
        lines.append("## Hierarchy Execution")
        executed = [e for e in execution_log if e.get("status") == "executed"]
        skipped = [e for e in execution_log if e.get("status") == "skipped"]
        lines.append(f"- Nodes executed: **{len(executed)}**")
        lines.append(f"- Nodes skipped (insufficient data): **{len(skipped)}**")
        if skipped:
            lines.append("  - Skipped nodes: " + ", ".join(e["hierarchy_path"] for e in skipped))
        lines.append("")

        # Preprocessing
        lines.append("## Preprocessing")
        scaling_method = source_context.metadata.get("selected_scaling_method")
        if scaling_method:
            n_scaled = len(source_context.metadata.get("list_of_scaled_features", []))
            lines.append(f"- Scaling applied: **{scaling_method}** on {n_scaled} features.")
        else:
            lines.append("- Scaling: not applied.")

        corr_removed = source_context.metadata.get("removed_features", [])
        if corr_removed:
            lines.append(f"- Correlation filtering removed **{len(corr_removed)}** feature(s): {', '.join(corr_removed)}.")

        vif_history = source_context.metadata.get("full_pruning_history", [])
        if vif_history:
            lines.append(f"- VIF pruning removed **{len(vif_history)}** feature(s) over {len(vif_history)} iterations.")
        lines.append("")

        # Statistical findings
        lines.append("## Key Statistical Findings")
        stat_arts = [a for a in all_artifacts
                     if a.type == "table"
                     and a.origin_module in ("MannWhitneyUModule", "KruskalWallisModule",
                                             "ChiSquareTestModule", "MutualInformationModule")
                     and isinstance(a.payload, pd.DataFrame)]

        if not stat_arts:
            lines.append("No statistical test results found.\n")
        else:
            for art in stat_arts:
                df = art.payload
                path_label = "_".join(f"{k}={v}" for k, v in art.hierarchy_path.items()) or "root"
                if "significance_flag" in df.columns and not df.empty:
                    n_sig = int(df["significance_flag"].sum())
                    n_total = len(df)
                    lines.append(f"- **{art.origin_module}** [{path_label}]: "
                                  f"{n_sig}/{n_total} features significant at α={config.significance_level}.")
            lines.append("")

        # PCA
        if source_context.metadata.get("pca_enabled"):
            n_comp = source_context.metadata.get("pca_n_components", "?")
            cum_var = source_context.metadata.get("pca_cumulative_variance", [])
            total_var = round(cum_var[-1] * 100, 1) if cum_var else "?"
            lines.append("## Dimensionality Reduction (PCA)")
            lines.append(f"- PCA retained **{n_comp}** components explaining **{total_var}%** of variance.")
            lines.append("")

        # Limitations
        lines.append("## Limitations & Notes")
        lines.append("- This report is descriptive. No causal relationships are implied.")
        lines.append("- All results are conditional on the applied row filters and feature selection.")
        if skipped:
            lines.append(f"- {len(skipped)} hierarchy node(s) were skipped due to insufficient sample sizes.")
        lines.append("- Raw p-values are reported alongside corrected values where applicable.")

        narrative = "\n".join(lines)
        return [Artifact(
            type="text", origin_module=self.name,
            hierarchy_path=hierarchy_path,
            payload=narrative, export_format="txt",
            title="Narrative Report",
        )]
