from __future__ import annotations
from typing import List, Tuple
import pandas as pd
from scipy import stats

from core import DataContext, AnalysisConfig, Artifact, BaseModule, ValidationResult
from utils import apply_correction


class KruskalWallisModule(BaseModule):
    name = "KruskalWallisModule"
    category = "analysis_modules/statistics"
    version = "1.0.0"
    required_inputs = ["df", "numerical_features", "hierarchy_path"]
    optional_inputs = ["significance_level", "multiple_testing_correction"]

    def validate(self, context: DataContext, config: AnalysisConfig) -> ValidationResult:
        return ValidationResult(valid=True)

    def run(self, context: DataContext, config: AnalysisConfig) -> Tuple[DataContext, List[Artifact]]:
        ctx = context.copy()
        artifacts = []

        if not config.kruskal_wallis_enabled:
            return ctx, artifacts

        # Grouping variable: last key in hierarchy_path (current level)
        if not ctx.hierarchy_path:
            artifacts.append(Artifact(
                type="text", origin_module=self.name,
                hierarchy_path=ctx.hierarchy_path,
                payload="WARNING: KruskalWallisModule skipped. No hierarchy grouping variable defined.",
                export_format="txt", title="Kruskal-Wallis Skipped",
            ))
            return ctx, artifacts

        grouping_col = list(ctx.hierarchy_path.keys())[-1]
        if grouping_col not in ctx.df.columns:
            artifacts.append(Artifact(
                type="text", origin_module=self.name,
                hierarchy_path=ctx.hierarchy_path,
                payload=f"WARNING: Grouping column '{grouping_col}' not found in dataframe.",
                export_format="txt", title="Kruskal-Wallis Skipped",
            ))
            return ctx, artifacts

        groups_series = ctx.df[grouping_col]
        group_labels = sorted(groups_series.dropna().unique(), key=str)

        if len(group_labels) < 2:
            artifacts.append(Artifact(
                type="text", origin_module=self.name,
                hierarchy_path=ctx.hierarchy_path,
                payload=f"WARNING: Only {len(group_labels)} group(s) in '{grouping_col}'. Need ≥2.",
                export_format="txt", title="Kruskal-Wallis Skipped",
            ))
            return ctx, artifacts

        group_sizes = {str(g): int((groups_series == g).sum()) for g in group_labels}

        rows = []
        skipped = []
        for feat in ctx.numerical_features:
            if feat not in ctx.df.columns:
                continue
            group_data = [ctx.df.loc[groups_series == g, feat].dropna().values for g in group_labels]
            if any(len(gd) < config.min_samples_per_group for gd in group_data):
                skipped.append({"feature": feat, "reason": "insufficient samples in at least one group"})
                continue
            h_stat, p_val = stats.kruskal(*group_data)
            row = {
                "feature_name": feat,
                "h_statistic": round(h_stat, 4),
                "raw_p_value": round(p_val, 6),
            }
            for g in group_labels:
                row[f"n_{g}"] = int((groups_series == g).sum())
            rows.append(row)

        result_df = pd.DataFrame(rows) if rows else pd.DataFrame()

        if config.multiple_testing_correction and len(rows) > 0:
            raw_ps = result_df["raw_p_value"].tolist()
            corr_ps, flags = apply_correction(raw_ps, config.multiple_testing_method, config.significance_level)
            result_df["corrected_p_value"] = [round(p, 6) for p in corr_ps]
            result_df["significance_flag"] = flags
        elif len(rows) > 0:
            result_df["corrected_p_value"] = None
            result_df["significance_flag"] = result_df["raw_p_value"] <= config.significance_level

        artifacts.append(Artifact(
            type="table", origin_module=self.name,
            hierarchy_path=ctx.hierarchy_path,
            payload=result_df, export_format="csv",
            title="Kruskal-Wallis Results",
        ))

        n_sig_raw = int((result_df["raw_p_value"] <= config.significance_level).sum()) if len(result_df) else 0
        summary_df = pd.DataFrame([{
            "grouping_variable": grouping_col,
            "number_of_groups": len(group_labels),
            "group_sample_sizes": str(group_sizes),
            "features_tested": len(rows),
            "number_significant_raw": n_sig_raw,
            "skipped_feature_count": len(skipped),
            "execution_status": "completed",
        }])
        artifacts.append(Artifact(
            type="table", origin_module=self.name,
            hierarchy_path=ctx.hierarchy_path,
            payload=summary_df, export_format="csv",
            title="Kruskal-Wallis Summary",
        ))

        ctx.metadata["kruskal_wallis_grouping_col"] = grouping_col
        ctx.metadata["kruskal_wallis_n_groups"] = len(group_labels)
        ctx.metadata["kruskal_wallis_n_tested"] = len(rows)
        ctx.metadata["kruskal_wallis_n_skipped"] = len(skipped)

        return ctx, artifacts
