from __future__ import annotations
from typing import List, Tuple
import pandas as pd
import numpy as np

from core import DataContext, AnalysisConfig, Artifact, BaseModule, ValidationResult


class CorrelationFilteringModule(BaseModule):
    name = "CorrelationFilteringModule"
    category = "analysis_modules/feature_engineering"
    version = "1.0.0"
    required_inputs = ["df", "numerical_features"]
    optional_inputs = ["correlation_method", "correlation_threshold", "correlation_removal_strategy"]

    def validate(self, context: DataContext, config: AnalysisConfig) -> ValidationResult:
        errors = []
        if config.correlation_method not in ("pearson", "spearman"):
            errors.append(f"Unknown correlation method: '{config.correlation_method}'.")
        if not (0.0 < config.correlation_threshold <= 1.0):
            errors.append("correlation_threshold must be in (0, 1].")
        return ValidationResult(valid=len(errors) == 0, errors=errors)

    def run(self, context: DataContext, config: AnalysisConfig) -> Tuple[DataContext, List[Artifact]]:
        ctx = context.copy()
        artifacts = []

        if not config.correlation_enabled:
            ctx.metadata["correlation_enabled"] = False
            return ctx, artifacts

        features = [f for f in ctx.numerical_features if f in ctx.df.columns]
        if len(features) < 2:
            ctx.metadata["correlation_enabled"] = True
            ctx.metadata["all_high_correlation_pairs"] = []
            ctx.metadata["removed_features"] = []
            return ctx, artifacts

        corr_matrix = ctx.df[features].corr(method=config.correlation_method)

        high_pairs = []
        for i in range(len(features)):
            for j in range(i + 1, len(features)):
                val = corr_matrix.iloc[i, j]
                if abs(val) > config.correlation_threshold:
                    high_pairs.append((features[i], features[j], val))

        removed = set()
        removal_explanations = []

        if config.correlation_removal_strategy == "pairwise_remove_one":
            avg_corr = corr_matrix.abs().mean()
            variances = ctx.df[features].var()
            for f1, f2, val in high_pairs:
                if f1 in removed or f2 in removed:
                    continue
                avg1, avg2 = avg_corr.get(f1, 0), avg_corr.get(f2, 0)
                if avg1 > avg2:
                    to_remove, reason = f1, "higher average correlation"
                elif avg2 > avg1:
                    to_remove, reason = f2, "higher average correlation"
                elif variances.get(f1, 0) < variances.get(f2, 0):
                    to_remove, reason = f1, "lower variance"
                elif variances.get(f2, 0) < variances.get(f1, 0):
                    to_remove, reason = f2, "lower variance"
                else:
                    to_remove, reason = sorted([f1, f2])[0], "alphabetical tie-breaker"
                removed.add(to_remove)
                removal_explanations.append({"feature": to_remove, "reason": reason,
                                              "correlated_with": f2 if to_remove == f1 else f1})

        rows = []
        for f1, f2, val in high_pairs:
            action = "removed" if (f1 in removed or f2 in removed) else "kept"
            rows.append({"feature_1": f1, "feature_2": f2,
                         "correlation_value": round(val, 4),
                         "threshold": config.correlation_threshold,
                         "action_taken": action})

        summary_df = pd.DataFrame(rows) if rows else pd.DataFrame(
            columns=["feature_1", "feature_2", "correlation_value", "threshold", "action_taken"])
        artifacts.append(Artifact(
            type="table", origin_module=self.name,
            hierarchy_path=ctx.hierarchy_path,
            payload=summary_df, export_format="csv",
            title="Correlation Pairs",
        ))

        if removal_explanations:
            rem_df = pd.DataFrame(removal_explanations)
            artifacts.append(Artifact(
                type="table", origin_module=self.name,
                hierarchy_path=ctx.hierarchy_path,
                payload=rem_df, export_format="csv",
                title="Feature Removal Summary (Correlation)",
            ))

        ctx.numerical_features = [f for f in ctx.numerical_features if f not in removed]
        ctx.metadata["correlation_enabled"] = True
        ctx.metadata["correlation_method"] = config.correlation_method
        ctx.metadata["threshold_used"] = config.correlation_threshold
        ctx.metadata["all_high_correlation_pairs"] = [(f1, f2, round(v, 4)) for f1, f2, v in high_pairs]
        ctx.metadata["removed_features"] = list(removed)
        ctx.metadata["removal_strategy_explanation"] = removal_explanations

        return ctx, artifacts
