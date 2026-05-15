from __future__ import annotations
from typing import List, Tuple
import pandas as pd
import numpy as np
from statsmodels.stats.outliers_influence import variance_inflation_factor

from core import DataContext, AnalysisConfig, Artifact, BaseModule, ValidationResult


class VIFPruningModule(BaseModule):
    name = "VIFPruningModule"
    category = "analysis_modules/feature_engineering"
    version = "1.0.0"
    required_inputs = ["df", "numerical_features"]
    optional_inputs = ["vif_threshold", "vif_max_iterations", "vif_excluded_features"]

    def validate(self, context: DataContext, config: AnalysisConfig) -> ValidationResult:
        errors = []
        if config.vif_threshold <= 1:
            errors.append("vif_threshold must be > 1.")
        return ValidationResult(valid=len(errors) == 0, errors=errors)

    def _compute_vif(self, df: pd.DataFrame, features: List[str]) -> dict:
        sub = df[features].dropna()
        vifs = {}
        for i, col in enumerate(features):
            try:
                vifs[col] = variance_inflation_factor(sub.values, i)
            except Exception:
                vifs[col] = float("inf")
        return vifs

    def run(self, context: DataContext, config: AnalysisConfig) -> Tuple[DataContext, List[Artifact]]:
        ctx = context.copy()
        artifacts = []

        if not config.vif_enabled:
            ctx.metadata["vif_enabled"] = False
            return ctx, artifacts

        protected = set(config.vif_excluded_features)
        active = [f for f in ctx.numerical_features if f in ctx.df.columns]
        initial_count = len(active)
        pruning_history = []
        stopping_reason = "all VIF below threshold"

        for iteration in range(config.vif_max_iterations):
            eligible = [f for f in active if f not in protected]
            if len(eligible) < 2:
                stopping_reason = "fewer than 2 eligible features"
                break
            vifs = self._compute_vif(ctx.df, active)
            eligible_vifs = {f: vifs[f] for f in eligible}
            max_vif = max(eligible_vifs.values())
            if max_vif <= config.vif_threshold:
                break
            # Deterministic: highest VIF; tie-break alphabetically
            to_remove = sorted(eligible_vifs.keys(),
                                key=lambda f: (-eligible_vifs[f], f))[0]
            pruning_history.append({
                "iteration": iteration + 1,
                "feature_removed": to_remove,
                "vif_at_removal": round(vifs[to_remove], 4),
            })
            active.remove(to_remove)
        else:
            stopping_reason = "max iterations reached"

        final_vifs = self._compute_vif(ctx.df, active) if len(active) >= 2 else {}
        rows = []
        original_set = set(ctx.numerical_features)
        removed_set = original_set - set(active)
        for f in ctx.numerical_features:
            if f in final_vifs:
                rows.append({"feature_name": f, "final_vif_value": round(final_vifs[f], 4),
                              "status": "retained", "iteration_removed": None})
            elif f in removed_set:
                hist_entry = next((h for h in pruning_history if h["feature_removed"] == f), None)
                rows.append({"feature_name": f, "final_vif_value": None,
                              "status": "removed",
                              "iteration_removed": hist_entry["iteration"] if hist_entry else None})

        vif_df = pd.DataFrame(rows) if rows else pd.DataFrame(
            columns=["feature_name", "final_vif_value", "status", "iteration_removed"])
        artifacts.append(Artifact(
            type="table", origin_module=self.name,
            hierarchy_path=ctx.hierarchy_path,
            payload=vif_df, export_format="csv", title="VIF Table",
        ))

        summary_df = pd.DataFrame([{
            "total_features_removed": len(removed_set),
            "final_feature_list": ", ".join(active),
            "stopping_reason": stopping_reason,
        }])
        artifacts.append(Artifact(
            type="table", origin_module=self.name,
            hierarchy_path=ctx.hierarchy_path,
            payload=summary_df, export_format="csv", title="VIF Pruning Summary",
        ))

        ctx.numerical_features = [f for f in ctx.numerical_features if f in active]
        ctx.metadata["vif_enabled"] = True
        ctx.metadata["vif_threshold"] = config.vif_threshold
        ctx.metadata["initial_number_of_numerical_features"] = initial_count
        ctx.metadata["final_number_of_numerical_features"] = len(active)
        ctx.metadata["full_pruning_history"] = pruning_history
        ctx.metadata["retained_features"] = active
        ctx.metadata["excluded_or_protected_features"] = list(protected)
        ctx.metadata["stopping_reason"] = stopping_reason

        return ctx, artifacts
