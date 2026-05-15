from __future__ import annotations
from typing import List, Tuple
import pandas as pd
import numpy as np
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

from core import DataContext, AnalysisConfig, Artifact, BaseModule, ValidationResult


class MutualInformationModule(BaseModule):
    name = "MutualInformationModule"
    category = "analysis_modules/statistics"
    version = "1.0.0"
    required_inputs = ["df", "target", "numerical_features", "categorical_features"]
    optional_inputs = ["mutual_info_top_n", "mutual_info_random_state"]

    def validate(self, context: DataContext, config: AnalysisConfig) -> ValidationResult:
        errors = []
        if context.target not in context.df.columns:
            errors.append(f"Target '{context.target}' not found.")
        return ValidationResult(valid=len(errors) == 0, errors=errors)

    def run(self, context: DataContext, config: AnalysisConfig) -> Tuple[DataContext, List[Artifact]]:
        ctx = context.copy()
        artifacts = []

        if not config.mutual_info_enabled:
            return ctx, artifacts

        target_series = ctx.df[ctx.target].dropna()
        is_classification = (target_series.dtype == object or str(target_series.dtype) == "category"
                              or target_series.nunique() <= 20)

        all_features = list(ctx.numerical_features) + list(ctx.categorical_features)
        all_features = [f for f in all_features if f in ctx.df.columns and f != ctx.target]

        if not all_features:
            artifacts.append(Artifact(
                type="text", origin_module=self.name,
                hierarchy_path=ctx.hierarchy_path,
                payload="WARNING: No eligible features for Mutual Information computation.",
                export_format="txt", title="MI Skipped",
            ))
            return ctx, artifacts

        # Encode categoricals as integers for MI computation
        df_enc = ctx.df[all_features + [ctx.target]].copy()
        discrete_mask = []
        for feat in all_features:
            if feat in ctx.categorical_features:
                df_enc[feat] = df_enc[feat].astype("category").cat.codes
                discrete_mask.append(True)
            else:
                discrete_mask.append(False)

        valid_idx = df_enc.dropna().index
        X = df_enc.loc[valid_idx, all_features].values
        y_raw = df_enc.loc[valid_idx, ctx.target]
        if is_classification:
            y = y_raw.astype("category").cat.codes.values
            mi_fn = mutual_info_classif
        else:
            y = y_raw.values.astype(float)
            mi_fn = mutual_info_regression

        mi_scores = mi_fn(X, y, discrete_features=discrete_mask,
                          random_state=config.mutual_info_random_state)

        rows = []
        for i, feat in enumerate(all_features):
            feat_type = "categorical" if feat in ctx.categorical_features else "numerical"
            rows.append({
                "feature_name": feat,
                "mutual_information_score": round(float(mi_scores[i]), 6),
                "feature_type": feat_type,
                "target_type": "classification" if is_classification else "regression",
            })

        rows.sort(key=lambda r: -r["mutual_information_score"])
        for rank, row in enumerate(rows, start=1):
            row["rank"] = rank

        result_df = pd.DataFrame(rows)
        artifacts.append(Artifact(
            type="table", origin_module=self.name,
            hierarchy_path=ctx.hierarchy_path,
            payload=result_df, export_format="csv",
            title="Mutual Information Scores",
        ))

        top_n = config.mutual_info_top_n
        top_df = result_df.head(top_n)
        summary_df = pd.DataFrame([{
            "top_n": top_n,
            "top_features": ", ".join(top_df["feature_name"].tolist()),
            "features_evaluated": len(rows),
            "execution_status": "completed",
        }])
        artifacts.append(Artifact(
            type="table", origin_module=self.name,
            hierarchy_path=ctx.hierarchy_path,
            payload=summary_df, export_format="csv",
            title="MI Feature Importance Summary",
        ))

        ctx.metadata["mi_n_evaluated"] = len(rows)
        ctx.metadata["mi_top_features"] = [r["feature_name"] for r in rows[:top_n]]

        return ctx, artifacts
