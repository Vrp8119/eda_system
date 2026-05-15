from __future__ import annotations
from typing import List, Tuple
import pandas as pd
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler

from core import DataContext, AnalysisConfig, Artifact, BaseModule, ValidationResult


_SCALERS = {
    "StandardScaler": StandardScaler,
    "RobustScaler": RobustScaler,
    "MinMaxScaler": MinMaxScaler,
}


class ScalingModule(BaseModule):
    name = "ScalingModule"
    category = "analysis_modules/preprocessing"
    version = "1.0.0"
    required_inputs = ["df", "numerical_features"]
    optional_inputs = ["scaling_method"]

    def validate(self, context: DataContext, config: AnalysisConfig) -> ValidationResult:
        errors, warnings = [], []
        if config.pca_enabled and not config.scaling_enabled:
            errors.append("PCA is enabled but scaling is disabled. Scaling is mandatory when PCA is active.")
        if config.scaling_enabled and config.scaling_method not in _SCALERS:
            errors.append(f"Unknown scaling method: '{config.scaling_method}'. Choose from {list(_SCALERS)}.")
        return ValidationResult(valid=len(errors) == 0, errors=errors, warnings=warnings)

    def run(self, context: DataContext, config: AnalysisConfig) -> Tuple[DataContext, List[Artifact]]:
        ctx = context.copy()
        artifacts = []

        if not config.scaling_enabled:
            ctx.metadata["scaling_enabled"] = False
            ctx.metadata["selected_scaling_method"] = None
            ctx.metadata["list_of_scaled_features"] = []
            artifacts.append(Artifact(
                type="text", origin_module=self.name,
                hierarchy_path=ctx.hierarchy_path,
                payload="Scaling is disabled. No features were scaled.",
                export_format="txt", title="Scaling Summary",
            ))
            return ctx, artifacts

        features_to_scale = [f for f in ctx.numerical_features if f in ctx.df.columns]
        scaler_cls = _SCALERS[config.scaling_method]
        scaler = scaler_cls()
        ctx.df[features_to_scale] = scaler.fit_transform(ctx.df[features_to_scale])

        ctx.metadata["scaling_enabled"] = True
        ctx.metadata["selected_scaling_method"] = config.scaling_method
        ctx.metadata["list_of_scaled_features"] = features_to_scale

        summary_df = pd.DataFrame([{
            "scaler_used": config.scaling_method,
            "number_of_features_scaled": len(features_to_scale),
            "features_scaled": ", ".join(features_to_scale),
        }])
        artifacts.append(Artifact(
            type="table", origin_module=self.name,
            hierarchy_path=ctx.hierarchy_path,
            payload=summary_df, export_format="csv",
            title="Scaling Summary",
        ))
        return ctx, artifacts
