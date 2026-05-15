from __future__ import annotations
from typing import List, Tuple
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA

from core import DataContext, AnalysisConfig, Artifact, BaseModule, ValidationResult


class PCAModule(BaseModule):
    name = "PCAModule"
    category = "analysis_modules/dimensionality_reduction"
    version = "1.0.0"
    required_inputs = ["df", "numerical_features", "metadata.scaling_enabled"]
    optional_inputs = ["pca_strategy", "pca_n_components", "pca_variance_threshold"]

    def validate(self, context: DataContext, config: AnalysisConfig) -> ValidationResult:
        errors = []
        if not config.pca_enabled:
            return ValidationResult(valid=True)
        if not context.metadata.get("scaling_enabled", False):
            errors.append("PCA requires scaling to be applied first. "
                          "scaling_enabled is False or missing in metadata.")
        if len(context.numerical_features) < 2:
            errors.append("PCA requires at least 2 numerical features.")
        return ValidationResult(valid=len(errors) == 0, errors=errors)

    def run(self, context: DataContext, config: AnalysisConfig) -> Tuple[DataContext, List[Artifact]]:
        ctx = context.copy()
        artifacts = []

        if not config.pca_enabled:
            return ctx, artifacts

        features = [f for f in ctx.numerical_features if f in ctx.df.columns]
        X = ctx.df[features].dropna()
        n_features = len(features)

        if config.pca_strategy == "fixed":
            n_components = min(config.pca_n_components, n_features)
        else:
            # variance threshold: determine n_components needed
            pca_full = PCA(n_components=n_features)
            pca_full.fit(X)
            cumvar = np.cumsum(pca_full.explained_variance_ratio_)
            n_components = int(np.searchsorted(cumvar, config.pca_variance_threshold) + 1)
            n_components = min(n_components, n_features)

        pca = PCA(n_components=n_components)
        scores = pca.fit_transform(X)

        pc_cols = [f"PC{i+1}" for i in range(n_components)]

        # Explained variance table
        ev_df = pd.DataFrame({
            "component": pc_cols,
            "explained_variance_ratio": [round(v, 6) for v in pca.explained_variance_ratio_],
            "cumulative_explained_variance": [round(v, 6) for v in np.cumsum(pca.explained_variance_ratio_)],
        })
        artifacts.append(Artifact(
            type="table", origin_module=self.name,
            hierarchy_path=ctx.hierarchy_path,
            payload=ev_df, export_format="csv",
            title="PCA Explained Variance",
        ))

        # Loadings table
        loadings_df = pd.DataFrame(pca.components_.T, index=features, columns=pc_cols).reset_index()
        loadings_df.rename(columns={"index": "feature_name"}, inplace=True)
        artifacts.append(Artifact(
            type="table", origin_module=self.name,
            hierarchy_path=ctx.hierarchy_path,
            payload=loadings_df, export_format="csv",
            title="PCA Loadings",
        ))

        # Scores table (stored separately, not merged into df)
        scores_df = pd.DataFrame(scores, columns=pc_cols, index=X.index)
        artifacts.append(Artifact(
            type="table", origin_module=self.name,
            hierarchy_path=ctx.hierarchy_path,
            payload=scores_df, export_format="csv",
            title="PCA Scores",
        ))

        summary_df = pd.DataFrame([{
            "n_components_retained": n_components,
            "total_variance_explained": round(float(np.sum(pca.explained_variance_ratio_)), 4),
            "strategy": config.pca_strategy,
            "scaling_method_verified": ctx.metadata.get("selected_scaling_method", "unknown"),
            "execution_status": "completed",
        }])
        artifacts.append(Artifact(
            type="table", origin_module=self.name,
            hierarchy_path=ctx.hierarchy_path,
            payload=summary_df, export_format="csv",
            title="PCA Summary",
        ))

        ctx.metadata["pca_enabled"] = True
        ctx.metadata["pca_n_components"] = n_components
        ctx.metadata["pca_explained_variance_ratio"] = pca.explained_variance_ratio_.tolist()
        ctx.metadata["pca_cumulative_variance"] = np.cumsum(pca.explained_variance_ratio_).tolist()
        ctx.metadata["pca_scores_index"] = X.index.tolist()
        # Store scores in metadata so visualization module can access them
        ctx.metadata["pca_scores"] = scores_df
        ctx.metadata["pca_loadings"] = loadings_df
        ctx.metadata["pca_ev_df"] = ev_df

        return ctx, artifacts
