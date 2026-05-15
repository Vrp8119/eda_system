from __future__ import annotations
from typing import List, Tuple
import io
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from core import DataContext, AnalysisConfig, Artifact, BaseModule, ValidationResult


def _fig_to_bytes(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=100)
    plt.close(fig)
    buf.seek(0)
    return buf.read()


class DistributionPlotsModule(BaseModule):
    name = "DistributionPlotsModule"
    category = "analysis_modules/visualization"
    version = "1.0.0"
    required_inputs = ["df", "target", "numerical_features"]
    optional_inputs = []

    def validate(self, context: DataContext, config: AnalysisConfig) -> ValidationResult:
        return ValidationResult(valid=True)

    def run(self, context: DataContext, config: AnalysisConfig) -> Tuple[DataContext, List[Artifact]]:
        ctx = context.copy()
        artifacts = []

        if not config.visualization_enabled:
            return ctx, artifacts

        features = [f for f in ctx.numerical_features if f in ctx.df.columns]
        if not features:
            return ctx, artifacts

        target_series = ctx.df[ctx.target] if ctx.target in ctx.df.columns else None
        is_cat_target = (target_series is not None and
                         (target_series.dtype == object or target_series.nunique() <= 20))

        for feat in features:
            fig, axes = plt.subplots(1, 3, figsize=(14, 4))
            path_label = "_".join(f"{k}={v}" for k, v in ctx.hierarchy_path.items()) or "root"
            fig.suptitle(f"{feat} | {path_label}", fontsize=11)

            # Histogram
            if is_cat_target:
                for cls in target_series.dropna().unique():
                    mask = target_series == cls
                    axes[0].hist(ctx.df.loc[mask, feat].dropna(), alpha=0.6, label=str(cls), bins=20)
                axes[0].legend(fontsize=7)
            else:
                axes[0].hist(ctx.df[feat].dropna(), bins=20)
            axes[0].set_title("Histogram")
            axes[0].set_xlabel(feat)

            # Boxplot
            if is_cat_target:
                data = [ctx.df.loc[target_series == cls, feat].dropna().values
                        for cls in sorted(target_series.dropna().unique(), key=str)]
                axes[1].boxplot(data, labels=[str(c) for c in sorted(target_series.dropna().unique(), key=str)])
            else:
                axes[1].boxplot(ctx.df[feat].dropna().values)
            axes[1].set_title("Boxplot")

            # Violin
            try:
                if is_cat_target and ctx.df[feat].nunique() > 1:
                    plot_df = ctx.df[[feat, ctx.target]].dropna()
                    sns.violinplot(data=plot_df, x=ctx.target, y=feat, ax=axes[2], cut=0)
                else:
                    axes[2].violinplot(ctx.df[feat].dropna().values)
            except Exception:
                axes[2].text(0.5, 0.5, "Violin N/A", ha="center", va="center", transform=axes[2].transAxes)
            axes[2].set_title("Violin")

            plt.tight_layout()
            artifacts.append(Artifact(
                type="plot", origin_module=self.name,
                hierarchy_path=ctx.hierarchy_path,
                payload=_fig_to_bytes(fig),
                export_format="png",
                title=f"Distribution: {feat}",
                metadata={"feature": feat, "hierarchy_path": ctx.hierarchy_path},
            ))

        return ctx, artifacts


class BivariatePlotsModule(BaseModule):
    name = "BivariatePlotsModule"
    category = "analysis_modules/visualization"
    version = "1.0.0"
    required_inputs = ["df", "target", "numerical_features"]
    optional_inputs = []

    def validate(self, context: DataContext, config: AnalysisConfig) -> ValidationResult:
        return ValidationResult(valid=True)

    def run(self, context: DataContext, config: AnalysisConfig) -> Tuple[DataContext, List[Artifact]]:
        ctx = context.copy()
        artifacts = []

        if not config.visualization_enabled:
            return ctx, artifacts

        features = [f for f in ctx.numerical_features if f in ctx.df.columns]
        if len(features) < 2:
            return ctx, artifacts

        # Limit to top-10 MI features if MI metadata available, else first 5
        mi_top = ctx.metadata.get("mi_top_features", features[:5])
        plot_features = [f for f in mi_top if f in features][:5] or features[:5]

        target_series = ctx.df[ctx.target] if ctx.target in ctx.df.columns else None
        is_cat_target = (target_series is not None and
                         (target_series.dtype == object or target_series.nunique() <= 20))

        pairs = [(plot_features[i], plot_features[j])
                 for i in range(len(plot_features)) for j in range(i + 1, len(plot_features))]

        for f1, f2 in pairs:
            fig, ax = plt.subplots(figsize=(5, 4))
            path_label = "_".join(f"{k}={v}" for k, v in ctx.hierarchy_path.items()) or "root"
            if is_cat_target:
                for cls in sorted(target_series.dropna().unique(), key=str):
                    mask = target_series == cls
                    ax.scatter(ctx.df.loc[mask, f1], ctx.df.loc[mask, f2],
                               alpha=0.5, label=str(cls), s=15)
                ax.legend(fontsize=7)
            else:
                ax.scatter(ctx.df[f1], ctx.df[f2], alpha=0.5, s=15)
            ax.set_xlabel(f1)
            ax.set_ylabel(f2)
            ax.set_title(f"{f1} vs {f2} | {path_label}")
            plt.tight_layout()
            artifacts.append(Artifact(
                type="plot", origin_module=self.name,
                hierarchy_path=ctx.hierarchy_path,
                payload=_fig_to_bytes(fig),
                export_format="png",
                title=f"Bivariate: {f1} vs {f2}",
                metadata={"feature_x": f1, "feature_y": f2},
            ))

        return ctx, artifacts


class PCAVizModule(BaseModule):
    name = "PCAVizModule"
    category = "analysis_modules/visualization"
    version = "1.0.0"
    required_inputs = ["metadata.pca_ev_df", "metadata.pca_scores", "metadata.pca_loadings"]
    optional_inputs = []

    def validate(self, context: DataContext, config: AnalysisConfig) -> ValidationResult:
        errors = []
        if config.pca_enabled and "pca_ev_df" not in context.metadata:
            errors.append("PCA artifacts missing. PCAModule must run before PCAVizModule.")
        return ValidationResult(valid=len(errors) == 0, errors=errors)

    def run(self, context: DataContext, config: AnalysisConfig) -> Tuple[DataContext, List[Artifact]]:
        ctx = context.copy()
        artifacts = []

        if not config.pca_enabled or "pca_ev_df" not in ctx.metadata:
            return ctx, artifacts

        ev_df = ctx.metadata["pca_ev_df"]
        scores_df = ctx.metadata["pca_scores"]
        loadings_df = ctx.metadata["pca_loadings"]

        # Elbow / scree plot
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(ev_df["component"], ev_df["explained_variance_ratio"], alpha=0.7, label="Individual")
        ax.plot(ev_df["component"], ev_df["cumulative_explained_variance"],
                "o-", color="red", label="Cumulative")
        ax.axhline(0.9, color="gray", linestyle="--", linewidth=0.8, label="90% line")
        ax.set_xlabel("Component")
        ax.set_ylabel("Explained Variance Ratio")
        ax.set_title("PCA Explained Variance (Elbow Plot)")
        ax.legend()
        plt.tight_layout()
        artifacts.append(Artifact(
            type="plot", origin_module=self.name,
            hierarchy_path=ctx.hierarchy_path,
            payload=_fig_to_bytes(fig),
            export_format="png", title="PCA Elbow Plot",
        ))

        # Biplot (PC1 vs PC2)
        if scores_df.shape[1] >= 2 and ctx.target in ctx.df.columns:
            fig, ax = plt.subplots(figsize=(7, 6))
            target_series = ctx.df.loc[scores_df.index, ctx.target] if ctx.target in ctx.df.columns else None
            is_cat = (target_series is not None and
                      (target_series.dtype == object or target_series.nunique() <= 20))
            if is_cat:
                for cls in sorted(target_series.dropna().unique(), key=str):
                    mask = target_series == cls
                    ax.scatter(scores_df.loc[mask, "PC1"], scores_df.loc[mask, "PC2"],
                               alpha=0.5, label=str(cls), s=15)
                ax.legend(fontsize=7)
            else:
                ax.scatter(scores_df["PC1"], scores_df["PC2"], alpha=0.5, s=15)

            # Loadings arrows (scale to score range)
            scale = min(scores_df["PC1"].std(), scores_df["PC2"].std()) * 2
            feat_col = loadings_df.columns[0]  # feature_name column
            for _, row in loadings_df.iterrows():
                ax.annotate("", xy=(row["PC1"] * scale, row["PC2"] * scale),
                            xytext=(0, 0),
                            arrowprops=dict(arrowstyle="->", color="red", lw=0.8))
                ax.text(row["PC1"] * scale * 1.1, row["PC2"] * scale * 1.1,
                        row[feat_col], fontsize=6, color="red")
            ax.set_xlabel("PC1")
            ax.set_ylabel("PC2")
            ax.set_title("PCA Biplot")
            plt.tight_layout()
            artifacts.append(Artifact(
                type="plot", origin_module=self.name,
                hierarchy_path=ctx.hierarchy_path,
                payload=_fig_to_bytes(fig),
                export_format="png", title="PCA Biplot",
            ))

        return ctx, artifacts


class HeatmapModule(BaseModule):
    name = "HeatmapModule"
    category = "analysis_modules/visualization"
    version = "1.0.0"
    required_inputs = ["artifacts_from_nodes"]
    optional_inputs = []

    def validate(self, context: DataContext, config: AnalysisConfig) -> ValidationResult:
        return ValidationResult(valid=True)

    def run(self, context: DataContext, config: AnalysisConfig) -> Tuple[DataContext, List[Artifact]]:
        return context.copy(), []

    def run_cross_node(self, nodes: List[DataContext], all_artifacts: List[Artifact],
                       config: AnalysisConfig) -> List[Artifact]:
        """Build feature × group significance heatmap from MWU/KW artifacts across nodes."""
        artifacts = []

        stat_tables = [a for a in all_artifacts
                       if a.type == "table"
                       and a.origin_module in ("MannWhitneyUModule", "KruskalWallisModule")
                       and isinstance(a.payload, pd.DataFrame)
                       and "feature_name" in (a.payload.columns if hasattr(a.payload, "columns") else [])]

        if not stat_tables:
            return artifacts

        rows = []
        for art in stat_tables:
            df = art.payload
            path_label = "_".join(f"{k}={v}" for k, v in art.hierarchy_path.items()) or "root"
            if "raw_p_value" not in df.columns:
                continue
            for _, row in df.iterrows():
                rows.append({
                    "feature": row["feature_name"],
                    "node": path_label,
                    "neg_log10_p": -np.log10(max(row["raw_p_value"], 1e-300)),
                })

        if not rows:
            return artifacts

        pivot = pd.DataFrame(rows).pivot_table(
            index="feature", columns="node", values="neg_log10_p", aggfunc="mean")

        fig, ax = plt.subplots(figsize=(max(6, pivot.shape[1] * 1.2), max(4, pivot.shape[0] * 0.5)))
        sns.heatmap(pivot, ax=ax, cmap="YlOrRd", linewidths=0.3,
                    cbar_kws={"label": "-log10(p-value)"})
        ax.set_title("Feature × Group Significance Heatmap")
        plt.tight_layout()
        artifacts.append(Artifact(
            type="plot", origin_module=self.name,
            hierarchy_path={},
            payload=_fig_to_bytes(fig),
            export_format="png", title="Significance Heatmap",
            description="-log10(raw p-value) from MWU/KW tests across hierarchy nodes",
        ))

        return artifacts
