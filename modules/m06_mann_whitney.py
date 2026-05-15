from __future__ import annotations
from typing import List, Tuple
import pandas as pd
from scipy import stats

from core import DataContext, AnalysisConfig, Artifact, BaseModule, ValidationResult
from utils import apply_correction


class MannWhitneyUModule(BaseModule):
    name = "MannWhitneyUModule"
    category = "analysis_modules/statistics"
    version = "1.0.0"
    required_inputs = ["df", "target", "numerical_features"]
    optional_inputs = ["significance_level", "multiple_testing_correction"]

    def validate(self, context: DataContext, config: AnalysisConfig) -> ValidationResult:
        return ValidationResult(valid=True)

    def _check_preconditions(self, context, config):
        target_series = context.df[context.target]
        if not (target_series.dtype == object or str(target_series.dtype) == "category"
                or target_series.nunique() <= 20):
            return False, "Target is not categorical."
        classes = target_series.dropna().unique()
        if len(classes) != 2:
            return False, f"Target has {len(classes)} classes; Mann-Whitney U requires exactly 2."
        for cls in classes:
            cnt = (target_series == cls).sum()
            if cnt < config.min_samples_per_class:
                return False, f"Class '{cls}' has {cnt} samples (min required: {config.min_samples_per_class})."
        return True, None

    def run(self, context: DataContext, config: AnalysisConfig) -> Tuple[DataContext, List[Artifact]]:
        ctx = context.copy()
        artifacts = []

        if not config.mann_whitney_enabled:
            return ctx, artifacts

        ok, reason = self._check_preconditions(context, config)
        if not ok:
            artifacts.append(Artifact(
                type="text", origin_module=self.name,
                hierarchy_path=ctx.hierarchy_path,
                payload=f"WARNING: MannWhitneyUModule skipped. Reason: {reason}",
                export_format="txt", title="Mann-Whitney U Skipped",
            ))
            ctx.metadata["mann_whitney_skipped"] = reason
            return ctx, artifacts

        classes = context.df[context.target].dropna().unique()
        cls_a, cls_b = sorted(classes, key=str)
        mask_a = context.df[context.target] == cls_a
        mask_b = context.df[context.target] == cls_b

        rows = []
        skipped = []
        for feat in ctx.numerical_features:
            if feat not in ctx.df.columns:
                continue
            a = ctx.df.loc[mask_a, feat].dropna()
            b = ctx.df.loc[mask_b, feat].dropna()
            if len(a) < config.min_samples_per_class or len(b) < config.min_samples_per_class:
                skipped.append({"feature": feat, "reason": "insufficient samples"})
                continue
            u_stat, p_val = stats.mannwhitneyu(a, b, alternative="two-sided")
            rows.append({
                "feature_name": feat,
                "u_statistic": round(u_stat, 4),
                "raw_p_value": round(p_val, 6),
                "sample_size_class_a": len(a),
                "sample_size_class_b": len(b),
            })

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
            title="Mann-Whitney U Results",
        ))

        n_sig_raw = int((result_df["raw_p_value"] <= config.significance_level).sum()) if len(result_df) else 0
        n_sig_corr = int(result_df["significance_flag"].sum()) if "significance_flag" in result_df.columns and len(result_df) else 0
        summary_df = pd.DataFrame([{
            "total_features_tested": len(rows),
            "number_significant_raw": n_sig_raw,
            "number_significant_corrected": n_sig_corr,
            "skipped_feature_count": len(skipped),
            "class_a": str(cls_a),
            "class_b": str(cls_b),
            "alpha": config.significance_level,
            "correction_applied": config.multiple_testing_correction,
            "execution_status": "completed",
        }])
        artifacts.append(Artifact(
            type="table", origin_module=self.name,
            hierarchy_path=ctx.hierarchy_path,
            payload=summary_df, export_format="csv",
            title="Mann-Whitney U Summary",
        ))

        ctx.metadata["mann_whitney_results"] = rows
        ctx.metadata["mann_whitney_classes"] = [str(cls_a), str(cls_b)]
        ctx.metadata["mann_whitney_n_tested"] = len(rows)
        ctx.metadata["mann_whitney_n_skipped"] = len(skipped)

        return ctx, artifacts
