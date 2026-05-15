from __future__ import annotations
from typing import List, Tuple
import pandas as pd
from scipy.stats import chi2_contingency

from core import DataContext, AnalysisConfig, Artifact, BaseModule, ValidationResult
from utils import apply_correction


class ChiSquareTestModule(BaseModule):
    name = "ChiSquareTestModule"
    category = "analysis_modules/statistics"
    version = "1.0.0"
    required_inputs = ["df", "target", "categorical_features"]
    optional_inputs = ["significance_level", "chi_square_min_expected_freq"]

    def validate(self, context: DataContext, config: AnalysisConfig) -> ValidationResult:
        errors = []
        target_series = context.df[context.target]
        is_cat = (target_series.dtype == object or str(target_series.dtype) == "category"
                  or target_series.nunique() <= 20)
        if not is_cat:
            errors.append("ChiSquareTestModule requires a categorical target variable.")
        return ValidationResult(valid=len(errors) == 0, errors=errors)

    def run(self, context: DataContext, config: AnalysisConfig) -> Tuple[DataContext, List[Artifact]]:
        ctx = context.copy()
        artifacts = []

        if not config.chi_square_enabled:
            return ctx, artifacts

        target_series = ctx.df[context.target]
        is_cat = (target_series.dtype == object or str(target_series.dtype) == "category"
                  or target_series.nunique() <= 20)
        if not is_cat:
            artifacts.append(Artifact(
                type="text", origin_module=self.name,
                hierarchy_path=ctx.hierarchy_path,
                payload="WARNING: ChiSquareTestModule skipped. Target is not categorical.",
                export_format="txt", title="Chi-Square Skipped",
            ))
            return ctx, artifacts

        rows = []
        skipped = []
        for feat in ctx.categorical_features:
            if feat not in ctx.df.columns or feat == ctx.target:
                continue
            feat_series = ctx.df[feat].dropna()
            if feat_series.nunique() < 2:
                skipped.append({"feature": feat, "reason": "fewer than 2 unique values"})
                continue
            contingency = pd.crosstab(ctx.df[feat], ctx.df[ctx.target])
            chi2, p_val, dof, expected = chi2_contingency(contingency, correction=False)
            if (expected < config.chi_square_min_expected_freq).any():
                skipped.append({"feature": feat,
                                 "reason": f"expected frequency < {config.chi_square_min_expected_freq} in some cells"})
                continue
            rows.append({
                "feature_name": feat,
                "chi_square_statistic": round(chi2, 4),
                "degrees_of_freedom": int(dof),
                "raw_p_value": round(p_val, 6),
                "number_of_categories": int(feat_series.nunique()),
                "sample_size": int(len(ctx.df[feat].dropna())),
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
            title="Chi-Square Test Results",
        ))

        n_sig = int((result_df["significance_flag"]).sum()) if len(result_df) and "significance_flag" in result_df else 0
        summary_df = pd.DataFrame([{
            "total_features_tested": len(rows),
            "number_significant": n_sig,
            "number_excluded": len(skipped),
            "execution_status": "completed",
        }])
        artifacts.append(Artifact(
            type="table", origin_module=self.name,
            hierarchy_path=ctx.hierarchy_path,
            payload=summary_df, export_format="csv",
            title="Chi-Square Summary",
        ))

        ctx.metadata["chi_square_n_tested"] = len(rows)
        ctx.metadata["chi_square_n_skipped"] = len(skipped)
        ctx.metadata["chi_square_skipped_features"] = skipped

        return ctx, artifacts
