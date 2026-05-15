from __future__ import annotations
from typing import List, Tuple
import pandas as pd

from core import DataContext, AnalysisConfig, Artifact, BaseModule, ValidationResult


class DataScopeModule(BaseModule):
    name = "DataScopeModule"
    category = "analysis_modules/preprocessing"
    version = "1.0.0"
    required_inputs = ["df", "target"]
    optional_inputs = ["row_filters", "min_total_samples", "min_samples_per_class"]

    def validate(self, context: DataContext, config: AnalysisConfig) -> ValidationResult:
        errors, warnings = [], []
        if context.target not in context.df.columns:
            errors.append(f"Target column '{context.target}' not found in dataframe.")
        for f in config.row_filters:
            if f.enabled and f.column not in context.df.columns:
                errors.append(f"Filter column '{f.column}' not found in dataframe.")
        return ValidationResult(valid=len(errors) == 0, errors=errors, warnings=warnings)

    def run(self, context: DataContext, config: AnalysisConfig) -> Tuple[DataContext, List[Artifact]]:
        ctx = context.copy()
        artifacts = []
        df = ctx.df.copy()
        rows_before = len(df)

        applied_filters = []
        for f in config.row_filters:
            if not f.enabled:
                continue
            if f.column not in df.columns:
                continue
            op = f.operator
            val = f.value
            if op == "==":
                df = df[df[f.column] == val]
            elif op == "in":
                df = df[df[f.column].isin(val if isinstance(val, list) else [val])]
            elif op == ">=":
                df = df[df[f.column] >= val]
            elif op == "<=":
                df = df[df[f.column] <= val]
            elif op == "between":
                lo, hi = val
                df = df[(df[f.column] >= lo) & (df[f.column] <= hi)]
            elif op == "bool":
                df = df[df[f.column].astype(bool)]
            applied_filters.append({"column": f.column, "operator": op, "value": str(val)})

        rows_after = len(df)
        warnings_raised = []

        if rows_after == 0:
            msg = "Dataset is empty after filtering. Analysis cannot proceed."
            warnings_raised.append(msg)
            artifacts.append(Artifact(
                type="text", origin_module=self.name,
                hierarchy_path=ctx.hierarchy_path,
                payload=f"BLOCKING WARNING: {msg}",
                export_format="txt", title="Empty Dataset Warning",
            ))
        else:
            if rows_after < config.min_total_samples:
                msg = f"Total samples ({rows_after}) below threshold ({config.min_total_samples})."
                warnings_raised.append(msg)
                artifacts.append(Artifact(
                    type="text", origin_module=self.name,
                    hierarchy_path=ctx.hierarchy_path,
                    payload=f"WARNING: {msg}", export_format="txt",
                    title="Low Sample Warning",
                ))

        samples_per_class = {}
        target_series = df[context.target] if context.target in df.columns else None
        if target_series is not None and hasattr(target_series, 'nunique') and target_series.nunique() <= 20:
            samples_per_class = target_series.value_counts().to_dict()
            for cls, cnt in samples_per_class.items():
                if cnt < config.min_samples_per_class:
                    msg = f"Class '{cls}' has only {cnt} samples (threshold: {config.min_samples_per_class})."
                    warnings_raised.append(msg)
                    artifacts.append(Artifact(
                        type="text", origin_module=self.name,
                        hierarchy_path=ctx.hierarchy_path,
                        payload=f"WARNING: {msg}", export_format="txt",
                        title="Low Per-Class Sample Warning",
                    ))

        summary_df = pd.DataFrame([{
            "rows_before_filtering": rows_before,
            "rows_after_filtering": rows_after,
            "filters_applied": len(applied_filters),
        }])
        artifacts.append(Artifact(
            type="table", origin_module=self.name,
            hierarchy_path=ctx.hierarchy_path,
            payload=summary_df, export_format="csv",
            title="Data Scope Summary",
        ))

        ctx.df = df.reset_index(drop=True)
        ctx.metadata["applied_filters"] = applied_filters
        ctx.metadata["rows_before_filtering"] = rows_before
        ctx.metadata["rows_after_filtering"] = rows_after
        ctx.metadata["samples_per_class"] = {str(k): int(v) for k, v in samples_per_class.items()}
        ctx.metadata["warnings_raised"] = warnings_raised

        return ctx, artifacts
