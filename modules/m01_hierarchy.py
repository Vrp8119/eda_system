from __future__ import annotations
from typing import List, Tuple, Dict
import pandas as pd

from core import DataContext, AnalysisConfig, Artifact, BaseModule, ValidationResult


class HierarchyBuilderModule(BaseModule):
    name = "HierarchyBuilderModule"
    category = "analysis_modules/hierarchy"
    version = "1.0.0"
    required_inputs = ["df", "hierarchy_definition"]
    optional_inputs = []

    def validate(self, context: DataContext, config: AnalysisConfig) -> ValidationResult:
        errors = []
        for col in config.hierarchy_definition:
            if col not in context.df.columns:
                errors.append(f"Hierarchy column '{col}' not found in dataframe.")
        return ValidationResult(valid=len(errors) == 0, errors=errors)

    def run(self, context: DataContext, config: AnalysisConfig) -> Tuple[DataContext, List[Artifact]]:
        """Build hierarchy tree and return the base context unchanged.
        Use build_nodes() to get the per-node DataContexts."""
        return context.copy(), []

    def build_nodes(self, context: DataContext, config: AnalysisConfig) -> List[DataContext]:
        """Split DataContext into one per unique hierarchy path."""
        if not config.hierarchy_definition:
            root = context.copy()
            root.hierarchy_path = {}
            root.metadata["hierarchy_path"] = {}
            root.metadata["number_of_samples"] = len(root.df)
            return [root]

        nodes = []
        self._recurse(context, config, list(config.hierarchy_definition), {}, nodes)
        return nodes

    def _recurse(self, context: DataContext, config: AnalysisConfig,
                 remaining_cols: List[str], current_path: dict, nodes: List[DataContext]):
        if not remaining_cols:
            node = context.copy()
            node.hierarchy_path = dict(current_path)
            node.metadata["hierarchy_path"] = dict(current_path)
            node.metadata["number_of_samples"] = len(node.df)
            node.metadata["dropped_empty_levels"] = []
            nodes.append(node)
            return

        col = remaining_cols[0]
        rest = remaining_cols[1:]
        if col not in context.df.columns:
            self._recurse(context, config, rest, current_path, nodes)
            return

        unique_vals = sorted(context.df[col].dropna().unique(), key=str)
        dropped = []
        for val in unique_vals:
            sub_df = context.df[context.df[col] == val].copy()
            if len(sub_df) == 0:
                dropped.append(str(val))
                continue
            sub_ctx = DataContext(
                df=sub_df.reset_index(drop=True),
                target=context.target,
                numerical_features=list(context.numerical_features),
                categorical_features=list(context.categorical_features),
                hierarchy_path=dict(current_path),
                metadata=dict(context.metadata),
            )
            new_path = {**current_path, col: str(val)}
            self._recurse(sub_ctx, config, rest, new_path, nodes)


class HierarchyExecutorModule(BaseModule):
    name = "HierarchyExecutorModule"
    category = "analysis_modules/hierarchy"
    version = "1.0.0"
    required_inputs = ["hierarchy_nodes", "enabled_modules"]
    optional_inputs = []

    def validate(self, context: DataContext, config: AnalysisConfig) -> ValidationResult:
        return ValidationResult(valid=True)

    def run(self, context: DataContext, config: AnalysisConfig) -> Tuple[DataContext, List[Artifact]]:
        return context, []

    def execute_nodes(
        self,
        nodes: List[DataContext],
        config: AnalysisConfig,
        module_pipeline: List[BaseModule],
        min_samples: int,
    ) -> Tuple[List[DataContext], List[Artifact], List[dict]]:
        """Run all pipeline modules on each hierarchy node."""
        all_artifacts = []
        execution_log = []
        result_nodes = []

        for node in nodes:
            path_label = str(node.hierarchy_path) if node.hierarchy_path else "root"
            n_samples = len(node.df)

            if n_samples < min_samples:
                all_artifacts.append(Artifact(
                    type="text", origin_module=self.name,
                    hierarchy_path=node.hierarchy_path,
                    payload=f"WARNING: Node {path_label} skipped ({n_samples} samples < {min_samples} threshold).",
                    export_format="txt", title=f"Node Skipped: {path_label}",
                ))
                execution_log.append({
                    "hierarchy_path": path_label,
                    "n_samples": n_samples,
                    "status": "skipped",
                    "skip_reason": f"below min_samples threshold ({min_samples})",
                })
                continue

            node_log = {"hierarchy_path": path_label, "n_samples": n_samples,
                        "status": "executed", "modules_run": [], "modules_failed": []}
            current_ctx = node

            for module in module_pipeline:
                try:
                    validation = module.validate(current_ctx, config)
                    if not validation.valid:
                        for err in validation.errors:
                            all_artifacts.append(Artifact(
                                type="text", origin_module=module.name,
                                hierarchy_path=current_ctx.hierarchy_path,
                                payload=f"ERROR in {module.name}: {err}",
                                export_format="txt", title=f"{module.name} Validation Error",
                            ))
                        node_log["modules_failed"].append({"module": module.name, "errors": validation.errors})
                        continue
                    current_ctx, artifacts = module.run(current_ctx, config)
                    all_artifacts.extend(artifacts)
                    node_log["modules_run"].append(module.name)
                except Exception as exc:
                    all_artifacts.append(Artifact(
                        type="text", origin_module=module.name,
                        hierarchy_path=current_ctx.hierarchy_path,
                        payload=f"ERROR in {module.name} on node {path_label}: {exc}",
                        export_format="txt", title=f"{module.name} Runtime Error",
                    ))
                    node_log["modules_failed"].append({"module": module.name, "error": str(exc)})

            result_nodes.append(current_ctx)
            execution_log.append(node_log)

        return result_nodes, all_artifacts, execution_log
