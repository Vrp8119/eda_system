from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass(frozen=True)
class RowFilter:
    column: str
    operator: str          # "==", "in", ">=", "<=", "between", "bool"
    value: object
    enabled: bool = True


@dataclass(frozen=True)
class AnalysisConfig:
    target_column: str
    selected_numerical_features: tuple
    selected_categorical_features: tuple
    hierarchy_definition: tuple          # ordered tuple of categorical columns
    row_filters: tuple                   # tuple of RowFilter

    # Sample size thresholds
    min_total_samples: int = 10
    min_samples_per_class: int = 5
    min_samples_per_group: int = 5

    # Module toggles
    scaling_enabled: bool = False
    scaling_method: str = "StandardScaler"  # StandardScaler | RobustScaler | MinMaxScaler
    correlation_enabled: bool = False
    correlation_method: str = "spearman"    # pearson | spearman
    correlation_threshold: float = 0.9
    correlation_removal_strategy: str = "none"  # none | pairwise_remove_one
    vif_enabled: bool = False
    vif_threshold: float = 10.0
    vif_max_iterations: int = 100
    vif_excluded_features: tuple = ()
    mann_whitney_enabled: bool = False
    kruskal_wallis_enabled: bool = False
    chi_square_enabled: bool = False
    chi_square_min_expected_freq: float = 5.0
    mutual_info_enabled: bool = False
    mutual_info_top_n: int = 10
    mutual_info_random_state: int = 42
    pca_enabled: bool = False
    pca_strategy: str = "variance"           # fixed | variance
    pca_n_components: int = 2
    pca_variance_threshold: float = 0.90
    visualization_enabled: bool = True
    reporting_enabled: bool = True

    # Statistical thresholds
    significance_level: float = 0.05
    multiple_testing_correction: bool = False
    multiple_testing_method: str = "fdr_bh"   # fdr_bh | bonferroni

    # Robustness criterion (fraction of nodes a feature must be significant in)
    robustness_fraction: float = 1.0
