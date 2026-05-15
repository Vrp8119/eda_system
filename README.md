# Modular EDA & Statistical Analysis Platform

A configurable, multi-module Exploratory Data Analysis system built with Streamlit. Upload any CSV, configure the pipeline from the sidebar, and run statistical analysis across the full dataset or broken down by hierarchy groups.

## Features

- **Hierarchical analysis** — run the full pipeline on subgroups defined by categorical columns (e.g. by sex, treatment group, region)
- **Row filtering** — scope the dataset before analysis with configurable filters
- **Feature selection** — correlation filtering and VIF pruning to remove redundant features
- **Statistical tests** — Mann-Whitney U, Kruskal-Wallis, Chi-Square, Mutual Information
- **Dimensionality reduction** — PCA with automatic or manual component selection
- **Visualizations** — distribution plots, bivariate plots, PCA biplots, cross-node heatmaps
- **Automated reporting** — narrative report, robust feature summary, statistical results summary
- **Exportable config** — download the full analysis configuration as JSON for reproducibility

## Architecture

```
app.py                  # Main Streamlit entry point
core/
  ├── analysis_config.py   # All pipeline parameters
  ├── data_context.py      # DataContext passed between modules
  ├── artifact.py          # Artifact types (plots, tables, reports)
  └── base_module.py       # Abstract base class for all modules
modules/
  ├── m01_hierarchy.py     # Hierarchy builder & executor
  ├── m02_data_scope.py    # Row filtering
  ├── m03_scaling.py       # Feature scaling
  ├── m04_correlation.py   # Correlation filtering
  ├── m05_vif.py           # VIF pruning
  ├── m06_mann_whitney.py  # Mann-Whitney U test
  ├── m07_kruskal_wallis.py# Kruskal-Wallis test
  ├── m08_chi_square.py    # Chi-Square test
  ├── m09_mutual_info.py   # Mutual Information
  ├── m10_pca.py           # PCA
  ├── m11_visualization.py # All plots
  └── m12_reporting.py     # Summary & narrative reports
ui/
  ├── sidebar.py           # Full sidebar configuration UI
  └── artifacts_viewer.py  # Artifact rendering by type
utils/
  └── multiple_testing.py  # Bonferroni / FDR correction
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
streamlit run app.py
```

Then open your browser, upload a CSV file, configure the pipeline in the sidebar, and click **Run Analysis**.

## Requirements

```
streamlit>=1.35
pandas>=2.0
numpy>=1.25
scipy>=1.11
scikit-learn>=1.4
statsmodels>=0.14
matplotlib>=3.8
seaborn>=0.13
```

Python 3.10+

## Pipeline Overview

```
Upload CSV
    │
    ▼
DataScopeModule (row filtering)
    │
    ▼
HierarchyBuilder (define subgroups)
    │
    ▼
Per-node pipeline:
  ScalingModule → CorrelationFilteringModule → VIFPruningModule
  → StatisticalTests → PCAModule → VisualizationModules
    │
    ▼
HeatmapModule (cross-node comparison)
    │
    ▼
ReportingModules (narrative + summaries)
```

---

*Built with AI assistance as part of an MSc in Data Science.*