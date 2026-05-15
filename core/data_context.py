from __future__ import annotations
from dataclasses import dataclass, field
from typing import List
import pandas as pd


@dataclass
class DataContext:
    df: pd.DataFrame
    target: str
    numerical_features: List[str]
    categorical_features: List[str]
    hierarchy_path: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)

    def copy(self) -> DataContext:
        return DataContext(
            df=self.df.copy(),
            target=self.target,
            numerical_features=list(self.numerical_features),
            categorical_features=list(self.categorical_features),
            hierarchy_path=dict(self.hierarchy_path),
            metadata={k: (v.copy() if isinstance(v, dict) else (list(v) if isinstance(v, list) else v))
                      for k, v in self.metadata.items()},
        )
