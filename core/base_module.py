from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Tuple

from .data_context import DataContext
from .analysis_config import AnalysisConfig
from .artifact import Artifact


@dataclass
class ValidationResult:
    valid: bool
    errors: List[str] = None
    warnings: List[str] = None

    def __post_init__(self):
        self.errors = self.errors or []
        self.warnings = self.warnings or []


class BaseModule(ABC):
    name: str = ""
    category: str = ""
    version: str = "1.0.0"
    required_inputs: List[str] = []
    optional_inputs: List[str] = []

    @abstractmethod
    def validate(self, context: DataContext, config: AnalysisConfig) -> ValidationResult:
        pass

    @abstractmethod
    def run(self, context: DataContext, config: AnalysisConfig) -> Tuple[DataContext, List[Artifact]]:
        pass
