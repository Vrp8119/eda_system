from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Artifact:
    type: str                    # "table" | "plot" | "text"
    origin_module: str
    hierarchy_path: dict
    payload: Any                 # pd.DataFrame | bytes (PNG) | str
    export_format: str           # "csv" | "png" | "json" | "txt"
    title: str = ""
    description: str = ""
    metadata: dict = field(default_factory=dict)
