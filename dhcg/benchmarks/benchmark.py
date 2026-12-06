"""Small common interface for the nine bundled benchmarks."""

import json
import os
from abc import ABC, abstractmethod
from typing import Any, Dict, List


class BaseBenchmark(ABC):
    PASS = "PASS"
    FAIL = "FAIL"

    def __init__(self, name: str, file_path: str, log_path: str = ""):
        self.name = name
        self.file_path = file_path
        self.log_path = log_path or ""
        if self.log_path:
            os.makedirs(self.log_path, exist_ok=True)

    async def load_data(self, specific_indices: List[int] = None) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        with open(self.file_path, "r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    rows.append(json.loads(line))
        if specific_indices is None:
            return rows
        return [rows[index] for index in specific_indices if 0 <= index < len(rows)]

    @abstractmethod
    def get_task_text(self, problem: Dict[str, Any]) -> str:
        raise NotImplementedError

    @abstractmethod
    def get_gold_answer(self, problem: Dict[str, Any]) -> Any:
        raise NotImplementedError

    @abstractmethod
    def parse_prediction(self, raw_output: str) -> Any:
        raise NotImplementedError

    @abstractmethod
    def is_correct(self, prediction: Any, gold_answer: Any) -> bool:
        raise NotImplementedError
