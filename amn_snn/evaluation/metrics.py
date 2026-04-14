from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass
class ContinualMetrics:
    accuracy_matrix: List[List[float]]
    f1_matrix: Optional[List[List[float]]] = None

    @property
    def num_tasks(self) -> int:
        return len(self.accuracy_matrix)

    def average_final_accuracy(self) -> float:
        if not self.accuracy_matrix:
            return 0.0
        final_row = self.accuracy_matrix[-1]
        return sum(final_row) / len(final_row)

    def average_final_f1(self) -> float:
        if not self.f1_matrix:
            return 0.0
        final_row = self.f1_matrix[-1]
        return sum(final_row) / len(final_row)

    def average_forgetting(self) -> float:
        t = self.num_tasks
        if t <= 1:
            return 0.0
        forgetting = []
        for task_idx in range(t - 1):
            best = max(self.accuracy_matrix[row][task_idx] for row in range(task_idx, t))
            final = self.accuracy_matrix[-1][task_idx]
            forgetting.append(best - final)
        return sum(forgetting) / len(forgetting)

    def backward_transfer(self) -> float:
        t = self.num_tasks
        if t <= 1:
            return 0.0
        bwt = []
        for task_idx in range(t - 1):
            at_learn = self.accuracy_matrix[task_idx][task_idx]
            final = self.accuracy_matrix[-1][task_idx]
            bwt.append(final - at_learn)
        return sum(bwt) / len(bwt)


def summarize_metrics(metrics: ContinualMetrics) -> Dict[str, float]:
    return {
        "avg_final_accuracy": metrics.average_final_accuracy(),
        "avg_final_f1": metrics.average_final_f1(),
        "avg_forgetting": metrics.average_forgetting(),
        "bwt": metrics.backward_transfer(),
    }
