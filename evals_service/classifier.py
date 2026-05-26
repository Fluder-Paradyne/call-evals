"""Confusion-matrix bucketing and metric math.

Convention:
- Positive class = "Qualified".
- AI is the prediction, the judge (LLM acting as human) is the ground truth.
"""

from __future__ import annotations

from dataclasses import dataclass

from .models import BUCKET_FN, BUCKET_FP, BUCKET_TN, BUCKET_TP


def bucket(ai_qualified: bool, judge_qualified: bool) -> str:
    """Return the confusion-matrix bucket label.

    TP: both Qualified.
    TN: both Disqualified.
    FP: AI Qualified, Judge Disqualified.
    FN: AI Disqualified, Judge Qualified.
    """

    if ai_qualified and judge_qualified:
        return BUCKET_TP
    if not ai_qualified and not judge_qualified:
        return BUCKET_TN
    if ai_qualified and not judge_qualified:
        return BUCKET_FP
    return BUCKET_FN


@dataclass
class Metrics:
    total: int
    tp: int
    tn: int
    fp: int
    fn: int
    accuracy: float
    precision: float
    recall: float
    f1: float

    def to_dict(self) -> dict[str, float | int]:
        return {
            "total": self.total,
            "tp": self.tp,
            "tn": self.tn,
            "fp": self.fp,
            "fn": self.fn,
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
        }


def compute_metrics(*, tp: int, tn: int, fp: int, fn: int) -> Metrics:
    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return Metrics(
        total=total,
        tp=tp,
        tn=tn,
        fp=fp,
        fn=fn,
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        f1=f1,
    )
