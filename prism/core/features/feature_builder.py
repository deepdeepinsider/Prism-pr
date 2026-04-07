from __future__ import annotations

import math
from typing import Any


def _shannon_entropy(file_list: list[str]) -> float:
    if not file_list:
        return 0.0
    counts: dict[str, int] = {}
    for f in file_list:
        counts[f] = counts.get(f, 0) + 1
    total = len(file_list)
    result = 0.0
    for c in counts.values():
        p = c / total
        if p > 0:
            result -= p * math.log2(p)
    return result


def extract(commit_dict: dict[str, Any], history: dict[str, Any] | None = None) -> dict[str, float]:
    if history is None:
        history = {}

    lines_added = float(commit_dict.get("lines_added", 0) or 0)
    lines_deleted = float(commit_dict.get("lines_deleted", 0) or 0)
    churn = float(commit_dict.get("churn", 0) or 0)
    if churn == 0:
        churn = lines_added + lines_deleted

    files: list[str] = commit_dict.get("files", []) or []
    files_changed_count = float(commit_dict.get("files_changed_count", len(files)) or len(files))

    entropy = float(commit_dict.get("entropy", 0) or 0)
    if entropy == 0 and files:
        entropy = _shannon_entropy(files)

    author_experience = float(commit_dict.get("author_experience", 0) or 0)

    # hotspot / defect density signals from history
    file_defect_densities: list[float] = []
    for f in files:
        if f in history:
            defect_count = history[f].get("defect_count", 0) or 0
            commit_count = history[f].get("commit_count", 1) or 1
            density = defect_count / commit_count
            file_defect_densities.append(density)

    max_file_defect_density = max(file_defect_densities) if file_defect_densities else 0.0
    mean_file_defect_density = (
        sum(file_defect_densities) / len(file_defect_densities)
        if file_defect_densities
        else 0.0
    )

    # production error signal
    sentry_signals: list[float] = commit_dict.get("sentry_signals", []) or []
    max_service_error_rate = max(sentry_signals) if sentry_signals else 0.0

    return {
        "lines_added": lines_added,
        "lines_deleted": lines_deleted,
        "churn": churn,
        "files_changed_count": files_changed_count,
        "entropy": entropy,
        "author_experience": author_experience,
        "max_file_defect_density": max_file_defect_density,
        "mean_file_defect_density": mean_file_defect_density,
        "max_service_error_rate": max_service_error_rate,
    }
