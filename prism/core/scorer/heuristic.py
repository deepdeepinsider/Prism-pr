HEURISTIC_WEIGHTS: dict[str, tuple[float, float]] = {
    "churn": (0.25, 200),
    "files_changed_count": (0.15, 10),
    "entropy": (0.10, 3.0),
    "author_experience": (-0.30, 50),
    "max_file_defect_density": (0.20, 1.0),
    "max_service_error_rate": (0.10, 0.2),
}


def heuristic_score(features: dict[str, float]) -> tuple[float, list[tuple[str, float]]]:
    score = 0.0
    contributions: list[tuple[str, float]] = []
    for key, (weight, scale) in HEURISTIC_WEIGHTS.items():
        raw = float(features.get(key, 0.0) or 0.0)
        normalized = raw / scale if scale != 0 else 0.0
        normalized = max(-1.0, min(1.0, normalized))
        contribution = weight * normalized
        score += contribution
        contributions.append((key, contribution))

    # Shift from [-1, 1] range to [0, 1]
    score = (score + 1.0) / 2.0
    score = max(0.0, min(1.0, score))

    contributions.sort(key=lambda x: abs(x[1]), reverse=True)
    return score, contributions
