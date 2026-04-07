#!/usr/bin/env python3
"""
Ristretto Demo - Simple version without unicode issues
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from prism.core.features.feature_builder import extract
from prism.core.scorer.risk_scorer import RiskScorer, RiskLevel
from prism.core.scorer.heuristic import heuristic_score


def main():
    print("\n" + "="*70)
    print("  Ristretto PR Risk Scoring System - Demo")
    print("="*70)

    # Demo 1: Feature Extraction
    print("\n[Demo 1] Feature Extraction")
    print("-"*70)

    pr_data = {
        "lines_added": 850,
        "lines_deleted": 120,
        "files_changed_count": 18,
        "churn": 970,
    }

    print("\nInput PR data:")
    for k, v in pr_data.items():
        print(f"  {k:30s} = {v}")

    features = extract(pr_data)
    print("\nExtracted features:")
    for k, v in features.items():
        print(f"  {k:30s} = {v:.3f}")

    # Demo 2: Heuristic Scoring
    print("\n\n[Demo 2] Heuristic Scoring (no ML model needed)")
    print("-"*70)

    test_cases = [
        ("Large PR (high risk)", {
            "churn": 1000,
            "files_changed_count": 20,
            "entropy": 3.0,
            "author_experience": 2,
            "max_file_defect_density": 0.8,
            "max_service_error_rate": 0.2,
        }),
        ("Small PR (low risk)", {
            "churn": 20,
            "files_changed_count": 2,
            "entropy": 0.5,
            "author_experience": 50,
            "max_file_defect_density": 0.1,
            "max_service_error_rate": 0.01,
        }),
    ]

    for name, features in test_cases:
        print(f"\n{name}:")
        score, contributions = heuristic_score(features)
        level = "HIGH" if score >= 0.7 else "MEDIUM" if score >= 0.4 else "LOW"

        print(f"  Risk score: {score:.3f}")
        print(f"  Risk level: {level}")
        print(f"  Top factors:")
        for factor, contrib in contributions[:3]:
            print(f"    - {factor}: {contrib:+.3f}")

    # Demo 3: RiskScorer Interface
    print("\n\n[Demo 3] RiskScorer Unified Interface")
    print("-"*70)

    scorer = RiskScorer()  # No model, uses heuristic

    scenarios = [
        ("HIGH RISK - Large refactoring", {
            "churn": 2000,
            "files_changed_count": 50,
            "entropy": 4.0,
            "author_experience": 0,
            "max_file_defect_density": 1.0,
            "max_service_error_rate": 0.3,
        }),
        ("MEDIUM RISK - Regular feature", {
            "churn": 300,
            "files_changed_count": 8,
            "entropy": 2.0,
            "author_experience": 10,
            "max_file_defect_density": 0.3,
            "max_service_error_rate": 0.05,
        }),
        ("LOW RISK - Small fix", {
            "churn": 10,
            "files_changed_count": 1,
            "entropy": 0.0,
            "author_experience": 100,
            "max_file_defect_density": 0.0,
            "max_service_error_rate": 0.0,
        }),
    ]

    for name, features in scenarios:
        print(f"\n{name}:")
        result = scorer.score(features)
        print(f"  Risk score: {result.score:.3f}")
        print(f"  Risk level: {result.level.value}")
        print(f"  Model used: {result.model_used}")
        if result.top_factors:
            print(f"  Top factors:")
            for factor, contrib in result.top_factors[:3]:
                print(f"    - {factor}: {contrib:+.3f}")

    # Demo 4: Complete Workflow
    print("\n\n[Demo 4] Complete Workflow")
    print("-"*70)
    print("""
Timeline:

T=0s      Developer submits PR
          |
T=0.05s   GitHub sends Webhook -> POST /webhook/github
          |
          +-- Extract 3 basic features (lines_added, lines_deleted, files_changed)
          +-- RiskScorer.score()
          |   +-- Has model? -> XGBoost inference
          |   +-- No model? -> Heuristic scoring
          +-- Return score (< 100ms)
          +-- Save to DB (pr_scores table)
          +-- Enqueue background task -> ARQ

T=0.1s    User sees risk score on PR page

T=1min    ARQ Worker starts mining_repository_task
          |
          +-- PyDriller clones repo + traverses history
          +-- For each commit:
              +-- Extract 9 complete features
              +-- SZZ labeling (is_bug_fix?)
              +-- Save to DB (feature_samples table)
              +-- Feed to ModelRegistry
                  |
                  +-- Sample count >= 50?
                      +-- Auto-train XGBoost
                      +-- Save to ./models/{tenant_id}/v{version}/
                      +-- MLflow tracking
                      +-- Load into memory

T=10min   Training complete, model ready

T=next    Next webhook automatically uses ML model
          -> More accurate scoring!
""")

    print("\n" + "="*70)
    print("  Demo completed!")
    print("="*70)
    print("\nNext steps:")
    print("  1. Start server: uvicorn prism.api.main:app --reload")
    print("  2. Start worker: arq prism.workers.mining_worker.WorkerSettings")
    print("  3. Send test webhook: python demo.py")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
