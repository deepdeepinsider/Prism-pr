#!/usr/bin/env python3
"""
Ristretto 本地演示脚本
无需启动服务器，直接调用核心模块演示评分逻辑
"""
import sys
from pathlib import Path

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))

from prism.core.features.feature_builder import extract
from prism.core.scorer.risk_scorer import RiskScorer, RiskLevel
from prism.core.scorer.heuristic import heuristic_score
import numpy as np


def print_section(title):
    """打印分隔线"""
    print("\n" + "="*70)
    print(f"  {title}")
    print("="*70)


def demo_feature_extraction():
    """演示 1: 特征提取"""
    print_section("演示 1: 特征提取")

    # 模拟 PR 数据
    pr_data = {
        "lines_added": 850,
        "lines_deleted": 120,
        "files_changed_count": 18,
        "churn": 970,  # 850 + 120
        "entropy": 2.5,  # 改动分散度
        "author_experience": 5,  # 作者在这些文件的历史提交数
        "max_file_defect_density": 0.3,  # 最高文件缺陷密度
        "mean_file_defect_density": 0.15,
        "max_service_error_rate": 0.05,  # Sentry 错误率
    }

    print("\n输入 PR 数据:")
    for key, value in pr_data.items():
        print(f"  {key:30s} = {value}")

    features = extract(pr_data)

    print("\n提取的特征向量:")
    for key, value in features.items():
        print(f"  {key:30s} = {value:.3f}")


def demo_heuristic_scoring():
    """演示 2: 启发式评分"""
    print_section("演示 2: 启发式评分（无需训练模型）")

    # 场景 1: 大改动 PR
    print("\n场景 1: 大改动 PR")
    features_large = {
        "churn": 1000,
        "files_changed_count": 20,
        "entropy": 3.0,
        "author_experience": 2,  # 新手
        "max_file_defect_density": 0.8,  # 高缺陷文件
        "max_service_error_rate": 0.2,  # 服务近期报错多
    }

    score, contributions = heuristic_score(features_large)
    print(f"\n输入特征:")
    for k, v in features_large.items():
        print(f"  {k:30s} = {v}")

    print(f"\nRisk score: {score:.3f}")
    print(f"Risk level: {'HIGH' if score >= 0.7 else 'MEDIUM' if score >= 0.4 else 'LOW'}")
    print(f"\nMain risk factors:")
    for factor, contrib in contributions[:5]:
        sign = "+" if contrib > 0 else "-"
        print(f"  {sign} {factor:30s} contribution: {contrib:+.3f}")

    # 场景 2: 小改动 PR
    print("\n" + "-"*70)
    print("\n场景 2: 小改动 PR")
    features_small = {
        "churn": 20,
        "files_changed_count": 2,
        "entropy": 0.5,
        "author_experience": 50,  # 经验丰富
        "max_file_defect_density": 0.1,
        "max_service_error_rate": 0.01,
    }

    score, contributions = heuristic_score(features_small)
    print(f"\n输入特征:")
    for k, v in features_small.items():
        print(f"  {k:30s} = {v}")

    print(f"\nRisk score: {score:.3f}")
    print(f"Risk level: {'HIGH' if score >= 0.7 else 'MEDIUM' if score >= 0.4 else 'LOW'}")


def demo_risk_scorer():
    """演示 3: RiskScorer（统一接口）"""
    print_section("演示 3: RiskScorer 统一接口")

    scorer = RiskScorer()  # 无模型，使用启发式

    # 测试多个 PR
    test_cases = [
        {
            "name": "[HIGH RISK] Large refactoring",
            "features": {
                "churn": 2000,
                "files_changed_count": 50,
                "entropy": 4.0,
                "author_experience": 0,
                "max_file_defect_density": 1.0,
                "max_service_error_rate": 0.3,
            }
        },
        {
            "name": "[MEDIUM RISK] Regular feature",
            "features": {
                "churn": 300,
                "files_changed_count": 8,
                "entropy": 2.0,
                "author_experience": 10,
                "max_file_defect_density": 0.3,
                "max_service_error_rate": 0.05,
            }
        },
        {
            "name": "[LOW RISK] Small fix",
            "features": {
                "churn": 10,
                "files_changed_count": 1,
                "entropy": 0.0,
                "author_experience": 100,
                "max_file_defect_density": 0.0,
                "max_service_error_rate": 0.0,
            }
        },
    ]

    for case in test_cases:
        print(f"\n{case['name']}")
        result = scorer.score(case['features'])

        print(f"  Risk score: {result.score:.3f}")
        print(f"  Risk level: {result.level.value}")
        print(f"  Model used: {result.model_used}")

        if result.top_factors:
            print(f"  Main factors:")
            for factor, contrib in result.top_factors[:3]:
                print(f"    - {factor}: {contrib:+.3f}")


def demo_ml_model_simulation():
    """演示 4: ML 模型训练流程（模拟）"""
    print_section("演示 4: ML 模型训练流程（模拟）")

    print("""
Actual training workflow (executed by mining worker):

[1] PyDriller mines git history
    -> Traverse all commits, extract features

[2] SZZ algorithm labeling
    -> commit message contains "fix|bug" -> label=1 (high risk)
    -> otherwise -> label=0 (low risk)

[3] Accumulate samples to ModelRegistry
    -> Each commit -> (features, label) stored in memory

[4] Auto-train when threshold reached (50 samples)
    -> XGBoostTrainer.fit(X, y)
        - Handle class imbalance (scale_pos_weight)
        - Train 100 decision trees
        - Train SHAP explainer
        - MLflow experiment tracking

[5] Save model to disk
    -> ./models/{tenant_id}/v{version}/
        - booster.json (XGBoost model)
        - explainer.pkl (SHAP explainer)

[6] Next webhook automatically uses new model
    -> RiskScorer detects model exists -> switch to ML inference
""")

    # 模拟训练数据
    print("\n模拟训练数据示例:")
    print("\n  样本 1: 引入 bug 的提交")
    print("    commit: 'fix: resolve memory leak in parser'")
    print("    features: {churn: 500, files: 5, entropy: 2.1, ...}")
    print("    label: 1 (高风险)")

    print("\n  样本 2: 正常功能提交")
    print("    commit: 'feat: add user profile page'")
    print("    features: {churn: 200, files: 3, entropy: 1.5, ...}")
    print("    label: 0 (低风险)")

    print("\n  ... (积累 50+ 样本后自动训练)")


def demo_complete_workflow():
    """演示 5: 完整工作流"""
    print_section("演示 5: 完整工作流")

    print("""
┌─────────────────────────────────────────────────────────────────┐
│                     Ristretto 完整工作流                         │
└─────────────────────────────────────────────────────────────────┘

时间线:

T=0s    开发者提交 PR
        │
        ▼
T=0.05s GitHub 发送 Webhook → POST /webhook/github
        │
        ├─ 提取基础特征 (3 个)
        ├─ RiskScorer.score()
        │   └─ 冷启动: 启发式评分
        │   └─ 热启动: XGBoost 推理 + SHAP 解释
        ├─ 返回评分结果 ✅
        ├─ 存入 DB (pr_scores 表)
        └─ 入队后台任务 (ARQ)

        👤 用户在 PR 页面看到风险评分

T=1s    ARQ Worker 取出任务
        │
        ▼
T=1-10m PyDriller 挖掘 git 历史
        │
        ├─ git clone 仓库
        ├─ 遍历所有 commits
        ├─ 提取完整特征 (9 个)
        ├─ SZZ 标注 (bug fix = 高风险)
        ├─ 存入 DB (feature_samples 表)
        └─ 喂给 ModelRegistry
            │
            └─ 样本数 >= 50?
                ├─ 是 → 自动训练 XGBoost
                │       ├─ MLflow 记录实验
                │       ├─ 保存到 ./models/
                │       └─ 加载到内存
                │
                └─ 否 → 继续积累

T=10m+  下次 PR 提交
        │
        └─ Webhook 自动使用新训练的模型 🎯
            └─ 评分更准确！

┌─────────────────────────────────────────────────────────────────┐
│  关键特性:                                                       │
│  • 实时响应 (< 100ms)                                           │
│  • 自动学习 (无需人工干预)                                       │
│  • 可解释性 (SHAP 分解风险因素)                                  │
│  • 多租户隔离 (每个团队独立模型)                                 │
└─────────────────────────────────────────────────────────────────┘
""")


def main():
    """Main function"""
    print("\n" + "="*70)
    print("  Ristretto PR Risk Scoring System - Local Demo")
    print("="*70)

    try:
        demo_feature_extraction()
        demo_heuristic_scoring()
        demo_risk_scorer()
        demo_ml_model_simulation()
        demo_complete_workflow()

        print("\n" + "="*70)
        print("  Demo completed!")
        print("="*70)
        print("\nNext steps:")
        print("  1. Start server: uvicorn prism.api.main:app --reload")
        print("  2. Start worker: arq prism.workers.mining_worker.WorkerSettings")
        print("  3. Run full demo: python demo.py")
        print()

    except KeyboardInterrupt:
        print("\n\nDemo interrupted")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
