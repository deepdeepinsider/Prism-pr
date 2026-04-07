#!/usr/bin/env python3
"""
Ristretto Demo Script
演示完整的 PR 风险评分流程：webhook → 评分 → 后台挖掘 → 模型训练
"""
import asyncio
import json
import httpx
from pathlib import Path

# 演示配置
API_BASE = "http://localhost:8000"
DEMO_REPO = "torvalds/linux"  # 使用真实的公开仓库
DEMO_TENANT = "demo"


async def demo_health_check():
    """步骤 1: 健康检查"""
    print("\n" + "="*60)
    print("步骤 1: 健康检查")
    print("="*60)

    async with httpx.AsyncClient() as client:
        resp = await client.get(f"{API_BASE}/health")
        print(f"GET /health")
        print(f"状态码: {resp.status_code}")
        print(f"响应: {resp.json()}")
        assert resp.status_code == 200


async def demo_webhook_pr_opened():
    """步骤 2: 模拟 GitHub Webhook - PR 打开"""
    print("\n" + "="*60)
    print("步骤 2: 模拟 GitHub Webhook - PR 打开")
    print("="*60)

    # 模拟 GitHub PR webhook payload
    payload = {
        "action": "opened",
        "pull_request": {
            "number": 12345,
            "additions": 850,      # 新增 850 行
            "deletions": 120,      # 删除 120 行
            "changed_files": 18,   # 修改 18 个文件
            "user": {
                "login": "developer123"
            }
        },
        "repository": {
            "full_name": DEMO_REPO,
            "clone_url": f"https://github.com/{DEMO_REPO}.git"
        }
    }

    print(f"\n发送 Webhook:")
    print(f"  仓库: {DEMO_REPO}")
    print(f"  PR #: 12345")
    print(f"  改动: +{payload['pull_request']['additions']} -{payload['pull_request']['deletions']}")
    print(f"  文件数: {payload['pull_request']['changed_files']}")

    async with httpx.AsyncClient() as client:
        resp = await client.post(
            f"{API_BASE}/webhook/github",
            json=payload,
            headers={"x-github-event": "pull_request"}
        )

        print(f"\nPOST /webhook/github")
        print(f"状态码: {resp.status_code}")

        if resp.status_code == 200:
            result = resp.json()
            print(f"\n✅ 风险评分结果:")
            print(f"  风险分数: {result['risk_score']:.3f} (0.0 = 低风险, 1.0 = 高风险)")
            print(f"  风险等级: {result['risk_level']}")
            print(f"  使用模型: {result['model_used']}")
            print(f"\n  主要风险因素:")
            for factor, contribution in result.get('top_factors', [])[:3]:
                print(f"    - {factor}: {contribution:+.3f}")

            return result
        else:
            print(f"❌ 错误: {resp.text}")


async def demo_webhook_small_pr():
    """步骤 3: 对比 - 小改动 PR"""
    print("\n" + "="*60)
    print("步骤 3: 对比 - 小改动 PR")
    print("="*60)

    payload = {
        "action": "opened",
        "pull_request": {
            "number": 12346,
            "additions": 15,       # 只改 15 行
            "deletions": 3,
            "changed_files": 2,    # 只改 2 个文件
            "user": {
                "login": "senior_dev"
            }
        },
        "repository": {
            "full_name": DEMO_REPO,
            "clone_url": f"https://github.com/{DEMO_REPO}.git"
        }
    }

    print(f"\n发送 Webhook (小改动):")
    print(f"  改动: +{payload['pull_request']['additions']} -{payload['pull_request']['deletions']}")
    print(f"  文件数: {payload['pull_request']['changed_files']}")

    async with httpx.AsyncClient() as client:
        resp = await client.post(
            f"{API_BASE}/webhook/github",
            json=payload,
            headers={"x-github-event": "pull_request"}
        )

        if resp.status_code == 200:
            result = resp.json()
            print(f"\n✅ 风险评分结果:")
            print(f"  风险分数: {result['risk_score']:.3f}")
            print(f"  风险等级: {result['risk_level']}")
            print(f"  使用模型: {result['model_used']}")


async def demo_query_scores():
    """步骤 4: 查询历史评分"""
    print("\n" + "="*60)
    print("步骤 4: 查询历史评分")
    print("="*60)

    async with httpx.AsyncClient() as client:
        resp = await client.get(
            f"{API_BASE}/scores/{DEMO_REPO}/12345",
            params={"tenant_id": "default"}
        )

        print(f"GET /scores/{DEMO_REPO}/12345")
        print(f"状态码: {resp.status_code}")

        if resp.status_code == 200:
            result = resp.json()
            print(f"\n✅ 历史评分记录:")
            print(f"  仓库: {result['repo']}")
            print(f"  PR #: {result['pr_number']}")
            print(f"  评分次数: {len(result['scores'])}")

            for i, score in enumerate(result['scores'], 1):
                print(f"\n  记录 {i}:")
                print(f"    分数: {score['score']:.3f}")
                print(f"    等级: {score['risk_level']}")
                print(f"    模型: {score['model_used']}")


async def demo_model_status():
    """步骤 5: 检查模型状态"""
    print("\n" + "="*60)
    print("步骤 5: 检查模型状态")
    print("="*60)

    models_dir = Path("./models")

    if not models_dir.exists():
        print("📁 模型目录不存在 (./models/)")
        print("   → 当前使用启发式评分")
        print("   → 后台 worker 积累 50+ 样本后会自动训练模型")
        return

    tenants = list(models_dir.iterdir())
    if not tenants:
        print("📁 模型目录为空")
        print("   → 尚未训练任何模型")
        return

    print(f"📁 已训练模型:")
    for tenant_dir in tenants:
        if tenant_dir.is_dir():
            versions = sorted(tenant_dir.iterdir(), key=lambda p: p.name)
            if versions:
                latest = versions[-1]
                print(f"  租户: {tenant_dir.name}")
                print(f"    最新版本: {latest.name}")
                print(f"    文件: {list(latest.glob('*'))}")


async def demo_simulate_training():
    """步骤 6: 模拟训练过程（仅演示逻辑）"""
    print("\n" + "="*60)
    print("步骤 6: 后台训练流程说明")
    print("="*60)

    print("""
后台 Mining Worker 会自动执行以下流程:

1. 从 Redis 队列取出任务
   └─ {repo_url, pr_number, tenant_id}

2. PyDriller 挖掘 git 历史
   └─ git clone + 遍历所有 commits

3. 对每个 commit 提取特征:
   ├─ lines_added / lines_deleted
   ├─ churn (总改动量)
   ├─ files_changed_count
   ├─ entropy (改动分散度)
   ├─ author_experience (作者经验)
   ├─ max_file_defect_density (文件缺陷密度)
   └─ max_service_error_rate (Sentry 错误率)

4. SZZ 算法标注:
   └─ commit message 包含 "fix|bug|patch" → 高风险 (label=1)

5. 存入数据库:
   └─ feature_samples 表

6. 喂给 ModelRegistry:
   └─ 样本数 >= 50 时自动触发训练

7. XGBoost 训练:
   ├─ 处理类别不平衡
   ├─ 训练 SHAP 解释器
   ├─ MLflow 记录实验
   └─ 保存到 ./models/{tenant_id}/v{version}/

8. 下次 webhook 自动使用新模型
   └─ model_used: "heuristic" → "xgboost"

⚠️  注意: 真实运行需要:
   - Redis 服务 (ARQ 队列)
   - ARQ Worker 进程
   - 可访问的 git 仓库
""")


async def demo_architecture_overview():
    """步骤 7: 架构总览"""
    print("\n" + "="*60)
    print("步骤 7: Ristretto 架构总览")
    print("="*60)

    print("""
┌─────────────────────────────────────────────────────────────┐
│                    Ristretto 架构图                          │
└─────────────────────────────────────────────────────────────┘

                    GitHub PR 提交
                         │
                         ▼
            ┌────────────────────────┐
            │  POST /webhook/github  │  ← 实时路径 (< 100ms)
            └───────────┬────────────┘
                        │
        ┌───────────────┼───────────────┐
        │               │               │
        ▼               ▼               ▼
   提取特征        RiskScorer       入队 ARQ
  (3 个基础)    (启发式/ML)      (后台任务)
        │               │               │
        └───────────────┼───────────────┘
                        │
                        ▼
                ┌───────────────┐
                │  返回评分结果  │
                │  - risk_score │
                │  - risk_level │
                │  - top_factors│
                └───────────────┘
                        │
                        ▼
                  存入 SQLite
                (pr_scores 表)


                                        ┌──────────────────┐
                                        │  ARQ Worker      │
                                        │  (后台异步)       │
                                        └────────┬─────────┘
                                                 │
                                    ┌────────────┼────────────┐
                                    │            │            │
                                    ▼            ▼            ▼
                              PyDriller    提取完整特征   SZZ 标签
                              挖掘历史      (9 维)      (bug fix)
                                    │            │            │
                                    └────────────┼────────────┘
                                                 │
                                                 ▼
                                        存入 feature_samples
                                                 │
                                                 ▼
                                          ModelRegistry
                                        (样本数 >= 50?)
                                                 │
                                                 ▼
                                          XGBoost 训练
                                        ├─ SHAP 解释器
                                        ├─ MLflow 记录
                                        └─ 保存磁盘
                                                 │
                                                 ▼
                                        下次 webhook 自动用新模型

┌─────────────────────────────────────────────────────────────┐
│  核心特性                                                     │
├─────────────────────────────────────────────────────────────┤
│  ✅ 实时评分 (< 100ms)                                       │
│  ✅ 自动学习 (后台挖掘 + 训练)                                │
│  ✅ 可解释性 (SHAP 值分解)                                    │
│  ✅ 多租户隔离 (独立模型 + 数据)                              │
│  ✅ 模型热加载 (无需重启)                                     │
│  ✅ MLflow 实验追踪                                          │
└─────────────────────────────────────────────────────────────┘
""")


async def main():
    """运行完整演示"""
    print("""
╔══════════════════════════════════════════════════════════════╗
║                  Ristretto Demo Script                       ║
║              PR 风险评分服务 - 完整演示                       ║
╚══════════════════════════════════════════════════════════════╝

⚠️  前置条件:
   1. 启动 FastAPI 服务: uvicorn prism.api.main:app --reload
   2. (可选) 启动 Redis: redis-server
   3. (可选) 启动 ARQ Worker: arq prism.workers.mining_worker.WorkerSettings

按 Enter 开始演示...
""")
    input()

    try:
        # 步骤 1-5: API 演示
        await demo_health_check()
        await asyncio.sleep(1)

        await demo_webhook_pr_opened()
        await asyncio.sleep(1)

        await demo_webhook_small_pr()
        await asyncio.sleep(1)

        await demo_query_scores()
        await asyncio.sleep(1)

        await demo_model_status()
        await asyncio.sleep(1)

        # 步骤 6-7: 说明性内容
        await demo_simulate_training()
        await demo_architecture_overview()

        print("\n" + "="*60)
        print("✅ 演示完成!")
        print("="*60)
        print("""
下一步:
  1. 查看 MLflow UI: mlflow ui --backend-store-uri ./mlruns
  2. 查看数据库: sqlite3 prism.db
  3. 查看模型文件: ls -R ./models/
  4. 启动 ARQ Worker 体验完整流程
""")

    except httpx.ConnectError:
        print("\n❌ 错误: 无法连接到 API 服务")
        print("请先启动服务: uvicorn prism.api.main:app --reload")
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(main())
