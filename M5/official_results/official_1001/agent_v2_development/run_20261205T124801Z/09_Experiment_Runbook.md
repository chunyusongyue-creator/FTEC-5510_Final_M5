# V2 小规模真实测试 Runbook

```bash
# 1) 100 笔开发样本的 V1/V2 配对调查（并发 3）
python -B M5/d_final_feedback/run.py investigate --run-id official_1001 --round 1 \
  --agent v2 --token-opt opt2 --limit 100 --concurrency 3
# 2) 配对评价（V1 已有结果自动配对）
python -B M5/d_final_feedback/v2_development.py --evaluate
```