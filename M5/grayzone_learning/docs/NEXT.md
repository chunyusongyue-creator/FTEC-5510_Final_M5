# 下一步（实验已全部完成；只剩人工部分）

状态：Dataset 1 三版本 + Dataset 2 两版本全部真实跑完，冻结已写入 `runs/freeze.json`。
冻结批次为 `deepseek_official_r2`；CodeDuo 与早期官方批次仅存档、不参与任何指标。

## 1. 只剩人工审核

```powershell
# 把两份模板交给不同的审核员（同一交易不得被同一人看两次）
#   results/Human_Only_Review.xlsx
#   results/AI_Assisted_Human_Review.xlsx
# 回收后另存为 review_h.xlsx / review_ai.xlsx，再导入：
python M5/grayzone_learning/review.py import dataset2 M5/grayzone_learning/results/review_h.xlsx M5/grayzone_learning/results/review_ai.xlsx
python M5/grayzone_learning/review.py sample dataset2 25
python M5/grayzone_learning/review.py sample dataset2 50
python M5/grayzone_learning/review.py sample dataset2 100
```

两份模板均无 Ground Truth；AI 辅助组额外提供 V1（注册的人工辅助候选）的参考意见。
未收到真人回答前，`Human_Review_Comparison` 保持 PENDING，不进行正式人工对比。

## 2. 若要复跑或扩展

```powershell
# 单版本并发跑（初始并发 10，自适应 2–24）
python M5/grayzone_learning/concurrent_runner.py dataset1 v2 --batch deepseek_official_r2 --concurrency 10
# 只补测技术失败（判断错误与主动 UNCERTAIN 永不重跑）
python M5/grayzone_learning/concurrent_runner.py dataset1 v2 --batch deepseek_official_r2 --concurrency 4 --retry-technical
# 指标拆分 / 冻结 / 最终评价
python M5/grayzone_learning/evaluation.py dataset1 --batch deepseek_official_r2
python M5/grayzone_learning/compare_final.py
python M5/grayzone_learning/export.py
```

注意：`freeze_select.py` 在 `runs/freeze.json` 已存在时会拒绝重写。若要重新冻结，必须先把旧文件
移到 `runs/freeze_history/` 并写明理由——不允许静默覆盖。

## 3. 关于 Provider

根 `.env` 当前指向 DeepSeek 官方（`deepseek-flash`），实测 200。若要切回 CodeDuo，需在 `.env`
同时提供其 base_url / model / key，并**新建批次名**（例如 `--batch codeduo_r2`），
不要复用 `deepseek_official_r2`，否则 manifest 会拒绝（不同模型不得混批）。

`.env` 的改动请先用
`python M5/grayzone_learning/integrity.py record-credential --key 'project_root::.env' --reason '...'`
登记，再跑 `integrity.py verify`。该命令只接受白名单中的凭据文件，不能用于任何项目源文件。

## 4. 不要做的事

- 不要用 Dataset 2 再调 prompt / 阈值 / 预算；它已经用掉，作为独立集只此一次。
- 不要删除 `runs/_archive/`、`runs/freeze_history/`、`runs/*/retest/attempts/`。
- 不要为了凑 80% 改分母、删难例或改预注册门控。
- 不要重新生成 Dataset 1 / Dataset 2，不要重训 M3。
