# Member 3 v2 — 可直接交付的模型优化包

版本：**M3-V2-INITIAL-1**。本包用于课程项目的 Member 3 模型交接与离线集成。原 v1 包保留；无需修改原项目即可运行本包。

## 接收人三步运行

建议 Python 3.13，在终端进入本目录：

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell 改为：.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python delivery.py check
python delivery.py demo
```

`check` 校验 MANIFEST、重算 Validation/新 holdout 各6000笔概率、调用随包原 M5 适配器与 A/B/C 决策流程，并核对逐笔路由；不训练、不调阈值、不调用网络或真实LLM。`demo` 将离线结果写入 `runs/<dataset>/<mode>/`。已验证的环境版本见 requirements.txt；其他Python版本未作兼容承诺。macOS若提示libomp缺失，需要运行环境提供LightGBM的OpenMP运行库。

只做新交易概率推理：

```bash
python delivery.py predict --input fixtures/validation/inputs.csv --output runs/new_probs.csv
```

输入必须是同定义的初始时点特征，不能包含标签。另须携带 `context_available_at_utc` / `warning_available_at_utc`（由特征provenance按transaction_id关联）；无法验证客户回应时间、或晚到但未屏蔽的回应会拒绝推理。推理只输出 `transaction_id,p_b,model_version`，完整路由还需规则分、关键字段缺失及控制标志。随包 `probabilities/val_probs.csv` 和 `test_probs.csv` 已包含原 M5 需要的规则元数据，可直接配对对应fixture使用。

## 文件入口

- `HANDOVER.md`：完整模型/校准/概率/阈值接口交接说明。
- `MODEL_SCOPE.md`：新版输入语义、实验范围、效果及预算口径。
- `ACCEPTANCE.json`：本包实际验收结果；`MANIFEST.json`：完整SHA256清单。
- `model/booster.txt`：LightGBM原生模型，无需加载pickle；`encoder.json`：编码；`calibration.json`：Platt系数。
- `thresholds.json`：新版概率专用实验阈值。不可混用v1阈值。
- `fixtures/validation/`：原Validation6000笔初始输入、标签隔离、规则和预期结果。
- `fixtures/holdout/`：seed=20261203新合成验收6000笔；其中m1/data/test仅为原M5兼容布局，不是旧Test。
- `probabilities/val_probs.csv`：原Validation；`test_probs.csv`：新holdout的兼容命名。`controlled_base_*`仅作受控基线比较。
- `vendor_m5/`：原M5源码逐字副本。其历史注释属于原项目，不代表本次增加治理审批步骤。
- `evidence/`：原实验封存、搜索/消融/统计区间、指标、图和原工程自检。
- `research/`：训练与数据准备的历史源码归档。完整重训需原M1数据/生成器；运行本包check/demo/predict无需原目录。正式报告以HANDOVER/MODEL_SCOPE为接收入口。

## 本次结论

同模拟器新种子6000笔验收：受控基础基线→v2，AP 0.4323→0.6649，AUC 0.8906→0.9644，完整非PASS召回81.25%→82.95%，Agent不可用时总人工率11.12%→10.82%。AP改善有账户配对bootstrap支持；召回差区间下界为0，不能声称稳定显著提升。S7仍只检出3/18。全量结果见evidence。

`p_b`现为**初始上下文增强的v2模型**，B/C都读取它。没有提供p_bplus，不运行B+。初始上下文来自base_features初始视图；后续客户回应不提前使用。阈值在Validation按“前置人工率+1pp”研究工作点锁定，新验收未重新调参。原“规则率+1pp”预算未满足，不能作为达标结论。模型交付完成不代表真实银行生产部署或真实LLM效果验证。

数据为合成交易。`check`再次执行是确定性回归验收，不是再次进行候选选择或阈值优化。不要根据新holdout结果继续调参再声称它独立；下一轮研究须使用新的未接触验收数据。
