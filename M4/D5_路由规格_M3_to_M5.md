# D5 · 路由规格说明（M3 → M5）

**交付人**：Member 3（Shangyi LI）
**接收人**：Member 5（Songyue CHUNYU）· Agent 工程与集成
**日期**：2026-11-08
**依据**：M4《Decision & Governance Policy **v1.1**》§3.4.1 / §8.2 / §7.7 / §6.5

---

## 一、最重要的一句：不要重写路由逻辑

**请直接 `import router`（`proto/router.py`），不要在自己模块里再实现一份路由。**

原因很实际：`proto/test_decline_gate.py`（13 条）和 `proto/test_fusion.py`（14 条）
已经把 M4 v1.1 的强制边界用例和融合表钉死。如果你另写一份，两份实现一定漂移，
等到 W7 冻结结果时，无法解释"为什么同一笔交易在不同模块里结论不同"——而这种问题
在答辩现场是致命的。

```python
from router import RouterConfig, State, route, fuse, run_batch, summarize

cfg = RouterConfig(t_low=0.126206, t_high=1.0)   # 阈值来自 M3 的 D2 交付（M3-FREEZE-1）
d = route(row, cfg)                              # 六步路由，命中即停
if d.state is State.REVIEW_AGENT:
    d = fuse(d, agent_output)                     # Agent 结论按 §8.2 叠加
```

---

## 二、你要提供的（输入给 route）

`row` 是一个 dict，只含以下几项（多传无害，路由只读这些）：

| 键 | 类型 | 来源 | 说明 |
|---|---|---|---|
| `p` | float | M3 的校准输出 | **必须已校准**；M4 §3.2 明确"未经校准不得当作概率使用" |
| `total_score` | int | M1 的 `A_v1.2_initial_decisions.csv` | Rule v1.2 分数，阈值 30 |
| `missing_key_fields` | bool | M1 `missing_reasons` 非空即 True | 缺失**不得加分** |
| `cold_start` | bool | `history_txn_count < 20` | `profile_min_history` |
| `account_blocked` / `sanctions_match` / `confirmed_fraud_list_match` | bool | M1 数据字段 | 首轮已批准控制为空，命中走 1b → `REVIEW_HUMAN`（shadow） |

---

## 三、你要返回的（Agent 输出，M4 §7.7）

`fuse()` 只认这些键，**多传的字段不会影响判定**：

```python
{
  "verdict": "supports_pass" | "inconclusive" | "supports_decline" | "failed",
  "strength": "E0" | "E1" | "E2" | "E3",
  "evidence": [{"family": str, "field": str, "value": Any,
                "source_tool": str, "observed_at": str}],
  "exclusion_evidence": [{"type": str, "field": str, "value": Any}],
  "confidence": float,          # 仅排序用，**不是概率**，不参与判定（§8.3）
  "steps_used": int,
  "tool_calls": [str],          # M4 §7.2 的五个工具名
  "early_exit_reason": "evidence_sufficient" | "no_new_info"
                       | "budget_exhausted" | "forced_stop",
  "missing_fields": [str],
}
```

### 三个最容易做错的点

1. **`supports_pass` 没有排除性证据 = 无效。** 判定会落到 `REVIEW_HUMAN`
   （理由码 `pass_without_exclusionary_evidence`）。§8.3 明写"不得在数据缺失时用
   Agent 认为正常作为 PASS 依据"。所以 `exclusion_evidence` 不能空着凑数。
2. **`supports_decline` 永远不会变成 DECLINE。** 它只能升到 `REVIEW_HUMAN`，
   等人工签署。这是 M4 原则二「Agent 是取证者，不是裁判」。
3. **`confidence` 不参与任何判定。** 别把它当概率去和 `T_low` 比——§8.3 禁止。

---

## 四、预算与失败处理

| 项 | 值 | 依据 |
|---|---|---|
| 调查步数上限 | 3 步 | M4 §6.2 / §7.5 |
| 工具调用上限 | 5 次 | 同上 |
| 提前退出 | 出现 P1 证据 / 达到 E3 / 连续两次无新增信息 | §7.5 |
| 超时 | 由你配置，但必须显式记录 | §6.5 `agent_latency_ms` |
| 超时 / 工具失败 / 模型不可用 | **返回 `verdict="failed"`**，路由自动落 `REVIEW_HUMAN` | §8.2 / 原则三 |

**不要自己处理降级。** 传 `failed` 或 `None` 给 `fuse()`，它会转人工。这样降级路径
只有一处实现，测试也覆盖了（`test_fusion.py` F8/F9）。

---

## 五、你必须落盘的审计字段（M4 §6.5）

`Decision.as_row()` 已经按 §6.5 生成，直接写 JSONL 即可。除它之外你还需补三项：

| 字段 | 说明 |
|---|---|
| `agent_latency_ms` | 含工具往返 + 模型耗时 |
| `agent_tools_called` | `router` 会透传 `tool_calls`，但要补每步耗时 |
| `early_exit_reason` | 已透传，用于证明"没有为凑证据多查" |

**这三个字段是 M6 计算运营影响的输入，也是证明"人工负荷没有增加"的关键证据。**

---

## 六、我这边提供、你需要消费的两个东西

| 文件 | 内容 | 用途 |
|---|---|---|
| `results_m1/report_artifacts.json` → `t_low_by_model` | B=0.129458 / B+=0.126206（LightGBM 冻结版） | 配置 `RouterConfig.t_low` |
| `results_m1/threshold_sensitivity.md` 第五节 | T_low × escalation 鲁棒性表 | 你实测出 escalation 率后，按规则回填最终 T_low |

### T_low 的选定规则（先照这个配，别等）

> 取**满足 `1.0pp / 灰区比例 ≥ 实测 escalation 率` 的最低 T_low**；
> 若 escalation 还没测出来或 >70%，就取 **q0.95**（对任意 escalation 都达标）。

M4 v1.1 §6.2 把人工预算定为「规则基线 + 1.0pp」，而**Agent 转人工也计入该预算**。
所以你的 escalation 率直接决定 T_low 能放多低——这是你我都需要对齐的唯一变量。

---

## 七、我们之间的接口自检清单

- [ ] `import router` 而不是重写路由
- [ ] `p` 是校准后的概率（不是原始 `predict_proba`）
- [ ] 规则命中的交易**不送 Agent**（`route()` 已保证，但别在调用前又自己塞一遍）
- [ ] `verdict="failed"` 时不要自己转人工，交给 `fuse()`
- [ ] 审计字段含 `agent_latency_ms` / `agent_tools_called` / `early_exit_reason`
- [ ] 记录 escalation 率（灰区中转 `REVIEW_HUMAN` 的比例），反馈给 M3 与 M4
- [ ] 跑一次 `python test_decline_gate.py && python test_fusion.py`，27 条应全绿

---

## 八、我这边的验收产物（供你复用）

| 文件 | 说明 |
|---|---|
| `proto/router.py` | 路由 + 融合的唯一实现 |
| `proto/test_decline_gate.py` | 13 条：M4 §3.3 强制边界用例 + 阈值守卫 |
| `proto/test_fusion.py` | 14 条：M4 §8.2 融合表 + 非灰区不可被改写 |
| `proto/test_decline_gate.py` 输出 | 报告 Limitations 的现成口径 |
