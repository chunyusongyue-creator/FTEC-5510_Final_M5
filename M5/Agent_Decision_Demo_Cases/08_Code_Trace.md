# Code Trace

| Capability | File | Function | Line | Input | Output | Run evidence |
|---|---|---|---:|---|---|---|
| Agent initialization | `M5\m5_agent.py` | `InvestigationAgent.__init__` | 50 | planner, registry, config | agent | Used in all three cases |
| Initial transaction context | `M5\m5_tools.py` | `public_transaction` | 222 | pipeline row | public transaction fields | Used in all three cases |
| Tool selection / final LLM request | `M5\grayzone_learning\runner.py` | `Planner.decide` | 143 | state, timeout | tool/finish JSON; request payload | Used in all three cases |
| Tool execution | `M5\m5_tools.py` | `ToolRegistry.run` | 126 | tool, context | ToolObservation | Used in all three cases |
| Observations construction | `M5\m5_tools.py` | `ToolObservation.to_prompt` | 88 | ToolObservation | LLM observation dict | Used in all three cases |
| Opt2 evidence compression | `M5\d_final_feedback\token_opt.py` | `pack_observations` | 147 | observations | compressed observations | Used in all three cases |
| Behaviour statistics (post-hoc only) | `M5\d_final_feedback\v1_stats.py` | `summarize` | 56 | observations, context | behaviour summary; NOT in original context | Post-hoc only; explicit NOT_IN_ORIGINAL_CONTEXT |
| Structured response parsing | `M5\m5_llm.py` | `OpenAICompatiblePlanner._parse_json_object` | 98 | raw content | dict | Used in all three cases |
| Evidence reference check | `M5\m5_agent.py` | `InvestigationAgent._final` | 360 | plan, evidence | validated output | Used in all three cases |
| Verdict downgrade / reference label | `M5\grayzone_learning\runner.py` | `reference` | 204 | final output | reference label | Used in all three cases |
