# Reproduction Limitations

- **Online Agent output is not deterministically reproducible.** LLM decoding can vary; the formal 1,191 JSONs are the frozen reference, not a live reproducibility guarantee.
- **Data/models are large.** Code-only repository cannot reproduce formal metrics without the external data, 390 model artifacts, 1,191 Agent records and M3 initial model.
- **D3 Agent is not run.** D3 has ML evaluation; no full D3 Agent investigation.
- **Historical Safety Verdict is not recoverable.** Formal JSON lacks structured verdict/override/cited IDs; strict Safety Verdict accuracy cannot be computed.
- **Simulated human/feedback.** 80/70/10 adoption and QC are simulation, not real bank employee behavior or deployed label QA.
- **M6 FP/FN scenario file seed label is not stored.** Its counts cannot be treated as five-seed aggregate without recomputation.
- **Three cases are supplementary.** They must not be used to estimate overall accuracy, degradation rate, or production performance.
- **Team ownership.** M1–M4/MCP materials may not be yours to publish; confirm permission before GitHub upload.
