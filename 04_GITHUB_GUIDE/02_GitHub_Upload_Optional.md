# GitHub Upload — Optional

These are useful but not required for a code-only repository.

- `M5/bank_continual_learning_v2/models/` — 390 model artifacts; use Git LFS or Release.
- `M5/official_results/official_1001/` — predictions, Agent JSONs, M6 files; large, use Release.
- `M5/official_datasets/` full CSVs — large; use Release.
- `M6_DELIVERY_V2.zip` and `F5510_Bank_Continual_Learning_V2_Research_Results.zip` — reviewer packages; use Release, not normal Git.
- `02_MY_FINAL_RESEARCH/04_Final_Charts/` — 15 PNGs; small, can be included.
- `02_MY_FINAL_RESEARCH/03_Excel_Results/F5510_V2_Research_Data.xlsx` — 16-sheet summary; optional.
- `03_AGENT_TECHNICAL_DOCUMENTATION/` and `FINAL_HANDOVER.../08_...` — documentation; can be included.
- Three-case ZIP — small supplementary evidence; optional but recommended for audit trail.
- PPT/PDF — optional; use Releases if large.

## Decision rule

If the repository is for code review, include code + README + small configs, and put data/models under Releases. If the repository is the archival record, use Git LFS for all large artifacts and document checksums.
