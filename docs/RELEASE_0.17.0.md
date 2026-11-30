# StratFlow v0.17.0 — Workspace Consolidation

## Changes

- Four primary dashboard pages: **Time-Series Construction**,
  **Research & Experimentation**, **Model Evaluation**, and **Anomaly Detection**.
- Consolidated anomaly and RAG/anomaly-RAG into a single detector page, keeping
  the numerical and prompt catalogue services intact.
- Removed duplicate Streamlit tabs for resampling/contraction, monitoring and
  RL experimentation; their reusable numerical, monitoring and RL modules remain.
- Added `ResearchService` and `ModelEvaluationService` with isolated business
  logic, deterministic research masks, common holdout comparisons, labelled
  detector scoring, explicit financial resampling rules, and drift reporting.
- Added an immutable SQLite audit option for model-evaluation evidence.
- Added a shared chart component and UI result invalidation when data or method
  settings change; stale results are no longer presented as current.
- All agent definitions and prompt YAMLs remain under `llm_config/`; system,
  UI and environment configuration remains under `config/`.
- Fixed the project-packaging script to include the entire `llm_config/` tree.
- Preserved the existing construction graph, two human approval gates, RL mode,
  LLM injection, database schema and time-series history.

## Testing caveats

This environment runs Python 3.13, whereas StratFlow explicitly requires
Python 3.11. Service checks and wheel packaging were performed with the Python
version guard bypassed *for the build only*. Live LangGraph, Qdrant, LiteLLM
and Streamlit workflows still require an environment with all declared runtime
dependencies installed. No provider connection or genuine RL policy was tested
as part of this offline cleanup.

See [WORKSPACES_0.17.0.md](WORKSPACES_0.17.0.md) for migration and API guidance.
