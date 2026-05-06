# AgentDrift

Trajectory-aware regression testing for LLM agents. AgentDrift compares a live
agent execution against a frozen *golden trace* on the same task and decides
whether the new run has drifted meaningfully from the reference behavior.

This repository contains the source code, the GAIA task subset, and the LaTeX
report for the CS 527 (UIUC) final project, Group 32.

## Layout

```
agentdrift/        Python package: drift score, threshold, runner, gateway
  adapters/        Smolagents adapter (the harness used in the evaluation)
scripts/           Analysis, plotting, and labeling tools
tests/             Unit tests for the score and perturbation modules
data/tasks.json    50-task GAIA subset used by the evaluation
report/            LaTeX report (sigconf, acmart) and figures
```

## Drift score

For a golden trace `T_g` and a variant trace `T_v`,

```
Δ(T_g, T_v) = α · D_action(T_g, T_v) + (1 − α) · D_thought(T_g, T_v)
```

with `α = 0.5` by default. `D_action` is the normalized Levenshtein distance
over a canonical 8-token action vocabulary (`search`, `web`, `code`, `view`,
`edit`, `bash`, `final_answer`, `other`). `D_thought` is a Needleman–Wunsch
alignment of OpenAI `text-embedding-3-small` embeddings of each thought block,
with cell cost `1 − cos(u, v)` and gap penalty `1`.

A per-task adaptive threshold

```
τ_adapt(task) = max(τ_min, μ_self + k · σ_self)
```

is fit from `r = 3` repeats of the unperturbed (golden) configuration, with
`τ_min = 0.10` and `k = 1.5`. The construction follows the flaky-test noise
modelling tradition: alarms fire only above the variance band of the
unperturbed configuration.

## Install

Python 3.10+ recommended.

```
pip install -r requirements.txt
cp .env.example .env  # fill in keys
```

`.env` keys:

- `OPENAI_API_KEY` — embeddings (`text-embedding-3-small`) and the agent LLM
  when not using a gateway.
- `RESPAN_AI_API_KEY`, `RESPAN_AI_BASE_URL` — optional, if routing the agent
  through a gateway.
- `HUGGINGFACE_TOKEN` — for downloading the GAIA validation set.

## Quick start

Run the full grid (50 tasks × 5 configurations × 3 repeats) and emit traces:

```
python -m agentdrift run --tasks data/tasks.json --store ./traces --repeats 3 --workers 4
```

Score a single pair:

```
python -m agentdrift score \
    --task-id <id> --config-a golden --run-a 0 --config-b drop_be_concise --run-b 0
```

Build the per-task results file and the adaptive thresholds:

```
python -m agentdrift analyze   --out results.json
python -m agentdrift threshold --results results.json --out thresholds.json --k 1.5
```

## Reproducing the report numbers

The five non-plot tables and figures in the report come from these scripts in
`scripts/`:

- `analyze_labels.py` — AUC / Cohen's *d* of drift and baselines on the
  hand-labeled subset.
- `drift_failure_corr.py` + `plot_drift_failure.py` — RQ1 per-configuration
  failure-prediction analysis.
- `plot_handlabel_drift.py` — drift distribution on hand labels (Figure F3).
- `plot_cross_model.py` — RQ3 cross-grid analysis on
  `swap_tool_descriptions`.
- `k_sweep.py` + `plot_recall_fp.py` — adaptive-threshold sensitivity sweep.

The labeling tools (`label_pairs.py`, `label_pairs_v2.py`) drive the
side-by-side review used to produce the 50 hand labels.

## Tests

```
pytest
```

## License

Academic work; not licensed for redistribution.
