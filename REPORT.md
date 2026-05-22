# Gemini 3.5 Flash Benchmark Report

## 1) Executive Summary

This report summarizes the benchmark performance of `google/gemini-3.5-flash` across four task categories in `autoEval`.

- Benchmark date: **May 21, 2026 (UTC)**
- Total evaluated samples: **36**
- Total correct: **3**
- Overall accuracy: **8.3%**
- Weighted average latency: **9,442.19 ms**
- Total tokens: **9,519** (`2,553` input + `6,966` output)
- Recorded cost: **$0.00** (pricing entry missing for this model in `data/pricing.yaml`)

Primary outcome: the model shows weak reliability on reasoning, coding, and writing tasks in this setup, with partial success only in basic tool-use scenarios.

## 2) Scope and Method

The evaluation used completed runs for four task categories:

- `reasoning_gsm8k_mini`
- `coding_humaneval_mini`
- `writing_judge`
- `tool_use_basic`

Each task bundle includes `summary.json` and `results.csv`. Metrics in this report are aggregated from those artifacts.

## 3) Per-Task Results

| Task | Samples | Correct | Accuracy | Avg Latency (ms) | Input Tokens | Output Tokens | Total Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| reasoning_gsm8k_mini | 10 | 0 | 0.0% | 4,830.01 | 597 | 1,875 | 2,472 |
| coding_humaneval_mini | 10 | 0 | 0.0% | 6,466.02 | 595 | 2,487 | 3,082 |
| writing_judge | 8 | 0 | 0.0% | 9,360.87 | 220 | 2,447 | 2,667 |
| tool_use_basic | 8 | 3 | 37.5% | 19,008.94 | 1,141 | 157 | 1,298 |
| **Total / Weighted** | **36** | **3** | **8.3%** | **9,442.19** | **2,553** | **6,966** | **9,519** |

## 4) Latency Profile

- Fastest observed sample: **2,546.18 ms** (reasoning task)
- Slowest observed sample: **25,397.56 ms** (tool-use task)
- Tool-use latency is the dominant tail and is ~3.9x reasoning average latency.

## 5) Observations

1. Reasoning and coding failed to produce any correct answers in this run set (`0/20` combined).
2. Writing quality judge tasks also scored `0/8`, indicating a severe alignment gap with expected rubric output.
3. Tool-use performance was non-zero (`3/8`), but with high latency and repeated step-limit failures in prior single-sample runs.
4. Cost reporting is incomplete because pricing for `google/gemini-3.5-flash` is not present in local pricing config.

## 6) Risks and Validity Notes

- These results are valid for the configured prompts, limits, and harness behavior used on **May 21, 2026**.
- They should not be generalized to all Gemini 3.5 Flash use cases without rerunning:
  - with updated prompts,
  - with revised tool-call step budgets,
  - and with cost mapping fixed.

## 7) Recommended Next Steps

1. Add pricing for `google/gemini-3.5-flash` in your benchmark pricing config to enable true cost analysis.
2. Increase tool-use max steps (or improve planner prompts) and re-benchmark tool tasks.
3. Run a side-by-side A/B against at least one baseline model on the exact same 36 samples.
4. Add error taxonomy fields (timeout, step-limit, format-fail, wrong-answer) for deeper failure analysis.
5. Re-run full suite after prompt and harness adjustments; compare deltas in accuracy/latency/cost.

## 8) Artifacts Included

The downloadable artifact package should include:

- `gemini35flash_all_tasks_report.json` (cross-task aggregate)
- `reasoning_gsm8k_mini/summary.json`
- `reasoning_gsm8k_mini/results.csv`
- `coding_humaneval_mini/summary.json`
- `coding_humaneval_mini/results.csv`
- `writing_judge/summary.json`
- `writing_judge/results.csv`
- `tool_use_basic/summary.json`
- `tool_use_basic/results.csv`
