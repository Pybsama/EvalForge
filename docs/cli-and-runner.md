# Runner, Reporting, CLI, and Offline Benchmarks

EvalForge provides a deterministic, offline multi-dimension runner, JSON/Markdown report
formatters, a standard-library CLI, and an offline benchmark suite covering all six dimensions.

## Python Runner API

- `evaluate_trace(trace, scenario, *, case_id=None, evaluated_at=None)`: evaluates one
  in-memory trace/scenario pair across all six dimensions independently.
- `evaluate_cases(cases, *, evaluated_at=None)`: evaluates a sequence of `TraceScenarioPair` or
  `(Trace, BenchmarkScenario)` pairs in deterministic input order.
- `evaluate_files(scenario_path, trace_path, *, case_id=None, evaluated_at=None)`: loads and
  evaluates one scenario JSON file and one trace JSON file.
- `evaluate_jsonl(scenarios, traces_jsonl_path, *, evaluated_at=None)`: streams a JSONL trace
  file line-by-line against a `scenario_id -> BenchmarkScenario` mapping.
- `evaluate_manifest(manifest_path, *, evaluated_at=None)`: evaluates all cases declared in a
  `BenchmarkManifest` JSON file.

## Report Formatting

- `format_report_json(report)`: deterministic JSON serialization with `allow_nan=False`.
- `format_report_markdown(report)`: deterministic Markdown report listing all six dimensions
  independently without a composite reliability score.

## CLI Usage

```shell
evalforge validate --manifest benchmarks/manifest.json
evalforge validate --benchmarks benchmarks --traces benchmarks/traces.jsonl
evalforge run --manifest benchmarks/manifest.json --format markdown
evalforge run --benchmarks benchmarks --traces benchmarks/traces.jsonl --format json --output report.json
evalforge run --scenario benchmarks/task_completion/weather-chennai-convert-001.json --trace tests/fixtures/weather_trace.json
```

You can also invoke the CLI via `python -m evalforge`.

`validate --traces` checks every nonblank line. Each invalid trace is reported on stderr
with its file path and one-based line number. With `--benchmarks`, validation also checks
each trace against its scenario. Warnings from valid traces still appear on stdout even
if other lines fail. The Python iterator `iter_traces_jsonl` still stops at the first error.

Exit codes:
- `0`: validation succeeded, or all run cases have `status == "evaluated"`.
- `1`: `run` completed with one or more `validation_error` or `execution_error` cases.
- `2`: invalid CLI arguments, unreadable files, or validation errors (including invalid JSONL lines).
