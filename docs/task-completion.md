# Task Completion

The task-completion evaluator deterministically evaluates `scenario.expected_outcome.response`
against `trace.final_response` and observed successful tool results. It is fully offline,
provider-neutral, and does not use an LLM judge.

## Metrics

- `required_field_coverage`: `required_fields` present and non-null in `final_response.data` /
  `len(required_fields)`.
- `required_phrase_coverage`: `required_phrases` found as case-sensitive literal substrings in
  `final_response.text` / `len(required_phrases)`.
- `outcome_check_accuracy`: passed `exact_checks`, `numeric_checks` (inclusive `Decimal` tolerance) and
  `required_facts` (observed successful tool result `source_path` matching `final_response.data`
  `response_path`) / evaluated checks.

A zero denominator produces `score: null`.

## Exact value checks

For a task that returns a status and a list of items, a scenario can include this fragment:

```json
{
  "expected_outcome": {
    "response": {
      "exact_checks": [
        {"path": "/status", "expected": "complete"},
        {"path": "/items/0/available", "expected": true}
      ]
    }
  }
}
```

Each path is a JSON Pointer relative to `final_response.data`. For
`{"status": "complete", "items": [{"available": 1}]}`, the first check passes and the
second fails because a number differs from a boolean. Each check counts once in
`outcome_check_accuracy`. Omitting `exact_checks` adds no checks.

Objects must have the same keys and values, regardless of key order. Arrays must match
in order. The same JSON type rules apply recursively. Numbers compare by value without
tolerance. An expected `null` matches only an explicit `null` at the requested path.

## Partial traces and missing data

- If `trace.final_response` is `None` in a `partial` trace, response checks are not evaluated
  (`status="not_evaluated"`).
- If `trace.final_response` is `None` in a `complete` trace with outcome checks,
  `missing_final_response` is emitted and checks fail (`0.0`).
- For `required_facts`, missing/failed tool calls in `partial` traces or ambiguous multi-operation /
  untagged tool matches are excluded from `outcome_check_accuracy` and recorded in
  `not_evaluated_reasons`.

## Findings

- `missing_final_response` (`error`): `complete` trace lacks `final_response`.
- `missing_required_field` (`error`): required field is absent or `null`.
- `missing_required_phrase` (`error`): required literal phrase is absent from `final_response.text`.
- `missing_exact_value` (`error`): the exact check's path is absent from `final_response.data`.
- `exact_value_mismatch` (`error`): the path exists but its value differs from the expectation.
- `numeric_check_failed` (`error`): numeric value is missing, non-numeric, or outside tolerance.
- `required_fact_mismatch` (`error`): `final_response.data` differs from observed tool result fact.
- `missing_fact_source` (`error` or `warning`): source tool result is missing/failed or ambiguous.

## Example

```python
from evalforge import evaluate_task_completion, load_benchmark, load_trace

scenario = load_benchmark("benchmarks/task_completion/weather-chennai-convert-001.json")
trace = load_trace("tests/fixtures/weather_trace.json", scenario=scenario)
result = evaluate_task_completion(trace, scenario)

print(result.model_dump_json(indent=2))
```
