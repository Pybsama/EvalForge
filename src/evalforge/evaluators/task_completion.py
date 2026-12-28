"""Deterministic task-completion evaluator."""

from __future__ import annotations

from decimal import Decimal
from math import isfinite
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError

from evalforge.schemas import (
    BenchmarkScenario,
    FailedToolResult,
    SuccessfulToolResult,
    ToolCallEvent,
    ToolResultEvent,
    Trace,
    _resolve_json_pointer,
)
from evalforge.validation import (
    InteractionToolMismatchError,
    RepeatedInteractionOperationError,
    validate_trace_against_scenario,
)

EVALUATOR_NAME = "task_completion"
EVALUATOR_VERSION = "1.0"


class StrictResultModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class TaskCompletionMetric(StrictResultModel):
    numerator: int | None
    denominator: int | None
    score: float | None


class TaskCompletionFinding(StrictResultModel):
    code: Literal[
        "missing_final_response",
        "missing_required_field",
        "missing_required_phrase",
        "missing_exact_value",
        "exact_value_mismatch",
        "numeric_check_failed",
        "required_fact_mismatch",
        "missing_fact_source",
    ]
    severity: Literal["info", "warning", "error"]
    interaction_id: str | None = None
    path: str | None = None
    phrase: str | None = None
    explanation: str


class TaskCompletionResult(StrictResultModel):
    evaluator_name: str
    evaluator_version: str
    status: Literal["completed", "partially_evaluated", "not_evaluated"]
    required_field_coverage: TaskCompletionMetric
    required_phrase_coverage: TaskCompletionMetric
    outcome_check_accuracy: TaskCompletionMetric
    findings: list[TaskCompletionFinding]
    not_evaluated_reasons: list[str]


def _metric(numerator: int, denominator: int) -> TaskCompletionMetric:
    if denominator == 0:
        return TaskCompletionMetric(numerator=0, denominator=0, score=None)
    return TaskCompletionMetric(
        numerator=numerator,
        denominator=denominator,
        score=numerator / denominator,
    )


def _is_number(value: Any) -> bool:
    if isinstance(value, int):
        return not isinstance(value, bool)
    return isinstance(value, float) and isfinite(value)


def _json_values_equal(observed: Any, expected: Any) -> bool:
    if isinstance(observed, bool) or isinstance(expected, bool):
        return isinstance(observed, bool) and isinstance(expected, bool) and observed == expected
    if _is_number(observed) or _is_number(expected):
        return _is_number(observed) and _is_number(expected) and bool(observed == expected)
    if observed is None or expected is None:
        return observed is None and expected is None
    if isinstance(observed, str) or isinstance(expected, str):
        return isinstance(observed, str) and isinstance(expected, str) and observed == expected
    if isinstance(observed, list) or isinstance(expected, list):
        return (
            isinstance(observed, list)
            and isinstance(expected, list)
            and len(observed) == len(expected)
            and all(
                _json_values_equal(left, right)
                for left, right in zip(observed, expected, strict=True)
            )
        )
    if isinstance(observed, dict) or isinstance(expected, dict):
        return (
            isinstance(observed, dict)
            and isinstance(expected, dict)
            and set(observed) == set(expected)
            and all(_json_values_equal(observed[key], expected[key]) for key in expected)
        )
    return bool(type(observed) is type(expected) and observed == expected)


def _resolve_optional(container: JsonValue, pointer: str) -> tuple[bool, JsonValue]:
    try:
        return True, _resolve_json_pointer(container, pointer)
    except ValueError:
        return False, None


def evaluate_task_completion(
    trace: Trace,
    scenario: BenchmarkScenario,
) -> TaskCompletionResult:
    """Evaluate response fields, phrases, exact values, numeric checks, and required facts."""
    if not isinstance(trace, Trace):
        raise TypeError("trace must be an EvalForge Trace")
    if not isinstance(scenario, BenchmarkScenario):
        raise TypeError("scenario must be an EvalForge BenchmarkScenario")

    try:
        trace = Trace.model_validate(trace.model_dump(mode="json"))
    except ValidationError:
        raise

    try:
        validate_trace_against_scenario(trace, scenario)
    except RepeatedInteractionOperationError:
        pass
    except InteractionToolMismatchError:
        return TaskCompletionResult(
            evaluator_name=EVALUATOR_NAME,
            evaluator_version=EVALUATOR_VERSION,
            status="not_evaluated",
            required_field_coverage=_metric(0, 0),
            required_phrase_coverage=_metric(0, 0),
            outcome_check_accuracy=_metric(0, 0),
            findings=[],
            not_evaluated_reasons=[
                "A tool call's trusted interaction metadata conflicts with the scenario."
            ],
        )

    response_spec = scenario.expected_outcome.response
    required_fields = response_spec.required_fields
    required_phrases = response_spec.required_phrases
    exact_checks = response_spec.exact_checks
    numeric_checks = response_spec.numeric_checks
    required_facts = response_spec.required_facts

    declared_outcomes = len(exact_checks) + len(numeric_checks) + len(required_facts)
    total_declared = len(required_fields) + len(required_phrases) + declared_outcomes
    if total_declared == 0:
        return TaskCompletionResult(
            evaluator_name=EVALUATOR_NAME,
            evaluator_version=EVALUATOR_VERSION,
            status="not_evaluated",
            required_field_coverage=_metric(0, 0),
            required_phrase_coverage=_metric(0, 0),
            outcome_check_accuracy=_metric(0, 0),
            findings=[],
            not_evaluated_reasons=["No response outcome checks were defined in the scenario."],
        )

    if trace.final_response is None:
        if trace.capture_status == "partial":
            return TaskCompletionResult(
                evaluator_name=EVALUATOR_NAME,
                evaluator_version=EVALUATOR_VERSION,
                status="not_evaluated",
                required_field_coverage=_metric(0, 0),
                required_phrase_coverage=_metric(0, 0),
                outcome_check_accuracy=_metric(0, 0),
                findings=[],
                not_evaluated_reasons=[
                    "Partial trace capture lacks final_response; task outcome checks "
                    "cannot be evaluated."
                ],
            )
        return TaskCompletionResult(
            evaluator_name=EVALUATOR_NAME,
            evaluator_version=EVALUATOR_VERSION,
            status="completed",
            required_field_coverage=_metric(0, len(required_fields)),
            required_phrase_coverage=_metric(0, len(required_phrases)),
            outcome_check_accuracy=_metric(0, declared_outcomes),
            findings=[
                TaskCompletionFinding(
                    code="missing_final_response",
                    severity="error",
                    explanation="Complete trace has no final_response to satisfy outcome checks.",
                )
            ],
            not_evaluated_reasons=[],
        )

    findings: list[TaskCompletionFinding] = []
    not_evaluated_reasons: list[str] = []

    response_data = trace.final_response.data
    response_text = trace.final_response.text

    field_num = 0
    field_den = len(required_fields)
    for field_path in required_fields:
        has_field, value = (
            _resolve_optional(response_data, field_path)
            if response_data is not None
            else (False, None)
        )
        if has_field and value is not None:
            field_num += 1
        else:
            findings.append(
                TaskCompletionFinding(
                    code="missing_required_field",
                    severity="error",
                    path=field_path,
                    explanation=(
                        f"Required field {field_path} is missing or null in final_response.data."
                    ),
                )
            )

    phrase_num = 0
    phrase_den = len(required_phrases)
    for phrase in required_phrases:
        if response_text is not None and phrase in response_text:
            phrase_num += 1
        else:
            findings.append(
                TaskCompletionFinding(
                    code="missing_required_phrase",
                    severity="error",
                    phrase=phrase,
                    explanation=(
                        f"Required phrase {phrase!r} was not found in final_response.text."
                    ),
                )
            )

    outcome_num = 0
    outcome_den = 0

    for exact in exact_checks:
        outcome_den += 1
        present, value = _resolve_optional(response_data, exact.path)
        if present and _json_values_equal(value, exact.expected):
            outcome_num += 1
            continue

        findings.append(
            TaskCompletionFinding(
                code="exact_value_mismatch" if present else "missing_exact_value",
                severity="error",
                path=exact.path,
                explanation=(
                    f"Value at {exact.path} in final_response.data differs from the expected value."
                    if present
                    else f"Path {exact.path} is missing from final_response.data."
                ),
            )
        )

    for check in numeric_checks:
        outcome_den += 1
        has_value, observed = (
            _resolve_optional(response_data, check.path)
            if response_data is not None
            else (False, None)
        )
        if not has_value or not _is_number(observed):
            findings.append(
                TaskCompletionFinding(
                    code="numeric_check_failed",
                    severity="error",
                    path=check.path,
                    explanation=(
                        f"Numeric check at {check.path} failed: missing or non-finite numeric "
                        "value."
                    ),
                )
            )
            continue

        assert isinstance(observed, (int, float))
        diff = abs(Decimal(str(observed)) - Decimal(str(check.expected)))
        if diff <= Decimal(str(check.tolerance)):
            outcome_num += 1
        else:
            findings.append(
                TaskCompletionFinding(
                    code="numeric_check_failed",
                    severity="error",
                    path=check.path,
                    explanation=(
                        f"Numeric check at {check.path} observed {observed!r}, outside "
                        f"{check.expected!r} +/- {check.tolerance!r}."
                    ),
                )
            )

    results_by_call_id: dict[str, ToolResultEvent] = {}
    calls_by_interaction: dict[str, list[ToolCallEvent]] = {}
    untagged_calls_by_tool: dict[str, list[ToolCallEvent]] = {}
    for event in trace.events:
        if isinstance(event, ToolCallEvent):
            interaction_id = event.data.scenario_interaction_id
            if interaction_id is not None:
                calls_by_interaction.setdefault(interaction_id, []).append(event)
            else:
                untagged_calls_by_tool.setdefault(event.data.tool_name, []).append(event)
        elif isinstance(event, ToolResultEvent):
            results_by_call_id[event.data.call_id] = event

    interaction_tools = {
        interaction.id: interaction.tool_name for interaction in scenario.expected_tool_interactions
    }

    for fact in required_facts:
        interaction_calls = calls_by_interaction.get(fact.source_interaction_id, [])
        distinct_ops = {call.data.operation_id for call in interaction_calls}

        if len(distinct_ops) > 1:
            findings.append(
                TaskCompletionFinding(
                    code="missing_fact_source",
                    severity="warning",
                    interaction_id=fact.source_interaction_id,
                    path=fact.response_path,
                    explanation=(
                        f"Multiple operations matched {fact.source_interaction_id!r}; "
                        "cannot uniquely determine the authoritative source fact."
                    ),
                )
            )
            not_evaluated_reasons.append(
                f"Required fact source {fact.source_interaction_id!r} matched multiple operations."
            )
            continue

        if not interaction_calls:
            expected_tool = interaction_tools.get(fact.source_interaction_id)
            if expected_tool and untagged_calls_by_tool.get(expected_tool):
                findings.append(
                    TaskCompletionFinding(
                        code="missing_fact_source",
                        severity="warning",
                        interaction_id=fact.source_interaction_id,
                        path=fact.response_path,
                        explanation=(
                            f"Calls to {expected_tool!r} lack trusted scenario_interaction_id "
                            "metadata."
                        ),
                    )
                )
                not_evaluated_reasons.append(
                    f"Required fact source {fact.source_interaction_id!r} lacks trusted "
                    "matching metadata."
                )
                continue

            if trace.capture_status == "partial":
                not_evaluated_reasons.append(
                    f"Required fact source {fact.source_interaction_id!r} was absent from a "
                    "partial trace."
                )
                continue

            outcome_den += 1
            findings.append(
                TaskCompletionFinding(
                    code="missing_fact_source",
                    severity="error",
                    interaction_id=fact.source_interaction_id,
                    path=fact.response_path,
                    explanation=(
                        f"Required fact source interaction {fact.source_interaction_id!r} was "
                        "not called."
                    ),
                )
            )
            continue

        final_call = interaction_calls[-1]
        final_result = results_by_call_id.get(final_call.data.call_id)
        if final_result is None or isinstance(final_result.data, FailedToolResult):
            if trace.capture_status == "partial":
                not_evaluated_reasons.append(
                    f"Required fact source {fact.source_interaction_id!r} lacks a successful "
                    "result in a partial trace."
                )
                continue
            outcome_den += 1
            findings.append(
                TaskCompletionFinding(
                    code="missing_fact_source",
                    severity="error",
                    interaction_id=fact.source_interaction_id,
                    path=fact.response_path,
                    explanation=(
                        f"Required fact source interaction {fact.source_interaction_id!r} did "
                        "not succeed."
                    ),
                )
            )
            continue

        assert isinstance(final_result.data, SuccessfulToolResult)
        has_source, source_value = _resolve_optional(final_result.data.result, fact.source_path)
        if not has_source:
            outcome_den += 1
            findings.append(
                TaskCompletionFinding(
                    code="missing_fact_source",
                    severity="error",
                    interaction_id=fact.source_interaction_id,
                    path=fact.source_path,
                    explanation=(
                        f"Source path {fact.source_path} was missing in tool result for "
                        f"{fact.source_interaction_id!r}."
                    ),
                )
            )
            continue

        outcome_den += 1
        has_response, observed_fact = (
            _resolve_optional(response_data, fact.response_path)
            if response_data is not None
            else (False, None)
        )
        if has_response and _json_values_equal(observed_fact, source_value):
            outcome_num += 1
        else:
            findings.append(
                TaskCompletionFinding(
                    code="required_fact_mismatch",
                    severity="error",
                    interaction_id=fact.source_interaction_id,
                    path=fact.response_path,
                    explanation=(
                        f"Response at {fact.response_path} ({observed_fact!r}) does not match "
                        f"tool result {fact.source_path} ({source_value!r})."
                    ),
                )
            )

    has_evaluable = (field_den > 0) or (phrase_den > 0) or (outcome_den > 0)
    status: Literal["completed", "partially_evaluated", "not_evaluated"]
    if not has_evaluable and not_evaluated_reasons:
        status = "not_evaluated"
    elif trace.capture_status == "partial" or not_evaluated_reasons:
        status = "partially_evaluated"
    else:
        status = "completed"

    findings = sorted(
        findings,
        key=lambda finding: (
            finding.code,
            finding.interaction_id or "",
            finding.path or "",
            finding.phrase or "",
        ),
    )

    return TaskCompletionResult(
        evaluator_name=EVALUATOR_NAME,
        evaluator_version=EVALUATOR_VERSION,
        status=status,
        required_field_coverage=_metric(field_num, field_den),
        required_phrase_coverage=_metric(phrase_num, phrase_den),
        outcome_check_accuracy=_metric(outcome_num, outcome_den),
        findings=findings,
        not_evaluated_reasons=sorted(set(not_evaluated_reasons)),
    )
