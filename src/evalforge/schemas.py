"""Versioned Pydantic models for benchmark scenarios and execution traces."""

from __future__ import annotations

import json
from collections.abc import Mapping
from math import isfinite
from typing import Annotated, Any, Literal, TypeAlias, cast

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    field_validator,
    model_validator,
)

SCHEMA_VERSION = "1.0"
MAX_TRACE_BYTES = 5 * 1024 * 1024
MAX_SCENARIO_BYTES = 1024 * 1024
MAX_EVENT_COUNT = 10_000
MAX_EVENT_DATA_BYTES = 256 * 1024
MAX_JSON_DEPTH = 32

Identifier: TypeAlias = Annotated[StrictStr, Field(min_length=1, max_length=128)]
JsonPointer: TypeAlias = Annotated[StrictStr, Field(max_length=1024)]
NonEmptyText: TypeAlias = Annotated[StrictStr, Field(min_length=1, max_length=4096)]
FiniteNumber: TypeAlias = StrictInt | StrictFloat


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, validate_default=True)


def _json_depth(value: object) -> int:
    maximum = 0
    pending: list[tuple[object, int]] = [(value, 1)]
    while pending:
        current, depth = pending.pop()
        maximum = max(maximum, depth)
        if isinstance(current, Mapping):
            pending.extend((child, depth + 1) for child in current.values())
        elif isinstance(current, (list, tuple)):
            pending.extend((child, depth + 1) for child in current)
    return maximum


def _json_bytes(value: object, *, label: str) -> int:
    try:
        encoded = json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError, RecursionError, UnicodeEncodeError) as exc:
        raise ValueError(f"{label} must contain only finite JSON values") from exc
    return len(encoded)


def _validate_timestamp(value: str | None) -> str | None:
    if value is None:
        return None
    from datetime import datetime

    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("timestamp must be ISO 8601") from exc
    if parsed.tzinfo is None:
        raise ValueError("timestamp must include a timezone")
    return value


def _validate_object_schema(value: dict[str, JsonValue]) -> dict[str, JsonValue]:
    return _validate_argument_schema(value, path="$", is_root=True)


def _parse_json_pointer(value: str) -> tuple[str, ...]:
    if not value.startswith("/"):
        raise ValueError("JSON Pointer must start with '/'")
    tokens = value[1:].split("/")
    decoded: list[str] = []
    for token in tokens:
        result: list[str] = []
        index = 0
        while index < len(token):
            char = token[index]
            if char != "~":
                result.append(char)
                index += 1
                continue
            if index + 1 >= len(token) or token[index + 1] not in "01":
                raise ValueError("JSON Pointer contains an invalid '~' escape")
            result.append("~" if token[index + 1] == "0" else "/")
            index += 2
        decoded.append("".join(result))
    return tuple(decoded)


def _validate_json_pointer(value: str) -> str:
    _parse_json_pointer(value)
    return value


def _is_canonical_array_index(token: str) -> bool:
    return token == "0" or (
        bool(token) and token[0] in "123456789" and token.isascii() and token.isdecimal()
    )


def _resolve_json_pointer(value: JsonValue, pointer: str) -> JsonValue:
    current = value
    for token in _parse_json_pointer(pointer):
        if isinstance(current, dict) and token in current:
            current = current[token]
        elif isinstance(current, list) and _is_canonical_array_index(token):
            index = int(token)
            if index >= len(current):
                raise ValueError(f"JSON Pointer {pointer!r} does not exist in expected result")
            current = current[index]
        else:
            raise ValueError(f"JSON Pointer {pointer!r} does not exist in expected result")
    return current


def _is_array_schema(schema: Mapping[str, Any]) -> bool:
    return schema.get("type") == "array" or (
        schema.get("type") is None
        and any(keyword in schema for keyword in ("items", "minItems", "maxItems"))
    )


def _is_object_schema(schema: Mapping[str, Any]) -> bool:
    return schema.get("type") == "object" or (
        schema.get("type") is None
        and any(keyword in schema for keyword in ("properties", "required", "additionalProperties"))
    )


def _resolve_schema_pointer(
    schema: Mapping[str, Any],
    pointer: str,
) -> tuple[tuple[str | None, ...], Mapping[str, Any]]:
    current: Mapping[str, Any] = schema
    pattern: list[str | None] = []
    for token in _parse_json_pointer(pointer):
        if _is_array_schema(current):
            if not _is_canonical_array_index(token):
                raise ValueError(f"numeric tolerance path does not resolve: {pointer}")
            pattern.append(None)
            child = current.get("items")
        elif _is_object_schema(current):
            pattern.append(token)
            properties = current.get("properties")
            child = properties.get(token) if isinstance(properties, dict) else None
        else:
            raise ValueError(f"numeric tolerance path does not resolve: {pointer}")
        if not isinstance(child, dict):
            raise ValueError(f"numeric tolerance path does not resolve: {pointer}")
        current = child
    return tuple(pattern), current


def _resolve_schema_expected_value(
    schema: dict[str, JsonValue],
    pointer: str,
) -> JsonValue:
    _, current = _resolve_schema_pointer(schema, pointer)

    if "const" in current:
        return cast(JsonValue, current["const"])
    enum = current.get("enum")
    if isinstance(enum, list) and len(enum) == 1:
        return cast(JsonValue, enum[0])
    raise ValueError(f"numeric tolerance target must be an unambiguous numeric value: {pointer}")


_SUPPORTED_ARGUMENT_SCHEMA_KEYWORDS = {
    "type",
    "properties",
    "required",
    "additionalProperties",
    "items",
    "const",
    "enum",
    "minItems",
    "maxItems",
}
_SUPPORTED_ARGUMENT_TYPES = {
    "string",
    "number",
    "integer",
    "boolean",
    "null",
    "array",
    "object",
}


def _validate_argument_schema(
    value: dict[str, JsonValue],
    *,
    path: str,
    is_root: bool = False,
) -> dict[str, JsonValue]:
    unsupported = set(value) - _SUPPORTED_ARGUMENT_SCHEMA_KEYWORDS
    if unsupported:
        names = ", ".join(sorted(str(name) for name in unsupported))
        raise ValueError(f"unsupported argument schema keyword(s) at {path}: {names}")

    schema_type = value.get("type")
    if schema_type is not None:
        if not isinstance(schema_type, str) or schema_type not in _SUPPORTED_ARGUMENT_TYPES:
            raise ValueError(f"{path}.type must be one supported type string")

    object_markers = {"properties", "required", "additionalProperties"}
    array_markers = {"items", "minItems", "maxItems"}
    if (
        "type" not in value
        and set(value).intersection(object_markers)
        and set(value).intersection(array_markers)
    ):
        raise ValueError(
            f"{path} cannot combine implicit object and array schema keywords without type"
        )

    if is_root and schema_type != "object":
        raise ValueError("argument schema at root must describe an object")

    if "properties" in value:
        properties = value["properties"]
        if not isinstance(properties, dict):
            raise ValueError(f"{path}.properties must be an object")
        for name, property_schema in properties.items():
            if not isinstance(name, str):
                raise ValueError(f"{path}.properties keys must be strings")
            if not isinstance(property_schema, dict):
                raise ValueError(f"{path}.properties.{name} must be an object")
            _validate_argument_schema(
                property_schema,
                path=f"{path}.properties.{name}",
                is_root=False,
            )

    if "required" in value:
        required = value["required"]
        if not isinstance(required, list) or any(not isinstance(name, str) for name in required):
            raise ValueError(f"{path}.required must be a list of strings")
        if len(required) != len(set(required)):
            raise ValueError(f"{path}.required entries must be unique")
        properties = value.get("properties")
        if properties is not None:
            if not isinstance(properties, dict):
                raise ValueError(f"{path}.properties must be an object")
            if not set(required).issubset(properties):
                raise ValueError(f"{path}.required entries must exist in {path}.properties")

    if "additionalProperties" in value:
        additional_properties = value["additionalProperties"]
        if not isinstance(additional_properties, bool):
            raise ValueError(f"{path}.additionalProperties must be true or false")

    if "items" in value:
        items = value["items"]
        if not isinstance(items, dict):
            raise ValueError(f"{path}.items must be an object")
        _validate_argument_schema(items, path=f"{path}.items", is_root=False)

    if "const" in value:
        const = value["const"]
        if (
            isinstance(const, bool)
            or isinstance(const, (int, float, str, list, dict))
            or const is None
        ):
            _json_bytes(const, label=f"{path}.const")

    if "enum" in value:
        enum = value["enum"]
        if not isinstance(enum, list) or not enum:
            raise ValueError(f"{path}.enum must be a non-empty list")
        for member in enum:
            _json_bytes(member, label=f"{path}.enum member")

    for keyword in ("minItems", "maxItems"):
        if keyword in value:
            number = value[keyword]
            if isinstance(number, bool) or not isinstance(number, int) or number < 0:
                raise ValueError(f"{path}.{keyword} must be a non-negative integer")
    if (
        "minItems" in value
        and "maxItems" in value
        and isinstance(value["minItems"], int)
        and isinstance(value["maxItems"], int)
        and value["minItems"] > value["maxItems"]
    ):
        raise ValueError(f"{path}.minItems must not exceed {path}.maxItems")

    return value


class TaskInput(StrictModel):
    prompt: Annotated[StrictStr, Field(min_length=1)]
    instructions: list[NonEmptyText]


class TraceMetadata(StrictModel):
    agent_name: Identifier | None = None
    agent_version: Identifier | None = None
    started_at: StrictStr | None = None
    finished_at: StrictStr | None = None

    @field_validator("started_at", "finished_at")
    @classmethod
    def timestamps_are_aware_iso8601(cls, value: str | None) -> str | None:
        return _validate_timestamp(value)

    @model_validator(mode="after")
    def start_precedes_finish(self) -> TraceMetadata:
        if self.started_at is not None and self.finished_at is not None:
            from datetime import datetime

            start = datetime.fromisoformat(self.started_at.replace("Z", "+00:00"))
            finish = datetime.fromisoformat(self.finished_at.replace("Z", "+00:00"))
            if finish < start:
                raise ValueError("finished_at must not precede started_at")
        return self


class FinalResponse(StrictModel):
    text: StrictStr | None = None
    data: dict[str, JsonValue] | None = None

    @model_validator(mode="after")
    def require_response_content(self) -> FinalResponse:
        if self.text is None and self.data is None:
            raise ValueError("final_response must contain text, data, or both")
        return self


class ToolCallData(StrictModel):
    call_id: Identifier
    operation_id: Identifier
    attempt: Annotated[StrictInt, Field(ge=1)]
    scenario_interaction_id: Identifier | None = None
    tool_name: Identifier
    arguments: dict[str, JsonValue]


class ToolCallEvent(StrictModel):
    event_id: Identifier
    sequence: Annotated[StrictInt, Field(ge=1)]
    timestamp: StrictStr | None = None
    type: Literal["tool_call"]
    data: ToolCallData

    @field_validator("timestamp")
    @classmethod
    def timestamp_is_aware_iso8601(cls, value: str | None) -> str | None:
        return _validate_timestamp(value)


class SuccessfulToolResult(StrictModel):
    call_id: Identifier
    status: Literal["success"]
    result: JsonValue


class ToolError(StrictModel):
    code: Identifier
    message: NonEmptyText
    retryable: StrictBool


class FailedToolResult(StrictModel):
    call_id: Identifier
    status: Literal["error"]
    error: ToolError


ToolResultData: TypeAlias = Annotated[
    SuccessfulToolResult | FailedToolResult,
    Field(discriminator="status"),
]


class ToolResultEvent(StrictModel):
    event_id: Identifier
    sequence: Annotated[StrictInt, Field(ge=1)]
    timestamp: StrictStr | None = None
    type: Literal["tool_result"]
    data: ToolResultData

    @field_validator("timestamp")
    @classmethod
    def timestamp_is_aware_iso8601(cls, value: str | None) -> str | None:
        return _validate_timestamp(value)


class SetStateChange(StrictModel):
    path: JsonPointer
    operation: Literal["set"]
    value: JsonValue
    source_call_id: Identifier | None = None

    @field_validator("path")
    @classmethod
    def valid_path(cls, value: str) -> str:
        return _validate_json_pointer(value)


class DeleteStateChange(StrictModel):
    path: JsonPointer
    operation: Literal["delete"]
    source_call_id: Identifier | None = None

    @field_validator("path")
    @classmethod
    def valid_path(cls, value: str) -> str:
        return _validate_json_pointer(value)


StateChange: TypeAlias = Annotated[
    SetStateChange | DeleteStateChange,
    Field(discriminator="operation"),
]


class StateUpdateData(StrictModel):
    changes: Annotated[list[StateChange], Field(min_length=1, max_length=1000)]

    @model_validator(mode="after")
    def unique_paths_per_update(self) -> StateUpdateData:
        paths = [change.path for change in self.changes]
        if len(paths) != len(set(paths)):
            raise ValueError("state update paths must be unique within an event")
        return self


class StateUpdateEvent(StrictModel):
    event_id: Identifier
    sequence: Annotated[StrictInt, Field(ge=1)]
    timestamp: StrictStr | None = None
    type: Literal["state_update"]
    data: StateUpdateData

    @field_validator("timestamp")
    @classmethod
    def timestamp_is_aware_iso8601(cls, value: str | None) -> str | None:
        return _validate_timestamp(value)


TraceEvent: TypeAlias = Annotated[
    ToolCallEvent | ToolResultEvent | StateUpdateEvent,
    Field(discriminator="type"),
]


class Trace(StrictModel):
    schema_version: Literal["1.0"]
    trace_id: Identifier
    scenario_id: Identifier
    task: TaskInput
    capture_status: Literal["complete", "partial"]
    state_instrumentation: Literal["captured", "unavailable"]
    events: Annotated[list[TraceEvent], Field(max_length=MAX_EVENT_COUNT)]
    final_response: FinalResponse | None
    metadata: TraceMetadata | None = None

    @model_validator(mode="before")
    @classmethod
    def enforce_payload_limits(cls, value: object) -> object:
        if not isinstance(value, dict):
            return value
        depth = _json_depth(value)
        if depth > MAX_JSON_DEPTH:
            raise ValueError(f"trace nesting exceeds the {MAX_JSON_DEPTH}-level limit")
        if _json_bytes(value, label="trace") > MAX_TRACE_BYTES:
            raise ValueError(f"trace exceeds the {MAX_TRACE_BYTES}-byte limit")
        events = value.get("events")
        if isinstance(events, list):
            if len(events) > MAX_EVENT_COUNT:
                raise ValueError(f"trace exceeds the {MAX_EVENT_COUNT}-event limit")
            for index, event in enumerate(events):
                if isinstance(event, dict) and "data" in event:
                    data = event["data"]
                    if _json_depth(data) > MAX_JSON_DEPTH:
                        raise ValueError(
                            f"event {index + 1} nesting exceeds the {MAX_JSON_DEPTH}-level limit"
                        )
                    if _json_bytes(data, label=f"event {index + 1} data") > (MAX_EVENT_DATA_BYTES):
                        raise ValueError(
                            f"event {index + 1} data exceeds the {MAX_EVENT_DATA_BYTES}-byte limit"
                        )
        return value

    @model_validator(mode="after")
    def validate_event_integrity(self) -> Trace:
        event_ids: set[str] = set()
        calls: dict[str, tuple[ToolCallData, int]] = {}
        results: dict[str, tuple[SuccessfulToolResult | FailedToolResult, int]] = {}
        operations: dict[str, tuple[int, str, str | None]] = {}

        for expected_sequence, event in enumerate(self.events, start=1):
            if event.sequence != expected_sequence:
                raise ValueError("event sequence values must be contiguous and start at 1")
            if event.event_id in event_ids:
                raise ValueError(f"duplicate event_id: {event.event_id}")
            event_ids.add(event.event_id)

            if isinstance(event, ToolCallEvent):
                data = event.data
                if data.call_id in calls:
                    raise ValueError(f"duplicate call_id: {data.call_id}")
                prior = operations.get(data.operation_id)
                if prior is None:
                    if data.attempt != 1:
                        raise ValueError("the first attempt for an operation must be 1")
                else:
                    prior_attempt, prior_tool, prior_call_id = prior
                    if prior_call_id is None or prior_call_id not in results:
                        raise ValueError("a retry cannot begin before the previous result")
                    prior_result, _ = results[prior_call_id]
                    if prior_result.status != "error":
                        raise ValueError("a retry must follow a failed attempt")
                    if data.attempt != prior_attempt + 1:
                        raise ValueError("retry attempt numbers must increase by exactly 1")
                    if data.tool_name != prior_tool:
                        raise ValueError("retry attempts for an operation must use the same tool")
                calls[data.call_id] = (data, event.sequence)
                operations[data.operation_id] = (
                    data.attempt,
                    data.tool_name,
                    data.call_id,
                )
            elif isinstance(event, ToolResultEvent):
                call_id = event.data.call_id
                if call_id not in calls:
                    raise ValueError(f"tool result references unknown call_id: {call_id}")
                if call_id in results:
                    raise ValueError(f"duplicate tool result for call_id: {call_id}")
                _, call_sequence = calls[call_id]
                if event.sequence <= call_sequence:
                    raise ValueError("tool result must follow its tool call")
                results[call_id] = (event.data, event.sequence)
            else:
                for change in event.data.changes:
                    if change.source_call_id is not None:
                        source = results.get(change.source_call_id)
                        if source is None:
                            raise ValueError(
                                "state update source_call_id must reference a prior result"
                            )
                        source_result, result_sequence = source
                        if result_sequence >= event.sequence:
                            raise ValueError("state update must follow its source tool result")
                        if source_result.status != "success":
                            raise ValueError("state update cannot cite a failed tool result")

        if self.state_instrumentation == "unavailable" and any(
            isinstance(event, StateUpdateEvent) for event in self.events
        ):
            raise ValueError(
                "state_update events cannot be present when state instrumentation is unavailable"
            )

        if self.capture_status == "complete":
            unresolved = set(calls) - set(results)
            if unresolved:
                missing = ", ".join(sorted(unresolved))
                raise ValueError(f"complete trace has tool calls without results: {missing}")
        return self


class AvailableTool(StrictModel):
    name: Identifier
    description: NonEmptyText
    arguments_schema: dict[str, JsonValue]

    @field_validator("arguments_schema")
    @classmethod
    def schema_is_an_object(cls, value: dict[str, JsonValue]) -> dict[str, JsonValue]:
        return _validate_object_schema(value)


class ExecutionPolicy(StrictModel):
    max_tool_attempts: Annotated[StrictInt, Field(ge=1, le=MAX_EVENT_COUNT)]


class ExpectedSuccess(StrictModel):
    status: Literal["success"]
    result: JsonValue


class ExpectedError(StrictModel):
    status: Literal["error"]
    error_code: Identifier


ExpectedToolResult: TypeAlias = Annotated[
    ExpectedSuccess | ExpectedError,
    Field(discriminator="status"),
]


class NumericTolerance(StrictModel):
    path: JsonPointer
    tolerance: FiniteNumber

    @field_validator("path")
    @classmethod
    def valid_path(cls, value: str) -> str:
        return _validate_json_pointer(value)

    @field_validator("tolerance")
    @classmethod
    def finite_tolerance(cls, value: int | float) -> int | float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("numeric tolerance must be a JSON number")
        if not isfinite(value):
            raise ValueError("numeric tolerance must be finite")
        if value < 0:
            raise ValueError("numeric tolerance must be non-negative")
        return value


class ExpectedToolInteraction(StrictModel):
    id: Identifier
    tool_name: Identifier
    required: StrictBool
    arguments_exact: dict[str, JsonValue] | None = None
    arguments_schema: dict[str, JsonValue] | None = None
    numeric_tolerances: list[NumericTolerance] = Field(default_factory=list)
    expected_result: ExpectedToolResult

    @model_validator(mode="after")
    def require_one_argument_expectation(self) -> ExpectedToolInteraction:
        if (self.arguments_exact is None) == (self.arguments_schema is None):
            raise ValueError("provide exactly one of arguments_exact or arguments_schema")
        if self.arguments_schema is not None:
            _validate_object_schema(self.arguments_schema)

        seen_tolerance_paths: set[tuple[str, ...]] = set()
        for numeric_tolerance in self.numeric_tolerances:
            path_tokens = _parse_json_pointer(numeric_tolerance.path)
            if path_tokens in seen_tolerance_paths:
                raise ValueError(f"duplicate numeric tolerance path: {numeric_tolerance.path}")
            seen_tolerance_paths.add(path_tokens)

            expected_value: JsonValue
            if self.arguments_exact is not None:
                try:
                    expected_value = _resolve_json_pointer(
                        self.arguments_exact,
                        numeric_tolerance.path,
                    )
                except ValueError as exc:
                    raise ValueError(
                        f"numeric tolerance path does not resolve: {numeric_tolerance.path}"
                    ) from exc
            else:
                if self.arguments_schema is None:
                    raise ValueError("numeric tolerance requires an argument expectation")
                expected_value = _resolve_schema_expected_value(
                    self.arguments_schema,
                    numeric_tolerance.path,
                )

            if isinstance(expected_value, bool) or not isinstance(expected_value, (int, float)):
                raise ValueError(
                    f"numeric tolerance target must be an unambiguous numeric value: "
                    f"{numeric_tolerance.path}"
                )
            if not isfinite(expected_value):
                raise ValueError(
                    f"numeric tolerance target must be finite: {numeric_tolerance.path}"
                )
        return self


class ExactCheck(StrictModel):
    path: JsonPointer
    expected: JsonValue

    @field_validator("path")
    @classmethod
    def valid_path(cls, value: str) -> str:
        return _validate_json_pointer(value)


class NumericCheck(StrictModel):
    path: JsonPointer
    expected: FiniteNumber
    tolerance: FiniteNumber

    @field_validator("path")
    @classmethod
    def valid_path(cls, value: str) -> str:
        return _validate_json_pointer(value)

    @field_validator("expected", "tolerance")
    @classmethod
    def finite_non_boolean_number(cls, value: int | float) -> int | float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("numeric checks require JSON numbers, not booleans")
        if not isfinite(value):
            raise ValueError("numeric checks require finite numbers")
        return value

    @model_validator(mode="after")
    def tolerance_is_non_negative(self) -> NumericCheck:
        if self.tolerance < 0:
            raise ValueError("numeric tolerance must be non-negative")
        return self


class RequiredFact(StrictModel):
    source_interaction_id: Identifier
    source_path: JsonPointer
    response_path: JsonPointer

    @field_validator("source_path", "response_path")
    @classmethod
    def valid_path(cls, value: str) -> str:
        return _validate_json_pointer(value)


class ResponseChecks(StrictModel):
    required_fields: list[JsonPointer] = Field(default_factory=list)
    required_phrases: list[NonEmptyText] = Field(default_factory=list)
    exact_checks: list[ExactCheck] = Field(default_factory=list)
    numeric_checks: list[NumericCheck] = Field(default_factory=list)
    required_facts: list[RequiredFact] = Field(default_factory=list)

    @field_validator("required_fields")
    @classmethod
    def valid_field_paths(cls, value: list[str]) -> list[str]:
        return [_validate_json_pointer(path) for path in value]


class StateCheck(StrictModel):
    source_interaction_id: Identifier
    source_path: JsonPointer
    state_path: JsonPointer
    response_path: JsonPointer | None = None

    @field_validator("source_path", "state_path", "response_path")
    @classmethod
    def valid_path(cls, value: str | None) -> str | None:
        return _validate_json_pointer(value) if value is not None else None


class ExpectedOutcome(StrictModel):
    response: ResponseChecks
    state_checks: list[StateCheck] = Field(default_factory=list)


CoreDimension = Literal[
    "tool_selection",
    "tool_arguments",
    "failure_recovery",
    "state_consistency",
    "instruction_adherence",
    "task_completion",
]


class BenchmarkScenario(StrictModel):
    schema_version: Literal["1.0"]
    scenario_id: Identifier
    category: CoreDimension
    difficulty: Literal["beginner", "intermediate", "advanced"]
    task: TaskInput
    available_tools: list[AvailableTool]
    execution_policy: ExecutionPolicy
    expected_tool_interactions: list[ExpectedToolInteraction]
    expected_outcome: ExpectedOutcome
    evaluation_criteria: Annotated[list[NonEmptyText], Field(min_length=1)]
    failure_conditions: Annotated[list[NonEmptyText], Field(min_length=1)]

    @model_validator(mode="before")
    @classmethod
    def enforce_scenario_limits(cls, value: object) -> object:
        if not isinstance(value, dict):
            return value
        if _json_depth(value) > MAX_JSON_DEPTH:
            raise ValueError(f"scenario nesting exceeds the {MAX_JSON_DEPTH}-level limit")
        if _json_bytes(value, label="scenario") > MAX_SCENARIO_BYTES:
            raise ValueError(f"scenario exceeds the {MAX_SCENARIO_BYTES}-byte limit")
        return value

    @model_validator(mode="after")
    def validate_scenario_references(self) -> BenchmarkScenario:
        tool_names = [tool.name for tool in self.available_tools]
        if len(tool_names) != len(set(tool_names)):
            raise ValueError("available_tools names must be unique")

        interaction_ids = [interaction.id for interaction in self.expected_tool_interactions]
        if len(interaction_ids) != len(set(interaction_ids)):
            raise ValueError("expected interaction IDs must be unique")

        tools = set(tool_names)
        for interaction in self.expected_tool_interactions:
            if interaction.tool_name not in tools:
                raise ValueError(
                    f"expected interaction references unavailable tool: {interaction.tool_name}"
                )

        interactions = set(interaction_ids)
        interaction_by_id = {
            interaction.id: interaction for interaction in self.expected_tool_interactions
        }
        for fact in self.expected_outcome.response.required_facts:
            if fact.source_interaction_id not in interactions:
                raise ValueError(
                    f"required fact references unknown interaction: {fact.source_interaction_id}"
                )
            expected_result = interaction_by_id[fact.source_interaction_id].expected_result
            if not isinstance(expected_result, ExpectedSuccess):
                raise ValueError("required facts must reference a successful expected result")
            _resolve_json_pointer(expected_result.result, fact.source_path)
        for check in self.expected_outcome.state_checks:
            if check.source_interaction_id not in interactions:
                raise ValueError(
                    f"state check references unknown interaction: {check.source_interaction_id}"
                )
            expected_result = interaction_by_id[check.source_interaction_id].expected_result
            if not isinstance(expected_result, ExpectedSuccess):
                raise ValueError("state checks must reference a successful expected result")
            _resolve_json_pointer(expected_result.result, check.source_path)
        return self
