"""Offline UTC serialization checks for API response models (issue #34)."""

import json
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Annotated, get_args

import pytest
from pydantic import BaseModel, TypeAdapter

from dri.api import models, routes

UTC_INSTANT = datetime(2026, 11, 27, 6, 13, 15, 902042, tzinfo=timezone.utc)
NAIVE_UTC = UTC_INSTANT.replace(tzinfo=None)  # how storage holds the value
IST = timezone(timedelta(hours=5, minutes=30))


def _has_datetime(tp):
    return tp is datetime or any(_has_datetime(arg) for arg in get_args(tp))


def _adapter(info):
    if not info.metadata:
        return TypeAdapter(info.annotation)
    args = (info.annotation, *info.metadata)
    return TypeAdapter(Annotated[args])


def _parse(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def _error(timestamp):
    return models.ErrorResponse(
        status_code=500,
        error="E",
        message="m",
        timestamp=timestamp,
    )


def _is_imported_model(tp):
    """True for pydantic models defined outside api.models."""
    try:
        return issubclass(tp, BaseModel) and tp.__module__ != models.__name__
    except TypeError:
        return False


def _imported_models(tp):
    """Imported pydantic models used inside an annotation."""
    found = {tp} if _is_imported_model(tp) else set()
    for arg in get_args(tp):
        found |= _imported_models(arg)
    return found


def _is_local_model(obj):
    if not (isinstance(obj, type) and issubclass(obj, BaseModel)):
        return False
    return obj.__module__ == models.__name__


MODEL_CLASSES = [cls for cls in vars(models).values() if _is_local_model(cls)]
FIELDS = [
    (cls, name)
    for cls in MODEL_CLASSES
    for name, info in cls.model_fields.items()
    if _has_datetime(info.annotation)
]
FIELD_IDS = [f"{cls.__name__}.{name}" for cls, name in FIELDS]
IMPORTED_MODELS = {
    imported
    for cls in MODEL_CLASSES
    for info in cls.model_fields.values()
    for imported in _imported_models(info.annotation)
}


def test_field_discovery_finds_known_fields():
    known = {
        "AlertResponse.timestamp",
        "RecommendationResponse.computed_at",
        "ExplanationResponse.generated_at",
    }
    assert known <= set(FIELD_IDS)


@pytest.mark.parametrize("cls,name", FIELDS, ids=FIELD_IDS)
def test_every_datetime_field_serializes_with_a_utc_offset(cls, name):
    adapter = _adapter(cls.model_fields[name])
    for value in (NAIVE_UTC, UTC_INSTANT.astimezone(IST)):
        text = json.loads(adapter.dump_json(adapter.validate_python(value)))
        assert text.endswith(("Z", "+00:00"))
        assert _parse(text) == UTC_INSTANT


def test_control_naive_value_is_not_shifted():
    # Passes before and after the fix: UTC is attached, wall clock unchanged.
    assert _error(NAIVE_UTC).timestamp.replace(tzinfo=None) == NAIVE_UTC


def test_naive_input_is_interpreted_as_utc():
    assert _error(NAIVE_UTC).timestamp.utcoffset() == timedelta(0)


def test_aware_non_utc_input_is_converted_to_utc():
    value = _error(UTC_INSTANT.astimezone(IST)).timestamp
    assert value == UTC_INSTANT
    assert value.utcoffset() == timedelta(0)


@pytest.fixture
def kolkata_tz(monkeypatch):
    if not hasattr(time, "tzset"):
        pytest.skip("time.tzset is not available on this platform")
    monkeypatch.setenv("TZ", "Asia/Kolkata")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


def test_serialized_value_is_the_same_instant_in_kolkata(kolkata_tz):
    if time.localtime(0).tm_gmtoff != 19800:
        pytest.skip("Asia/Kolkata zone data is not installed")
    parsed = _parse(_error(NAIVE_UTC).model_dump(mode="json")["timestamp"])
    assert parsed.tzinfo is not None
    assert parsed == UTC_INSTANT
    assert parsed.astimezone().strftime("%H:%M") == "11:43"


def _record(**extra):
    base = dict(container_id="c1", container_name="web", timestamp=NAIVE_UTC)
    return SimpleNamespace(**base, **extra)


def _alert_record():
    return _record(
        id="a1",
        alert_type="warning",
        metric="memory",
        current_value=90.0,
        threshold=85.0,
        message="m",
        acknowledged=False,
    )


def _action_record():
    return _record(
        id="x1",
        action_type="throttle",
        reason="r",
        success=True,
        error_message=None,
    )


def _event_record():
    return _record(
        id="e1",
        event_type="container",
        action="die",
        attributes='{"exitCode": "1"}',
    )


class _FakeStorage:
    async def get_recent_alerts(self, limit, offset):
        return [_alert_record()]

    async def get_recent_actions(self, limit, offset):
        return [_action_record()]

    async def get_recent_events(self, container_id, limit, offset):
        return [_event_record()]

    async def count_alerts(self):
        return 1

    async def count_actions(self):
        return 1

    async def count_events(self, container_id=None):
        return 1


async def test_routes_emit_utc_timestamps(monkeypatch):
    monkeypatch.setattr(routes, "storage", _FakeStorage())
    alerts = await routes.get_alerts(limit=10, offset=0)
    actions = await routes.get_action_history(limit=10, offset=0)
    events = await routes.get_events(container_id=None, limit=10, offset=0)
    pairs = (
        (alerts, alerts.alerts[0]),
        (actions, actions.actions[0]),
        (events, events.events[0]),
    )
    for envelope, record in pairs:
        stamp = envelope.model_dump(mode="json")["timestamp"]
        assert stamp.endswith(("Z", "+00:00"))
        text = record.model_dump(mode="json")["timestamp"]
        assert text.endswith(("Z", "+00:00"))
        assert _parse(text) == UTC_INSTANT


def _summary(generated_at):
    return models.LLMSummary(
        root_cause="synthetic",
        confidence="low",
        suggested_actions=[],
        evidence_used=[],
        model="synthetic-model",
        generated_at=generated_at,
        latency_ms=1,
    )


def _coverage():
    return models.EvidenceCoverage(
        logs_status="following",
        log_lines_in_window=0,
        events_in_window=0,
        metrics_available=False,
        window_minutes=10,
    )


def _context():
    return models.LogMetricContext(
        memory_percent=None,
        memory_growth_rate_5m=None,
        cpu_percent=None,
    )


def _explanation(llm_summary=None):
    return models.ExplanationResponse(
        container_id="c1",
        window_minutes=10,
        generated_at=NAIVE_UTC,
        error_count=0,
        top_templates=[],
        new_templates=[],
        crash_signals={},
        related_events=[],
        coverage=_coverage(),
        metric_context=_context(),
        verdict="synthetic",
        confidence="low",
        reasons=[],
        llm_summary=llm_summary,
    )


def test_imported_models_with_datetimes_are_known():
    # A new imported model with a datetime needs its own nested regression.
    with_datetimes = {
        m.__name__
        for m in IMPORTED_MODELS
        if any(_has_datetime(i.annotation) for i in m.model_fields.values())
    }
    assert with_datetimes == {"LLMSummary"}


def test_control_nested_naive_value_is_not_shifted():
    # Passes before and after the fix: UTC is attached, wall clock unchanged.
    summary = _explanation(_summary(NAIVE_UTC)).llm_summary
    assert summary.generated_at.replace(tzinfo=None) == NAIVE_UTC


VALUES = [NAIVE_UTC, UTC_INSTANT.astimezone(IST)]
LABELS = ["naive", "aware-ist"]


@pytest.mark.parametrize("value", VALUES, ids=LABELS)
def test_nested_llm_summary_generated_at_has_a_utc_offset(value):
    dumped = json.loads(_explanation(_summary(value)).model_dump_json())
    nested = dumped["llm_summary"]["generated_at"]
    assert nested.endswith(("Z", "+00:00"))
    assert _parse(nested) == UTC_INSTANT
    assert dumped["generated_at"].endswith(("Z", "+00:00"))


def test_nested_summary_is_normalized_when_revalidated_from_a_dict():
    payload = _explanation().model_dump()
    payload["llm_summary"] = _summary(NAIVE_UTC).model_dump()
    report = models.ExplanationResponse.model_validate(payload)
    dumped = json.loads(report.model_dump_json())
    nested = dumped["llm_summary"]["generated_at"]
    assert nested.endswith(("Z", "+00:00"))
    assert _parse(nested) == UTC_INSTANT


def test_nested_normalization_does_not_mutate_the_source_summary():
    summary = _summary(NAIVE_UTC)
    report = _explanation(summary)
    # The core object keeps naive UTC.
    assert summary.generated_at.tzinfo is None
    assert summary.generated_at == NAIVE_UTC
    assert report.llm_summary.generated_at.utcoffset() == timedelta(0)


def test_absent_llm_summary_is_unchanged():
    assert _explanation().model_dump(mode="json")["llm_summary"] is None


def test_nested_summary_is_the_same_instant_in_kolkata(kolkata_tz):
    if time.localtime(0).tm_gmtoff != 19800:
        pytest.skip("Asia/Kolkata zone data is not installed")
    report = _explanation(_summary(NAIVE_UTC)).model_dump(mode="json")
    parsed = _parse(report["llm_summary"]["generated_at"])
    assert parsed.tzinfo is not None
    assert parsed == UTC_INSTANT
    assert parsed.astimezone().strftime("%H:%M") == "11:43"
