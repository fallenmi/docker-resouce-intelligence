"""Pydantic models for HTTP API responses."""

from datetime import datetime as _datetime, timezone
from typing import Annotated, List, Dict, Any, Optional, Literal
from ..core.root_cause import LLMSummary
from pydantic import AfterValidator, BaseModel, Field, field_validator


def _as_utc(value: _datetime) -> _datetime:
    """Naive values are storage UTC; aware values are converted to UTC."""
    if value.tzinfo is None or value.utcoffset() is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


# Response timestamps use this type so JSON output always carries a UTC offset.
datetime = Annotated[_datetime, AfterValidator(_as_utc)]


class MetricsResponse(BaseModel):
    """Current container metrics response."""
    container_id: str
    container_name: str
    timestamp: datetime
    cpu_percent: float
    cpu_percent_5m: float
    cpu_percent_15m: float
    cpu_percent_60m: float
    memory_percent: float
    memory_percent_5m: float
    memory_percent_15m: float
    memory_percent_60m: float
    memory_growth_rate_1m: float
    memory_growth_rate_5m: float
    is_anomaly: bool = False
    anomaly_type: Optional[str] = None
    anomaly_detail: Optional[str] = None
    # Container lifecycle status surfaced from MetricsAggregator._stopped_at.
    # "running" while the container is live; "stopped" after the status-poll
    # loop detects it is no longer in the running set.
    # Defaults to "running" for backward compatibility with existing consumers.
    container_status: str = "running"
    net_io_in: int = 0
    net_io_out: int = 0
    block_io_read: int = 0
    block_io_write: int = 0
    pids: int = 0
    restart_count: int = 0
    log_errors_1m: int = 0
    log_errors_5m: int = 0
    log_warnings_5m: int = 0
    log_crash_signals_5m: int = 0
    log_new_templates_5m: int = 0


class ContainerMetricsListResponse(BaseModel):
    """List of container metrics."""
    timestamp: datetime
    containers: List[MetricsResponse]
    total_count: int


class AlertResponse(BaseModel):
    """Alert response."""
    alert_id: str
    container_id: str
    container_name: str
    timestamp: datetime
    alert_type: str
    metric: str
    current_value: float
    threshold: float
    message: str
    acknowledged: bool


class AlertsResponse(BaseModel):
    """List of alerts."""
    timestamp: datetime
    alerts: List[AlertResponse]
    total_count: int


class ActionHistoryResponse(BaseModel):
    """Action history record."""
    action_id: str
    container_id: str
    container_name: str
    timestamp: datetime
    action_type: str
    reason: str
    success: bool
    error_message: Optional[str] = None


class ActionHistoryListResponse(BaseModel):
    """List of action history."""
    timestamp: datetime
    actions: List[ActionHistoryResponse]
    total_count: int


class EventResponse(BaseModel):
    """Docker event response."""
    id: str
    container_id: str
    container_name: str
    event_type: str
    action: str
    timestamp: datetime
    attributes: Dict[str, Any] = Field(default_factory=dict)


class EventsResponse(BaseModel):
    """List of Docker events."""
    timestamp: datetime
    events: List[EventResponse]
    total_count: int


class PolicyResponse(BaseModel):
    """Policy rule response."""
    name: str
    enabled: bool
    selector: Dict[str, str]
    rules: List[Dict[str, Any]]


class PoliciesResponse(BaseModel):
    """List of policies."""
    timestamp: datetime
    policies: List[PolicyResponse]
    total_count: int


class HealthCheckResponse(BaseModel):
    """Health check response."""
    status: str = "healthy"
    version: str
    timestamp: datetime
    uptime_seconds: float
    metrics_processed: int
    alerts_generated: int
    actions_executed: int


class ErrorResponse(BaseModel):
    """Error response."""
    status_code: int
    error: str
    message: str
    timestamp: datetime


# ---------------------------------------------------------------------------
# Phase 3: Recommendations
# ---------------------------------------------------------------------------

class RecommendationResponse(BaseModel):
    """Resource limit recommendation for a single container."""
    container_id: str
    container_name: str
    recommended_cpu_pct: float = Field(
        description="Recommended CPU limit as % (p95 + safety margin)"
    )
    recommended_memory_bytes: int = Field(
        description="Recommended memory limit in bytes"
    )
    p95_cpu: float
    p95_memory_bytes: int
    p95_memory_pct: float

    # Data quality / completeness signals
    sample_count: int
    lookback_days: int
    lookback_actual_days: float = Field(
        description="Actual span of available data in days"
    )
    observation_minutes: Optional[float] = Field(
        None,
        description="Actual observation span in minutes",
    )
    safety_margin: float
    data_completeness: Optional[str] = Field(
        None,
        description='e.g. "3.2 of 7.0 days available"',
    )
    confidence_tier: str = Field(
        "low",
        description='"low" (<50 samples), "medium" (<300), or "high" (>=300)',
    )

    # Memory anomalies
    is_memory_leak: bool = False
    memory_leak_slope_pct_per_hour: float = 0.0

    # Phase 7E: trend confidence evidence (optional — absent in legacy payloads)
    trend_evidence: Optional[dict] = Field(
        None,
        description=(
            "Phase 7E trend confidence evidence bundle. "
            "None in legacy cached payloads — render 'Trend evidence unavailable'."
        ),
    )

    # Idle / scale-to-zero signal (merged from ScaleAction)
    is_idle: bool = False
    idle_recommendation: Optional[str] = None

    # Cache metadata — present when served from background cache
    computed_at: Optional[datetime] = None


class RecommendationsListResponse(BaseModel):
    """List of per-container resource recommendations."""
    timestamp: datetime
    insufficient: List["InsufficientDataResponse"] = Field(default_factory=list)
    pending: List[str] = Field(default_factory=list)
    recommendations: List[RecommendationResponse]
    total_count: int


# ---------------------------------------------------------------------------
# Insufficient-data response
# ---------------------------------------------------------------------------

class InsufficientDataResponse(BaseModel):
    """Returned for containers where there is not enough history yet."""
    container_id: str
    container_name: str = ""
    status: str = "insufficient_data"
    min_samples_required: int
    samples_available: int


# ---------------------------------------------------------------------------
# Phase 4: Forecasting
# ---------------------------------------------------------------------------

class ForecastResponse(BaseModel):
    """Resource usage forecast for a container."""
    container_id: str
    metric: str = Field(description="'cpu_percent' or 'memory_percent'")
    horizon_hours: int
    current_value: float
    predicted_value: float
    confidence_low: float
    confidence_high: float
    predicted_at: datetime
    method_used: str = Field(description="'linear_regression' or 'holt_linear' (older cached forecasts may report 'ses')")
    sample_count: int

    # Cache metadata — present when served from background cache
    computed_at: Optional[datetime] = None


class LogEntryResponse(BaseModel):
    timestamp: datetime
    level: str
    message: str
    template_id: Optional[str]


class LogsResponse(BaseModel):
    timestamp: datetime
    container_id: str
    logs: List[LogEntryResponse]
    total_returned: int


class TemplateResponse(BaseModel):
    template_id: str
    template: str
    level: str
    count: int
    first_seen: datetime
    sample: str


class RelatedEventResponse(BaseModel):
    action: str
    timestamp: datetime
    attributes: Dict[str, Any]


class EvidenceCoverage(BaseModel):
    collection: Optional[dict] = None
    logs_status: Literal["following", "no_output", "not_following", "unsupported_driver", "disabled"]
    log_lines_in_window: int
    events_in_window: int
    metrics_available: bool
    window_minutes: int


class LogMetricContext(BaseModel):
    memory_percent_5m: Optional[float] = None
    cpu_percent_5m: Optional[float] = None
    memory_percent: Optional[float]
    memory_growth_rate_5m: Optional[float]
    cpu_percent: Optional[float]


class ExplanationResponse(BaseModel):
    container_id: str
    window_minutes: int
    generated_at: datetime
    error_count: int
    top_templates: List[TemplateResponse]
    new_templates: List[TemplateResponse]
    crash_signals: Dict[str, int]
    related_events: List[RelatedEventResponse]
    active_anomaly: Optional[Dict[str, str]] = None
    coverage: EvidenceCoverage
    metric_context: LogMetricContext
    verdict: str
    confidence: Literal["low", "medium", "high"]
    reasons: List[str]
    llm_summary: Optional[LLMSummary] = None
    llm_status: str = "disabled"

    @field_validator("llm_summary")
    @classmethod
    def _utc_summary(cls, value):
        """Normalize the imported summary on a copy."""
        if value is None:
            return value
        stamp = _as_utc(value.generated_at)
        return value.model_copy(update={"generated_at": stamp})
