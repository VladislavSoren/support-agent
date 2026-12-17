"""Process-local metrics with a fixed set of technical labels."""

from contextlib import contextmanager

from prometheus_client import CollectorRegistry, Counter, Histogram, start_http_server

MODES = {"workflow", "agent", "plan", "react"}
OUTCOMES = {"answered", "needs_input", "escalated"}
REASONS = {
    "evidence": {
        "insufficient_evidence",
        "incomplete_plan_evidence",
        "answer_evidence_missing",
        "retry_rule_not_grounded",
        "no_progress",
    },
    "timeout": {"deadline", "ReadTimeout", "ConnectTimeout", "TimeoutError"},
    "budget": {"model_budget", "step_budget", "tool_budget"},
    "validation": {
        "invalid_sources",
        "invalid_answer",
        "invalid_assessment",
        "invalid_arguments",
        "invalid_tool_call",
        "decision_mismatch",
        "ValidationError",
        "action_not_available",
        "notification_id_out_of_scope",
        "duplicate_call",
    },
    "dependency": {
        "dispatcher_error",
        "search_error",
        "model_error",
        "dependency_unavailable",
        "DependencyUnavailable",
        "ConnectError",
        "HTTPStatusError",
        "index_changed",
    },
}
BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20, 40, 60, 90, 120, 180, 300)


def outcome_reason(details):
    outcome = details["status"]
    if outcome == "answered":
        return "completed"
    if outcome == "needs_input":
        return "clarification"
    code = details.get("error_code")
    if code in {None, "insufficient_evidence"} and any(
        action.get("status") == "unavailable" for action in details.get("actions", [])
    ):
        return "dependency"
    return next((reason for reason, codes in REASONS.items() if code in codes), "unspecified")


def measured(value):
    return type(value) in (int, float) and 0 <= value <= 1e12


class InvestigationMetrics:
    def __init__(self, mode):
        self.registry = CollectorRegistry()
        self.runs = Counter(
            "support_agent_investigations",
            "Completed investigation runs",
            ["mode", "outcome", "reason"],
            registry=self.registry,
        )
        self.duration = Histogram(
            "support_agent_investigation_duration_seconds",
            "Per-run duration of a measured stage",
            ["mode", "stage"],
            buckets=BUCKETS,
            registry=self.registry,
        )
        self.calls = Counter(
            "support_agent_investigation_calls",
            "Model and tool calls in completed investigations",
            ["mode", "kind"],
            registry=self.registry,
        )
        self.tokens = Counter(
            "support_agent_investigation_tokens",
            "Provider-reported input and output tokens",
            ["mode", "direction"],
            registry=self.registry,
        )
        self.token_reports = Counter(
            "support_agent_investigation_token_reports",
            "Runs with provider-reported token usage",
            ["mode"],
            registry=self.registry,
        )
        self.telegram_drafts = Counter(
            "support_agent_telegram_drafts",
            "Telegram draft interactions by operation and outcome",
            ["operation", "outcome"],
            registry=self.registry,
        )
        self.telegram_draft_signals = Counter(
            "support_agent_telegram_draft_signals",
            "Replayed mutations and unknown Dispatcher responses",
            ["reason"],
            registry=self.registry,
        )
        self.requests = Counter(
            "support_agent_http_api_responses",
            "HTTP API responses by status class",
            ["status_class"],
            registry=self.registry,
        )
        self.runs.labels(mode, "answered", "completed")
        self.runs.labels(mode, "needs_input", "clarification")
        for reason in (*REASONS, "unspecified"):
            self.runs.labels(mode, "escalated", reason)
        for stage in ("total", "search", "model"):
            self.duration.labels(mode, stage)
        for kind in ("model", "tool"):
            self.calls.labels(mode, kind)
        for direction in ("input", "output"):
            self.tokens.labels(mode, direction)
        self.token_reports.labels(mode)
        for status_class in ("2xx", "3xx", "4xx", "5xx"):
            self.requests.labels(status_class)

    def record(self, details):
        mode = details["mode"] if details["mode"] in MODES else "other"
        outcome = details["status"] if details["status"] in OUTCOMES else "other"
        self.runs.labels(mode, outcome, details["reason"]).inc()
        stages = {
            "total": details["total_ms"],
            "search": details.get("retrieval_ms"),
            "model": details.get("model_ms", details.get("answer_ms")),
        }
        for stage, value in stages.items():
            if measured(value) and (stage == "total" or value > 0):
                self.duration.labels(mode, stage).observe(value / 1000)
        for kind in ("model", "tool"):
            self.calls.labels(mode, kind).inc(details[f"{kind}_calls"])
        usage = details.get("model_token_usage") or {}
        if measured(usage.get("input_tokens")) and measured(usage.get("output_tokens")):
            self.tokens.labels(mode, "input").inc(usage["input_tokens"])
            self.tokens.labels(mode, "output").inc(usage["output_tokens"])
            self.token_reports.labels(mode).inc()

    def record_response(self, status_code):
        self.requests.labels(f"{status_code // 100}xx").inc()

    @contextmanager
    def serve(self, host, port):
        server, thread = start_http_server(port, addr=host, registry=self.registry)
        try:
            yield server.server_port
        finally:
            server.shutdown()
            server.server_close()
            thread.join()
