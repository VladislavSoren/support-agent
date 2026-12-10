import json
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest

from support_agent.db import Draft
from support_agent.domain import CaseInput, Conflict, DraftInput


@pytest.fixture
def prepared(runtime_factory):
    sent = []

    def handler(request):
        if request.method == "POST":
            sent.append(
                {"payload": json.loads(request.content), "key": request.headers["Idempotency-Key"]}
            )
        return httpx.Response(
            202,
            json={
                "notification_id": "created-1",
                "status": "queued",
                "attempts": [],
            },
        )

    runtime = runtime_factory(transport=httpx.MockTransport(handler))
    case = runtime.cases.create(CaseInput(question="Не пришла SMS"))
    draft = runtime.tools["prepare_notification"].invoke(
        {
            "case_id": case["id"],
            "phone": "+79991234567",
            "text": "По обращению подготовлен ответ",
        }
    )
    return runtime, draft, sent


def test_prepare_waits_for_approval(prepared):
    runtime, draft, sent = prepared
    assert not sent
    snapshot = runtime.approvals.graph.get_state(runtime.approvals.config(draft["id"]))
    assert snapshot.interrupts
    assert snapshot.interrupts[0].value["draft"]["payload"]["phone"] == "+79991234567"
    with pytest.raises(Conflict, match="подтверждение"):
        runtime.actions.execute(draft["id"])


def test_approve_sends_exact_payload_once(prepared):
    runtime, draft, sent = prepared
    result = runtime.approvals.decide(draft["id"], 1, True)
    assert result["status"] == "submitted"
    assert result["result"]["status"] == "queued"  # accepted is not delivered
    runtime.approvals.decide(draft["id"], 1, True)
    assert len(sent) == 1
    assert sent[0]["payload"] == draft["payload"]
    assert sent[0]["key"] == "support-" + draft["id"]


def test_reject_cannot_be_overridden(prepared):
    runtime, draft, sent = prepared
    assert runtime.approvals.decide(draft["id"], 1, False)["status"] == "rejected"
    with pytest.raises(Conflict):
        runtime.approvals.decide(draft["id"], 1, True)
    assert not sent


def test_edit_requires_fresh_version(prepared):
    runtime, draft, sent = prepared
    edited = runtime.actions.edit(
        draft["id"],
        1,
        DraftInput(
            phone="+79990000001",
            text="Уточнённый ответ",
        ),
    )
    assert edited["version"] == 2
    with pytest.raises(Conflict, match="Версия"):
        runtime.approvals.decide(draft["id"], 1, True)
    runtime.approvals.decide(draft["id"], 2, True)
    assert sent[0]["payload"]["text"] == "Уточнённый ответ"
    with pytest.raises(Conflict):
        runtime.actions.edit(
            draft["id"],
            2,
            DraftInput(
                phone="+79990000001",
                text="Подмена после отправки",
            ),
        )


def test_new_draft_supersedes_pending(prepared):
    runtime, draft, sent = prepared
    runtime.actions.prepare(draft["case_id"], "+79990000001", "Другое сообщение")
    with pytest.raises(Conflict):
        runtime.approvals.decide(draft["id"], 1, True)
    assert not sent


def test_storage_tampering_does_not_bypass_approval(prepared):
    runtime, draft, sent = prepared
    runtime.actions.decide(draft["id"], 1, True)
    with runtime.sessions.begin() as db:
        row = db.get(Draft, draft["id"])
        row.payload = {**row.payload, "text": "Не согласованный текст"}
    with pytest.raises(Conflict, match="изменено"):
        runtime.actions.execute(draft["id"])
    assert not sent


def test_forged_approved_status_is_not_authorization(prepared):
    runtime, draft, sent = prepared
    with runtime.sessions.begin() as db:
        db.get(Draft, draft["id"]).status = "approved"
    with pytest.raises(Conflict, match="Подтверждение"):
        runtime.actions.execute(draft["id"])
    assert not sent


def test_concurrent_confirmations_send_one_request(prepared):
    runtime, draft, sent = prepared
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(
            pool.map(
                lambda _: runtime.approvals.decide(draft["id"], 1, True),
                range(4),
            )
        )
    assert all(result["status"] == "submitted" for result in results)
    assert len(sent) == 1


def test_approval_survives_restart(prepared, runtime_factory):
    runtime, draft, sent = prepared
    second = runtime_factory(
        settings=runtime.settings, transport=runtime.notifications.client._transport
    )
    assert second.approvals.decide(draft["id"], 1, True)["status"] == "submitted"
    assert len(sent) == 1


def test_uncertain_http_result_reuses_original_key(runtime_factory):
    calls = []

    def handler(request):
        calls.append(request.headers["Idempotency-Key"])
        if len(calls) == 1:
            raise httpx.ReadTimeout("timeout", request=request)
        return httpx.Response(
            202,
            json={
                "notification_id": "same-operation",
                "status": "queued",
                "attempts": [],
            },
        )

    runtime = runtime_factory(transport=httpx.MockTransport(handler))
    case = runtime.cases.create(CaseInput(question="Помогите с обращением"))
    draft = runtime.actions.prepare(case["id"], "+79991234567", "Ответ готов")
    assert runtime.approvals.decide(draft["id"], 1, True)["status"] == "unknown"
    assert runtime.approvals.decide(draft["id"], 1, True)["status"] == "submitted"
    assert len(calls) == 2
    assert calls[0] == calls[1]


def test_expired_consent_requires_fresh_confirmation_and_reuses_key(runtime_factory):
    attempts = []

    def send(request):
        attempts.append((request.headers["Idempotency-Key"], request.content))
        if len(attempts) == 1:
            raise httpx.ReadTimeout("synthetic timeout")
        return httpx.Response(202, json={"notification_id": "confirmed-again", "status": "queued"})

    runtime = runtime_factory(transport=httpx.MockTransport(send))
    clock = [1000.0]
    runtime.actions.clock = lambda: clock[0]
    case = runtime.cases.create(CaseInput(question="Доставка SMS"))
    draft = runtime.actions.prepare(case["id"], "+79991234567", "Ответ")
    runtime.actions.decide(draft["id"], 1, True)
    assert runtime.actions.execute(draft["id"])["status"] == "unknown"
    clock[0] += runtime.settings.approval_ttl_seconds
    with pytest.raises(Conflict, match="истекло"):
        runtime.actions.execute(draft["id"])
    assert len(attempts) == 1
    runtime.actions.decide(draft["id"], 1, True)
    assert runtime.actions.execute(draft["id"])["status"] == "submitted"
    assert attempts[0] == attempts[1]


def test_revoked_actor_cannot_execute_saved_approval(prepared):
    from support_agent.domain import NotFound

    runtime, draft, sent = prepared
    runtime.actions.decide(draft["id"], 1, True)
    policy = runtime.settings.notification_policy_file
    policy.write_text(policy.read_text() + "\ndisabled_employees: [local-operator]\n")
    with pytest.raises(NotFound):
        runtime.actions.execute(draft["id"])
    assert not sent


def test_unknown_send_cannot_be_replaced_by_identical_draft(runtime_factory):
    def timeout(request):
        raise httpx.ReadTimeout("synthetic timeout")

    runtime = runtime_factory(transport=httpx.MockTransport(timeout))
    case = runtime.cases.create(CaseInput(question="Подготовить ответ клиенту"))
    draft = runtime.actions.prepare(case["id"], "+79991234567", "Точный текст")
    runtime.actions.decide(draft["id"], 1, True)
    assert runtime.actions.execute(draft["id"])["status"] == "unknown"
    with pytest.raises(Conflict, match="исходным черновиком"):
        runtime.actions.prepare(case["id"], "+79991234567", "Точный текст")
