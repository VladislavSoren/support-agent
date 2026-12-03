"use strict";
const $ = (id) => document.getElementById(id);
let activeCase = null;
let activeDraft = null;
$("token").value = sessionStorage.getItem("support-token") || "";

async function api(path, options = {}) {
  const response = await fetch(path, {
    ...options,
    headers: {
      "Content-Type": "application/json",
      Authorization: "Bearer " + $("token").value,
      ...(options.headers || {}),
    },
  });
  const result = await response.json();
  if (!response.ok) {
    const detail = typeof result.detail === "string" ? result.detail : JSON.stringify(result.detail);
    throw new Error(detail || "Не удалось выполнить запрос");
  }
  return result;
}

async function guarded(action) {
  $("error").hidden = true;
  try { await action(); } catch (error) {
    $("error").textContent = error.message;
    $("error").hidden = false;
  }
}

async function refresh() {
  const rows = await api("/api/cases");
  $("history").replaceChildren();
  rows.forEach((row) => {
    const button = document.createElement("button");
    button.className = "history-item";
    button.textContent = row.question;
    button.onclick = () => guarded(async () => showCase(await api("/api/cases/" + row.id)));
    $("history").append(button);
  });
}

async function showCase(row) {
  activeCase = row;
  activeDraft = null;
  $("case-panel").hidden = false;
  $("draft-panel").hidden = false;
  $("draft-preview").hidden = true;
  $("case-id").textContent = row.id;
  $("case-status").textContent = ({open: "В работе", needs_input: "Нужно уточнение",
    answered: "Ответ подготовлен", escalated: "Нужен специалист"})[row.status] || row.status;
  $("answer").textContent = row.answer.text || "";
  $("notification").textContent = JSON.stringify(row.notification, null, 2);
  $("events").textContent = JSON.stringify(row.events, null, 2);
  $("sources").replaceChildren();
  row.sources.forEach((source) => {
    const block = document.createElement("details");
    const title = document.createElement("summary");
    const used = row.answer.source_ids.includes(source.source_id);
    title.textContent = (used ? "Источник ответа: " : "Найдено поиском: ") + source.title + " · " + source.locator;
    const text = document.createElement("p");
    text.textContent = source.text;
    block.append(title, text);
    $("sources").append(block);
  });
  $("draft-text").value = "По обращению " + row.id.slice(0, 8) + " подготовлен ответ";
  if (row.draft_ids.length) {
    showDraft(await api("/api/drafts/" + row.draft_ids.at(-1)));
  }
}

function showDraft(draft) {
  activeDraft = draft;
  $("draft-preview").hidden = false;
  $("draft-data").textContent = [
    "Получатель: " + draft.payload.phone,
    "Канал: " + ({sms: "SMS", push: "Push", push_first: "Push с резервной SMS"})[draft.payload.strategy],
    "Текст: " + draft.payload.text,
    "Версия: " + draft.version,
    "Состояние: " + ({pending: "Ожидает решения", approved: "Подтверждено", submitted: "Принято сервисом",
      unknown: "Результат запроса неизвестен", rejected: "Отклонено", superseded: "Заменено новым черновиком"})[draft.status],
  ].join("\n");
  $("draft-result").textContent = draft.result && Object.keys(draft.result).length
    ? JSON.stringify(draft.result, null, 2) : "";
  $("approve").disabled = !["pending", "unknown", "approved"].includes(draft.status);
  $("reject").disabled = draft.status !== "pending";
  $("delivery").disabled = draft.status !== "submitted";
  $("phone").value = draft.payload.phone;
  $("strategy").value = draft.payload.strategy;
  $("draft-text").value = draft.payload.text;
}

$("connect").onclick = () => guarded(async () => {
  const profile = await api("/api/profile");
  sessionStorage.setItem("support-token", $("token").value);
  $("profile").textContent = profile.demo_mode
    ? "Демонстрационный режим: сценарные ответы, имитация доставки"
    : profile.chat_provider + " · " + profile.chat_model;
  await refresh();
});
$("refresh").onclick = () => guarded(refresh);
$("question-form").onsubmit = (event) => {
  event.preventDefault();
  guarded(async () => {
    const button = event.submitter;
    button.disabled = true;
    try {
      const row = await api("/api/cases", {method: "POST", body: JSON.stringify({
        question: $("question").value, intent: $("intent").value,
        notification_id: $("notification-id").value.trim() || null,
      })});
      await showCase(row);
      await refresh();
    } finally { button.disabled = false; }
  });
};
$("clarify-form").onsubmit = (event) => {
  event.preventDefault();
  guarded(async () => showCase(await api("/api/cases/" + activeCase.id + "/messages", {
    method: "POST", body: JSON.stringify({
      text: $("clarification").value,
      notification_id: $("clarify-notification").value.trim() || null,
    }),
  })));
};
$("draft-form").onsubmit = (event) => {
  event.preventDefault();
  guarded(async () => {
    const editing = activeDraft && activeDraft.status === "pending";
    const path = editing ? "/api/drafts/" + activeDraft.id : "/api/cases/" + activeCase.id + "/drafts";
    showDraft(await api(path, {
    method: editing ? "PATCH" : "POST", body: JSON.stringify({
      phone: $("phone").value, text: $("draft-text").value, strategy: $("strategy").value,
      ...(editing ? {version: activeDraft.version} : {}),
    }),
    }));
  });
};
for (const [id, approved] of [["approve", true], ["reject", false]]) {
  $(id).onclick = () => guarded(async () => {
    if (approved && (
      $("phone").value !== activeDraft.payload.phone ||
      $("strategy").value !== activeDraft.payload.strategy ||
      $("draft-text").value !== activeDraft.payload.text
    )) throw new Error("Сохраните изменённый черновик перед подтверждением");
    $(id).disabled = true;
    try {
      showDraft(await api("/api/drafts/" + activeDraft.id + "/decision", {
        method: "POST", body: JSON.stringify({version: activeDraft.version, approved}),
      }));
    } finally {
      if (activeDraft) showDraft(activeDraft);
    }
  });
}
$("delivery").onclick = () => guarded(async () => {
  const state = await api("/api/drafts/" + activeDraft.id + "/delivery");
  $("draft-result").textContent = JSON.stringify(state, null, 2);
});
