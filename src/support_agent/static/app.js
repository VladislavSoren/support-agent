"use strict";
const $ = (id) => document.getElementById(id);
let activeCase = null;
let activeDraft = null;
let telegramCodeTimer;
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
  if (response.status === 204) return;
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
  const filters = new URLSearchParams();
  if ($("history-mode").value) filters.set("mode", $("history-mode").value);
  for (const bound of ["from", "to"]) {
    const value = $("history-" + bound).value;
    if (value) filters.set("completed_" + bound, new Date(value).toISOString());
  }
  const rows = await api("/api/cases" + (filters.size ? "?" + filters : ""));
  $("history").replaceChildren();
  if (!rows.length) $("history").textContent = "Обращений не найдено";
  rows.forEach((row) => {
    const button = document.createElement("button");
    button.className = "history-item";
    button.textContent = row.question;
    button.onclick = () => guarded(async () => showCase(await api("/api/cases/" + row.id)));
    $("history").append(button);
  });
}

const modes = {
  workflow: "Сценарий", agent: "Выбор инструментов", plan: "Короткий план", react: "ReAct",
  vector: "Векторный поиск", bm25: "BM25", hybrid: "Гибридный поиск",
  "hybrid+reranker": "Гибридный поиск с реранкером",
};
const actionNames = {
  get_notification_status: "Получение статуса", search_knowledge: "Поиск инструкций",
  unknown_tool: "Неизвестный инструмент", invalid_tool_call: "Некорректный вызов",
  answer: "Подготовка ответа",
};

function showRun(events) {
  const run = events.findLast((event) => event.kind === "investigation_completed")?.details;
  $("run-diagnostics").hidden = !run;
  if (!run) return;
  const parts = [modes[run.mode], modes[run.search_mode]];
  const degradations = {
    embeddings_unavailable: "Эмбеддинги временно недоступны",
    reranker_unavailable: "Реранкер временно недоступен",
  };
  parts.push(degradations[run.search_degradation]);
  if (run.plan?.length) {
    parts.push("План " + run.plan.map((action) => actionNames[action]).join(" → "));
    parts.push("Подзадач с источниками: " + run.covered_topics);
  }
  if (typeof run.total_ms === "number") parts.push(Math.round(run.total_ms) + " мс");
  if (run.status === "escalated") {
    const reasons = {
      evidence: "Недостаточно подтверждённых сведений", timeout: "Истекло время обработки",
      budget: "Достигнут лимит обработки", validation: "Результат не прошёл проверку",
      dependency: "Сбой связанного сервиса", unspecified: "Требуется проверка специалистом",
    };
    parts.push(reasons[run.reason]);
  }
  $("run-profile").textContent = parts.filter(Boolean).join(" · ");
  $("run-diagnostics").open = false;
  $("run-actions").replaceChildren();
  const status = {ok: "выполнено", rejected: "отклонено", unavailable: "недоступно"};
  const outcomes = {
    empty_search: "инструкции не найдены", duplicate_call: "шаг уже выполнялся",
    decision_mismatch: "вызов расходится с выбранным шагом",
  };
  for (const action of run.actions || []) {
    const item = document.createElement("li");
    const result = action.notification_status
      || outcomes[action.outcome]
      || (action.source_count ? "источников найдено " + action.source_count : status[action.status]);
    item.textContent = [actionNames[action.tool], result].filter(Boolean).join(" · ");
    $("run-actions").append(item);
  }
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
  showRun(row.events);
  $("sources").replaceChildren();
  const answerSources = $("answer-sources");
  answerSources.replaceChildren();
  row.sources.forEach((source, index) => {
    const block = document.createElement("details");
    block.id = "case-source-" + index;
    const title = document.createElement("summary");
    const used = row.answer.source_ids?.includes(source.source_id);
    title.textContent = (used ? "Источник ответа: " : "Найдено поиском: ") + source.title + " · " + source.locator;
    if (used) {
      const item = document.createElement("li");
      const link = document.createElement("a");
      link.href = "#" + block.id;
      link.textContent = source.title + " · " + source.locator;
      link.onclick = () => { block.open = true; };
      item.append(link);
      answerSources.append(item);
    }
    const text = document.createElement("p");
    text.textContent = source.text;
    block.append(title, text);
    const provenance = [];
    if (source.document_sha256) provenance.push("Версия " + source.document_sha256);
    if (source.index_generation) provenance.push("Индекс " + source.index_generation);
    if (provenance.length) {
      const version = document.createElement("small");
      version.className = "muted";
      version.textContent = provenance.join(" · ");
      block.append(version);
    }
    $("sources").append(block);
  });
  answerSources.hidden = !answerSources.childElementCount;
  $("draft-text").value = "По обращению " + row.id.slice(0, 8) + " подготовлен ответ";
  if (row.draft_ids.length) {
    showDraft(await api("/api/drafts/" + row.draft_ids.at(-1)));
  }
}

function showDraft(draft) {
  activeDraft = draft;
  $("draft-preview").hidden = false;
  $("draft-data").textContent = [
    "ID черновика: " + draft.id,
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
  $("approve").textContent = draft.status === "unknown"
    ? "Подтвердить повтор запроса" : "Подтвердить отправку";
  $("delivery").disabled = !draft.result?.notification_id;
  $("phone").value = draft.payload.phone;
  $("strategy").value = draft.payload.strategy;
  $("draft-text").value = draft.payload.text;
}

$("connect").onclick = () => guarded(async () => {
  clearTelegramCode();
  $("telegram").hidden = true;
  activeCase = null;
  activeDraft = null;
  $("case-panel").hidden = true;
  $("draft-panel").hidden = true;
  $("history").replaceChildren();
  const profile = await api("/api/profile");
  $("telegram").hidden = !profile.telegram_enabled;
  sessionStorage.setItem("support-token", $("token").value);
  $("profile").textContent = profile.demo_mode
    ? "Демонстрационный режим: сценарные ответы, имитация доставки"
    : [profile.chat_model, modes[profile.investigation_mode], modes[profile.search_mode]].filter(Boolean).join(" · ");
  await refresh();
  if (linkedCase) await openLinkedCase();
});
// Очищаем одноразовый код при смене сотрудника и по окончании его срока.
function clearTelegramCode() {
  clearTimeout(telegramCodeTimer);
  $("telegram-result").textContent = "";
  $("telegram-result").hidden = true;
}
$("token").addEventListener("input", () => {
  clearTelegramCode();
  $("telegram").hidden = true;
});
$("telegram-code").onclick = () => guarded(async () => {
  clearTelegramCode();
  const button = $("telegram-code");
  button.disabled = true;
  const token = $("token").value;
  try {
    const {code, expires_in} = await api("/api/telegram/link-code", {method: "POST"});
    if (token !== $("token").value || $("telegram").hidden) return;
    $("telegram-result").textContent = "Отправьте боту в личном чате в течение "
      + Math.floor(expires_in / 60) + " минут: /link " + code;
    $("telegram-result").hidden = false;
    telegramCodeTimer = setTimeout(clearTelegramCode, expires_in * 1000);
  } finally { button.disabled = false; }
});
$("telegram-revoke").onclick = () => guarded(async () => {
  clearTelegramCode();
  await api("/api/telegram/link", {method: "DELETE"});
  $("telegram-result").textContent = "Telegram отключён.";
  $("telegram-result").hidden = false;
});
$("refresh").onclick = () => guarded(refresh);
const dashboardFilters = new URLSearchParams(window.location.search);
const linkedCase = dashboardFilters.get("case")?.match(
  /^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$/i,
)?.[0];
// Источник открывается после авторизованного чтения принадлежащего сотруднику обращения.
async function openLinkedCase() {
  await showCase(await api("/api/cases/" + linkedCase));
  if (/^#case-source-\d+$/.test(window.location.hash)) {
    const source = $(window.location.hash.slice(1));
    if (source) {
      source.open = true;
      source.scrollIntoView();
    }
  }
}
const dashboardMode = dashboardFilters.get("var-mode");
if (["workflow", "agent", "plan", "react"].includes(dashboardMode)) $("history-mode").value = dashboardMode;
for (const bound of ["from", "to"]) {
  const value = dashboardFilters.get(bound);
  if (value && /^\d{1,13}$/.test(value)) {
    const date = new Date(Number(value));
    const local = new Date(date.getTime() - date.getTimezoneOffset() * 60000);
    $("history-" + bound).value = local.toISOString().slice(0, 19);
  }
}
$("history-filters").open = Boolean($("history-mode").value || $("history-from").value || $("history-to").value);
$("history-form").onsubmit = (event) => {
  event.preventDefault();
  guarded(refresh);
};
$("clear-history-filters").onclick = () => {
  for (const id of ["history-mode", "history-from", "history-to"]) $(id).value = "";
  guarded(refresh);
};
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
if (linkedCase && $("token").value) $("connect").click();
