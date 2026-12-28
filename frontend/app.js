"use strict";

const MAX_UPLOAD_BYTES = 5 * 1024 * 1024;
const TERMINAL_STATUSES = new Set([
  "SUCCEEDED",
  "INSUFFICIENT_EVIDENCE",
  "REJECTED",
  "FAILED",
]);
const form = document.querySelector("#job-form");
const statusMessage = document.querySelector("#status-message");
const reviewSection = document.querySelector("#review-section");
const reviewContent = document.querySelector("#review-content");
const jobStatus = document.querySelector("#job-status");
const drawer = document.querySelector("#evidence-drawer");
const drawerEvidence = document.querySelector("#drawer-evidence");
const drawerBackdrop = document.querySelector("#drawer-backdrop");
const presentCheckbox = document.querySelector("#present-role");
const endInput = form.elements.end;

let activeJobId = null;
let currentOutput = null;
let gateReport = { violations: [], warnings: [], exportAllowed: false };
let exportAttempt = 0;
let judgeEnabled = false;
let evidenceById = new Map();
let allEvidenceIds = [];

function node(tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
}

function setStatus(message, kind = "busy") {
  statusMessage.hidden = false;
  statusMessage.dataset.kind = kind;
  statusMessage.textContent = message;
}

function hideStatus() {
  statusMessage.hidden = true;
  statusMessage.textContent = "";
}

async function responseJson(response, allowUnprocessable = false) {
  let payload;
  try {
    payload = await response.json();
  } catch {
    throw new Error(`The server returned an unreadable response (${response.status}).`);
  }
  if (!response.ok && !(allowUnprocessable && response.status === 422)) {
    throw new Error(payload.error || `The request failed (${response.status}).`);
  }
  return payload;
}

async function api(path, options = {}, allowUnprocessable = false) {
  const response = await fetch(path, {
    ...options,
    headers: { "Content-Type": "application/json", ...options.headers },
  });
  return responseJson(response, allowUnprocessable);
}

function addEvidenceButton(parent, ids, label = "View evidence") {
  const button = node("button", "evidence-link", `${label} · ${ids.length}`);
  button.type = "button";
  button.addEventListener("click", () => openEvidence(ids));
  parent.append(button);
}

function addField(parent, labelText, value, options = {}) {
  const input = node(options.multiline ? "textarea" : "input", `edit-control ${options.className || ""}`);
  input.value = value ?? "";
  if (options.multiline) input.rows = options.rows || 3;
  if (options.maxLength) input.maxLength = options.maxLength;
  input.setAttribute("aria-label", labelText);
  input.addEventListener("input", () => {
    options.update(input.value);
    invalidateExport();
  });
  parent.append(input);
  return input;
}

function invalidateDownload() {
  const link = document.querySelector("#markdown-download");
  if (!link) return;
  URL.revokeObjectURL(link.href);
  link.remove();
}

function clearExportVerdict() {
  gateReport = null;
  invalidateDownload();
  reviewContent.querySelectorAll(".validation-result, .inline-findings").forEach((element) => element.remove());
  reviewContent.querySelectorAll("[data-bullet-index]").forEach((field) => {
    field.removeAttribute("aria-describedby");
    field.removeAttribute("aria-invalid");
  });
}

function setExportStatus(message, kind = "busy") {
  const status = document.querySelector("#export-status");
  if (!status) return;
  status.dataset.kind = kind;
  status.textContent = message;
}

function invalidateExport() {
  exportAttempt += 1;
  clearExportVerdict();
  const button = reviewContent.querySelector(".export-row button");
  if (button) button.removeAttribute("aria-disabled");
  hideStatus();
  setExportStatus("Changes not checked. Validate this revision before downloading.");
}

function addFindingSection(parent, title, findings, warning = false, targets = new Map()) {
  if (!Array.isArray(findings) || findings.length === 0) return;
  const section = node("div", "review-card");
  section.append(node("h3", "", title));
  const list = node("ul", "finding-list");
  findings.forEach((finding) => {
    const item = node("li", `finding${warning ? " warning" : ""}`, finding);
    const field = targets.get(finding);
    if (field) {
      const jump = node("button", "text-button finding-jump", `Go to bullet ${Number(field.dataset.bulletIndex) + 1}`);
      jump.type = "button";
      jump.addEventListener("click", () => field.focus());
      item.append(" ", jump);
    }
    list.append(item);
  });
  section.append(list);
  parent.append(section);
}

function makeStatementCard(index, title, evidenceIds, onRemove) {
  const card = node("article", "statement");
  const head = node("div", "statement-head");
  head.append(node("span", "statement-number", `${String(index + 1).padStart(2, "0")} / ${title}`));
  const actions = node("div", "statement-actions");
  addEvidenceButton(actions, evidenceIds);
  const remove = node("button", "text-button danger", "Remove");
  remove.type = "button";
  remove.addEventListener("click", () => {
    invalidateExport();
    onRemove();
  });
  actions.append(remove);
  head.append(actions);
  card.append(head);
  return card;
}

function renderEvidenceDrawer(ids) {
  renderEvidenceCards(ids);
  renderAnswersInDrawer(ids);
}

function renderEvidenceCards(ids) {
  drawerEvidence.replaceChildren();
  const evidence = ids.map((id) => evidenceById.get(id)).filter(Boolean);
  if (evidence.length === 0) {
    drawerEvidence.append(node("p", "empty-state", "No supporting records were attached to this statement."));
    return;
  }
  evidence.forEach((record) => {
    const card = node("article", "evidence-card");
    const head = node("div", "evidence-card-head");
    head.append(node("h3", "evidence-title", record.title || "Untitled record"));
    head.append(node("span", "evidence-id", record.id));
    card.append(head);
    card.append(node("p", "evidence-type", RECORD_TYPES[record.type] || record.type || "Activity"));
    if (record.description) card.append(node("p", "evidence-description", record.description));

    const details = node("div", "evidence-details");
    const addDetail = (label, values) => {
      if (!Array.isArray(values) || values.length === 0) return;
      const detail = node("div", "evidence-detail");
      detail.append(node("strong", "", label));
      detail.append(document.createTextNode(values.join(", ")));
      details.append(detail);
    };
    addDetail("Labels", record.labels);
    addDetail("Files", record.files);
    if (Array.isArray(record.issues)) {
      record.issues.forEach((issue) => {
        const detail = node("div", "evidence-detail");
        detail.append(node("strong", "", `Linked issue · ${issue.state || "unknown state"}`));
        detail.append(document.createTextNode(issue.title || "Untitled issue"));
        if (issue.body) detail.append(document.createTextNode(`\n${issue.body}`));
        details.append(detail);
        addDetail("Issue labels", issue.labels);
      });
    }
    if (details.childElementCount > 0) card.append(details);
    drawerEvidence.append(card);
  });
}

function openEvidence(ids) {
  renderEvidenceDrawer(ids);
  drawer.classList.add("open");
  drawer.setAttribute("aria-hidden", "false");
  drawerBackdrop.hidden = false;
  document.querySelector("#close-drawer").focus();
}

function closeEvidence() {
  drawer.classList.remove("open");
  drawer.setAttribute("aria-hidden", "true");
  drawerBackdrop.hidden = true;
}

function renderSummary(parent) {
  const card = node("section", "review-card");
  card.append(node("h3", "", "Professional summary"));
  const ids = allEvidenceIds;
  addField(card, "Professional summary", currentOutput.professionalSummary, {
    multiline: true,
    rows: 4,
    maxLength: 600,
    className: "summary-editor",
    update: (value) => {
      currentOutput.professionalSummary = value.trim() ? value : null;
    },
  });
  addEvidenceButton(card, ids, "View supporting context");
  parent.append(card);
}

function renderSkills(parent) {
  const section = node("section", "review-card");
  section.append(node("h3", "", "Demonstrated skills"));
  const list = node("div", "statement-list");
  currentOutput.skills.forEach((skill, skillIndex) => {
    const group = node("article", "statement");
    const groupHead = node("div", "statement-head");
    groupHead.append(node("span", "statement-number", `SKILL GROUP ${String(skillIndex + 1).padStart(2, "0")}`));
    const groupActions = node("div", "statement-actions");
    addEvidenceButton(groupActions, skill.evidenceIds);
    const removeGroup = node("button", "text-button danger", "Remove group");
    removeGroup.type = "button";
    removeGroup.addEventListener("click", () => {
      invalidateExport();
      currentOutput.skills.splice(skillIndex, 1);
      renderReview();
    });
    groupActions.append(removeGroup);
    groupHead.append(groupActions);
    group.append(groupHead);
    addField(group, "Skill category", skill.category, {
      maxLength: 60,
      update: (value) => { skill.category = value; },
    });

    skill.items.forEach((item, itemIndex) => {
      const itemCard = makeStatementCard(itemIndex, "SKILL", skill.evidenceIds, () => {
        if (skill.items.length === 1) currentOutput.skills.splice(skillIndex, 1);
        else skill.items.splice(itemIndex, 1);
        renderReview();
      });
      addField(itemCard, "Skill name", item.name, {
        maxLength: 60,
        update: (value) => { item.name = value; },
      });
      addField(itemCard, "Evidence quote", item.quote, {
        maxLength: 120,
        className: "quote-control",
        update: (value) => { item.quote = value; },
      });
      group.append(itemCard);
    });
    list.append(group);
  });
  if (currentOutput.skills.length === 0) list.append(node("p", "empty-state", "No skill statements remain."));
  section.append(list);
  parent.append(section);
}

function renderBullets(parent) {
  const section = node("section", "review-card");
  section.append(node("h3", "", "Experience statements"));
  const list = node("div", "statement-list");
  currentOutput.experience.bullets.forEach((bullet, index) => {
    const card = makeStatementCard(index, "BULLET", bullet.evidenceIds, () => {
      currentOutput.experience.bullets.splice(index, 1);
      renderReview();
    });
    const field = addField(card, "Experience statement", bullet.text, {
      multiline: true,
      rows: 3,
      maxLength: 400,
      update: (value) => { bullet.text = value; },
    });
    field.dataset.bulletIndex = index;
    list.append(card);
  });
  if (currentOutput.experience.bullets.length === 0) {
    list.append(node("p", "empty-state", "No experience statements remain."));
  }
  section.append(list);
  parent.append(section);
}

function renderExportFindings() {
  if (!gateReport) return;
  const { violations, warnings, bulletFindings } = gateReport;
  const fields = reviewContent.querySelectorAll("[data-bullet-index]");
  const errors = new Map();
  const notes = new Map();
  for (const finding of Array.isArray(bulletFindings) ? bulletFindings : []) {
    if (!finding || !Number.isInteger(finding.bulletIndex) || finding.bulletIndex < 0
        || typeof finding.message !== "string") continue;
    const field = fields[finding.bulletIndex];
    const isError = finding.severity === "error";
    if (!field || (!isError && finding.severity !== "warning")
        || !(isError ? violations : warnings).includes(finding.display)) continue;
    let list = field.nextElementSibling;
    if (!list?.classList.contains("inline-findings")) {
      list = node("ul", "finding-list inline-findings");
      list.id = `bullet-findings-${finding.bulletIndex}`;
      field.after(list);
      field.setAttribute("aria-describedby", list.id);
    }
    if (isError) field.setAttribute("aria-invalid", "true");
    list.append(node("li", `finding${isError ? "" : " warning"}`, `${isError ? "Fix: " : "Note: "}${finding.message}`));
    (isError ? errors : notes).set(finding.display, field);
  }
  const verdict = node("div", "validation-result");
  addFindingSection(verdict, "Validation findings", violations, false, errors);
  addFindingSection(verdict, "Review notes", warnings.filter((warning) =>
    notes.has(warning) || !(currentOutput.warnings || []).includes(warning)), true, notes);
  reviewContent.querySelector(".export-row").before(verdict);
}

function renderReview() {
  const previousStatus = document.querySelector("#export-status");
  const exportStatus = previousStatus || node("p", "status-message export-status");
  exportStatus.id = "export-status";
  exportStatus.setAttribute("role", "status");
  invalidateDownload();
  reviewContent.replaceChildren();
  if (!currentOutput) return;

  const output = currentOutput;
  const experience = output.experience || {};
  const meta = node("section", "review-card");
  meta.append(node("p", "section-label", "Confirmed by you"));
  const heading = node("p", "experience-meta");
  const strong = node("strong", "", `${experience.role || ""} · ${experience.company || ""}`);
  heading.append(strong);
  heading.append(document.createTextNode(`\n${experience.startDate || ""} — ${experience.endDate || ""}`));
  meta.append(heading);
  reviewContent.append(meta);

  if (typeof output.professionalSummary !== "undefined") renderSummary(reviewContent);
  renderSkills(reviewContent);
  renderBullets(reviewContent);
  addFindingSection(reviewContent, "Generation notes", output.warnings, true);
  reviewContent.append(exportStatus);
  const exportRow = node("div", "export-row");
  exportRow.append(node("p", "export-note", judgeEnabled
    ? "The server checks this exact draft against its original evidence. If it blocks a claim, correct or remove it before trying again."
    : "This deployment has no claim judge. Export checks only the deterministic rules."));
  const exportButton = node("button", "button button-primary", "Validate edits for export");
  exportButton.type = "button";
  exportButton.addEventListener("click", exportMarkdown);
  exportRow.append(exportButton);
  reviewContent.append(exportRow);
  renderExportFindings();
}

function renderResult(result, jobId) {
  activeJobId = jobId;
  judgeEnabled = Boolean(result.judgeModel);
  evidenceById = new Map((result.evidence || []).map((record) => [record.id, record]));
  allEvidenceIds = [...evidenceById.keys()];
  jobStatus.textContent = result.status || "Ready";
  jobStatus.dataset.state = result.status === "ok" ? "SUCCEEDED" : result.status;
  reviewSection.hidden = false;

  if (!result.output) {
    currentOutput = null;
    gateReport = { violations: result.violations || [], warnings: result.warnings || [], exportAllowed: false };
    reviewContent.replaceChildren(node("p", "empty-state", "No draft was produced. Check the job status and try again with sufficient evidence."));
    return;
  }
  currentOutput = JSON.parse(JSON.stringify(result.output));
  gateReport = {
    violations: result.violations || [],
    warnings: result.warnings || [],
    exportAllowed: Boolean(result.exportAllowed),
  };
  renderReview();
  setExportStatus(gateReport.exportAllowed
    ? "Draft ready to review. Validate the current text before downloading."
    : "This draft is not exportable yet. Correct the findings, then validate it again.",
  gateReport.exportAllowed ? "busy" : "error");
}

function setJobStatus(status) {
  jobStatus.textContent = status.replaceAll("_", " ");
  jobStatus.dataset.state = status;
}

async function pollJob(jobId) {
  const deadline = Date.now() + 15 * 60 * 1000;
  while (Date.now() < deadline) {
    const job = await api(`/api/jobs/${encodeURIComponent(jobId)}`);
    setJobStatus(job.status || "PROCESSING");
    if (TERMINAL_STATUSES.has(job.status)) {
      if (!job.resultUrl) {
        const message = job.error
          ? `The job finished without a result (${job.error}).`
          : `The job finished with status ${job.status.replaceAll("_", " ").toLowerCase()}.`;
        setStatus(message, job.status === "SUCCEEDED" ? "success" : "error");
        reviewSection.hidden = false;
        reviewContent.replaceChildren(node("p", "empty-state", message));
        return;
      }
      const result = await responseJson(await fetch(job.resultUrl));
      renderResult(result, jobId);
      setStatus("The activity is ready. Review each statement and open its evidence drawer before export.", "success");
      if (result.ledger && result.ledger.saved) await loadQuestions(DEFAULT_LEDGER);
      return;
    }
    setStatus(`Processing activity · ${job.status.replaceAll("_", " ").toLowerCase()}. This may take a few minutes.`);
    await new Promise((resolve) => window.setTimeout(resolve, 2500));
  }
  throw new Error("The job is still running. You can wait and refresh the status, or try again later.");
}

async function submitJob(event) {
  event.preventDefault();
  const submitButton = form.querySelector('button[type="submit"]');
  const file = form.elements.activity.files[0];
  if (!file) {
    setStatus("Choose an activity JSON file before generating a review.", "error");
    return;
  }
  if (file.size > MAX_UPLOAD_BYTES) {
    setStatus("The activity file exceeds the 5 MB upload limit.", "error");
    return;
  }

  submitButton.disabled = true;
  invalidateExport();
  reviewSection.hidden = true;
  questionsSection.hidden = true; // an answer saved while the job runs would make the job's own save of the ledger lose the race
  currentOutput = null;
  hideStatus();
  try {
    const formData = new FormData(form);
    const payload = {
      company: formData.get("company"),
      role: formData.get("role"),
      start: formData.get("start"),
      end: presentCheckbox.checked ? "Present" : formData.get("end"),
      strategy: formData.get("strategy"),
    };
    const vacancy = String(formData.get("vacancy") || "").trim();
    if (vacancy) payload.vacancy = vacancy;
    payload.ledgerId = DEFAULT_LEDGER;

    setStatus("Creating a private job and preparing the upload.", "busy");
    const created = await api("/api/jobs", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    const upload = new FormData();
    Object.entries(created.upload.fields).forEach(([key, value]) => upload.append(key, value));
    upload.append("file", file);

    setStatus("Uploading activity to the private S3 bucket.", "busy");
    const uploadResponse = await fetch(created.upload.url, { method: "POST", body: upload });
    if (!uploadResponse.ok) throw new Error(`Activity upload failed (${uploadResponse.status}).`);
    setJobStatus("WAITING FOR PROCESSOR");
    reviewSection.hidden = false;
    reviewContent.replaceChildren(node("p", "empty-state", "The private processor is starting. Status will update here."));
    await pollJob(created.jobId);
  } catch (error) {
    setStatus(error instanceof Error ? error.message : "The request could not be completed.", "error");
  } finally {
    submitButton.disabled = false;
    renderQuestions();
  }
}

async function waitForExport(path, validationId, stillCurrent) {
  if (!/^[a-f0-9]{64}$/.test(validationId)) throw new Error("Invalid export validation ID.");
  const deadline = Date.now() + 20 * 60 * 1000;
  while (stillCurrent() && Date.now() < deadline) {
    const result = await api(`${path}/${validationId}`);
    if (result.status !== "PENDING") return result;
    await new Promise((resolve) => window.setTimeout(resolve, 2500));
  }
  if (stillCurrent()) throw new Error("time_limit");
  return null;
}

async function exportMarkdown() {
  const button = reviewContent.querySelector(".export-row button");
  if (!activeJobId || !currentOutput || !button || button.getAttribute("aria-disabled") === "true") return;
  const draft = JSON.stringify(currentOutput);
  const attempt = ++exportAttempt;
  const jobId = activeJobId;
  const path = `/api/jobs/${encodeURIComponent(jobId)}/export`;
  const stillCurrent = () => attempt === exportAttempt;
  clearExportVerdict();
  button.setAttribute("aria-disabled", "true");
  setExportStatus("Validating this revision. You can keep editing while it runs.");
  try {
    let result = await api(path, {
      method: "POST",
      body: `{"output":${draft}}`,
    }, true);
    if (!stillCurrent()) return;
    if (result.validationId) {
      judgeEnabled = true;
      result = await waitForExport(path, result.validationId, stillCurrent);
    }
    if (!result || !stillCurrent()) return;
    if (result.status === "FAILED") throw new Error(result.error);
    gateReport = {
      violations: result.violations || [],
      warnings: result.warnings || [],
      bulletFindings: result.bulletFindings,
      exportAllowed: Boolean(result.exportAllowed),
    };
    renderExportFindings();
    if (!result.exportAllowed) {
      setExportStatus("Export blocked. Correct or remove the flagged text, then validate again.", "error");
      return;
    }
    if (typeof result.markdown !== "string") {
      throw new Error("The server returned no Markdown. Validate this revision again before downloading.");
    }
    const blob = new Blob([result.markdown], { type: "text/markdown;charset=utf-8" });
    const link = node("a", "button button-secondary", "Download Markdown");
    link.id = "markdown-download";
    link.href = URL.createObjectURL(blob);
    link.download = `resume-evidence-${jobId.slice(0, 8)}.md`;
    reviewContent.querySelector(".export-row").append(link);
    setExportStatus("This revision is ready to download.", "success");
  } catch (error) {
    if (stillCurrent()) setExportStatus(friendlyError(error), "error");
  } finally {
    if (stillCurrent()) {
      const currentButton = reviewContent.querySelector(".export-row button");
      if (currentButton) currentButton.removeAttribute("aria-disabled");
    }
  }
}

const DEFAULT_LEDGER = "default"; // one saved history per signed-in user; the user never names it
const FRIENDLY_ERRORS = {
  export_unavailable: "The server could not finish validation. Nothing was exported. Generate a new draft before trying again.",
  judge_failed: "The claim judge did not finish. Nothing was exported. Generate a new draft before trying again.",
  judge_unavailable: "The claim judge is unavailable. Nothing was exported.",
  regenerate_for_export: "The original evidence could not be verified. Generate a new draft before exporting.",
  time_limit: "Validation ran out of time. Nothing was exported. Try a new draft with a shorter period.",
  validation_not_found: "The validation is no longer available. Generate a new draft before exporting.",
  ledger_conflict: "Your saved answers changed while you were answering, for example because a job just finished. Reload the page and answer again.",
  ledger_store_error: "Your saved answers could not be read or saved. Try again in a moment.",
  invalid_ledger: "Your saved history is damaged and cannot be used.",
};
const KIND_LABELS = { figure: "Figure", scope: "Scope", attribution: "Attribution", period: "Period" };
const RECORD_TYPES = { pull_request: "Pull request", commit: "Commit", adr: "Decision record" };
const questionsSection = document.querySelector("#questions-section");
const questionsContent = document.querySelector("#questions-content");
const questionsCount = document.querySelector("#questions-count");
const answerStatus = document.querySelector("#answer-status");

let ledgerId = null;
let ledgerData = null;

function friendlyError(error) {
  const message = error instanceof Error ? error.message : "";
  return FRIENDLY_ERRORS[message] || message || "The request could not be completed.";
}

function ledgerPath(id, route) {
  return `/api/ledgers/${encodeURIComponent(id)}/${route}`;
}

function shownAnswer(answer) {
  if (!answer) return "";
  if (answer.exclude) return "Not your work";
  if (Array.isArray(answer.range) && answer.range.length === 2) return `Excluded ${answer.range[0]} to ${answer.range[1]}`;
  return answer.text || "No number";
}

function answeredFor(ids) {
  if (!ledgerData) return [];
  const wanted = new Set(ids);
  const themes = new Set(
    ledgerData.themes.filter((theme) => theme.evidenceIds.some((id) => wanted.has(id))).map((theme) => theme.id),
  );
  return ledgerData.questions.filter((question) => question.status === "answered"
    && (wanted.has(question.anchorId) || (question.themeId && themes.has(question.themeId))));
}

function renderAnswersInDrawer(ids) {
  const answered = answeredFor(ids);
  if (answered.length === 0) return;
  const block = node("section", "answers-block");
  block.append(node("h3", "", "Your answers"));
  answered.forEach((question) => {
    const item = node("article", "answer-item");
    if (question.anchor && question.anchor.title) item.append(node("p", "answer-about", question.anchor.title));
    item.append(node("p", "answer-question", question.question));
    item.append(node("p", "answer-text", shownAnswer(question.answer)));
    block.append(item);
  });
  drawerEvidence.prepend(block);
}

function groupByTheme(questions) {
  const groups = new Map();
  questions.forEach((question) => {
    const key = question.themeId || "";
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(question);
  });
  return groups;
}

function answerRequest(item, card) {
  return async () => {
    const buttons = card.querySelectorAll("button");
    const message = card.querySelector(".question-error");
    message.textContent = "";
    const focusedBeforeSave = document.activeElement;
    const hadFocus = card.contains(focusedBeforeSave);
    buttons.forEach((button) => { button.disabled = true; });
    try {
      const result = await api(ledgerPath(ledgerId, "answers"), {
        method: "POST",
        body: JSON.stringify({ answers: [item] }),
      }, true);
      if (result.error) {
        message.textContent = (result.problems || [result.error]).join(" ");
        return;
      }
      ledgerData = result;
      const restoreFocus = card.contains(document.activeElement)
        || (hadFocus && document.activeElement === document.body);
      renderQuestions();
      answerStatus.textContent = item.skip
        ? "Question skipped."
        : "Answer saved. Generate again to apply it to your draft.";
      if (restoreFocus) answerStatus.focus();
    } catch (error) {
      message.textContent = friendlyError(error);
    } finally {
      buttons.forEach((button) => { button.disabled = false; });
    }
  };
}

function actionButton(card, label, item, className = "text-button") {
  const button = node("button", className, label);
  button.type = "button";
  button.addEventListener("click", answerRequest(item, card));
  return button;
}

function questionCard(question) {
  const card = node("article", "statement question-card");
  const head = node("div", "statement-head");
  head.append(node("span", "statement-number", (KIND_LABELS[question.kind] || question.kind).toUpperCase()));
  const headActions = node("div", "statement-actions");
  if (evidenceById.has(question.anchorId)) addEvidenceButton(headActions, [question.anchorId], "View record");
  head.append(headActions);
  card.append(head);
  const anchor = question.anchor;
  if (anchor) {
    const about = node("p", "question-about");
    about.append(node("strong", "", anchor.title || "Untitled work"));
    about.append(document.createTextNode(`\n${[anchor.repository, anchor.date].filter(Boolean).join(" · ")}`));
    card.append(about);
  }
  card.append(node("p", "question-text", question.question));

  const actions = node("div", "question-actions");
  if (question.kind === "period") {
    const from = node("input", "edit-control period-control");
    const to = node("input", "edit-control period-control");
    [from, to].forEach((input, index) => {
      input.type = "month";
      input.setAttribute("aria-label", index === 0 ? "First month to exclude" : "Last month to exclude");
    });
    const apply = node("button", "button button-secondary", "Exclude this period");
    apply.type = "button";
    apply.addEventListener("click", () => {
      if (!from.value || !to.value) {
        card.querySelector(".question-error").textContent = "Choose the first and the last month.";
        return;
      }
      answerRequest({ id: question.id, range: [from.value, to.value] }, card)();
    });
    actions.append(from, to, apply);
  } else {
    const input = node("input", "edit-control");
    input.maxLength = 300;
    input.setAttribute("aria-label", `Your answer to ${question.id}`);
    input.placeholder = question.kind === "figure" ? "A figure you can confirm" : "Your answer";
    const save = node("button", "button button-secondary", "Save answer");
    save.type = "button";
    save.addEventListener("click", () => {
      if (!input.value.trim()) {
        card.querySelector(".question-error").textContent = "Write an answer, or use one of the other options.";
        return;
      }
      answerRequest({ id: question.id, text: input.value.trim() }, card)();
    });
    actions.append(input, save);
    if (question.kind === "figure") actions.append(actionButton(card, "No number", { id: question.id, text: "" }));
    if (question.kind === "attribution") actions.append(actionButton(card, "Not my work", { id: question.id, exclude: true }));
  }
  actions.append(actionButton(card, "Skip", { id: question.id, skip: true }));
  card.append(actions);
  const error = node("p", "question-error", "");
  error.setAttribute("role", "alert");
  card.append(error);
  return card;
}

function renderQuestions() {
  questionsContent.replaceChildren();
  questionsSection.hidden = !ledgerData;
  if (!ledgerData) return;
  const pending = ledgerData.questions.filter((question) => question.status === "pending");
  questionsCount.textContent = `${pending.length} pending`;
  if (pending.length === 0) {
    questionsContent.append(node("p", "empty-state", "No questions are waiting. Answered ones appear beside the evidence they are about."));
    return;
  }
  const names = new Map(ledgerData.themes.map((theme) => [theme.id, theme]));
  groupByTheme(pending).forEach((questions, themeId) => {
    const theme = names.get(themeId);
    const group = node("section", "review-card theme-group");
    group.append(node("h3", "", theme ? theme.name : "Other records"));
    if (theme && theme.system) group.append(node("p", "section-label", theme.system));
    const list = node("div", "statement-list");
    questions.forEach((question) => list.append(questionCard(question)));
    group.append(list);
    questionsContent.append(group);
  });
}

async function loadQuestions(id, quiet = false) {
  ledgerId = id;
  try {
    ledgerData = await api(ledgerPath(id, "questions"));
  } catch (error) {
    ledgerData = null;
    // Nothing is saved before the first job, which is not a problem to report.
    if (!(quiet && error instanceof Error && error.message === "ledger_not_found")) setStatus(friendlyError(error), "error");
  }
  renderQuestions();
}

function regenerate() {
  if (form.querySelector('button[type="submit"]').disabled) return;
  if (!form.elements.activity.files[0]) {
    setStatus("Choose the activity file again, then generate again to apply your answers.", "error");
    form.elements.activity.focus();
    return;
  }
  if (currentOutput && !window.confirm("Generating again replaces the current draft, including manual edits. Continue?")) return;
  answerStatus.textContent = "";
  form.requestSubmit();
}

form.addEventListener("submit", submitJob);
document.querySelector("#regenerate").addEventListener("click", regenerate);
loadQuestions(DEFAULT_LEDGER, true);
presentCheckbox.addEventListener("change", () => {
  endInput.disabled = presentCheckbox.checked;
  endInput.required = !presentCheckbox.checked;
});
document.querySelector("#close-drawer").addEventListener("click", closeEvidence);
drawerBackdrop.addEventListener("click", closeEvidence);
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") closeEvidence();
});
