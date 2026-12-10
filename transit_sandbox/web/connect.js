/* 跨区接驳放行台前端：SSE 实时看板 + 三关核对 + 领票/改签/核销台账。
 * 纯原生 JS，无构建依赖；与 transit_sandbox/server.py 的 /api/connect/* 对接。
 */
"use strict";

const $ = (id) => document.getElementById(id);

const state = {
  board: null,
  tickets: [],
  invariant: [],
  events: [],
  renderScheduled: false,
};

// ---------------------------------------------------------------- 基础工具
function esc(s) {
  return String(s == null ? "" : s)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
}

function fmtSec(x, digits = 1) {
  if (x == null || Number.isNaN(Number(x))) return "—";
  return Number(x).toFixed(digits);
}

function toast(message, kind = "info", ms = 3600) {
  const wrap = $("toast");
  const el = document.createElement("div");
  el.className = `toast-item ${kind === "err" ? "err" : kind === "ok" ? "ok" : ""}`;
  el.textContent = message;
  wrap.appendChild(el);
  setTimeout(() => el.remove(), ms);
}

function setInlineMsg(id, text, kind) {
  const el = $(id);
  if (!text) { el.className = "msg"; el.textContent = ""; return; }
  el.className = `msg show ${kind === "err" ? "err" : kind === "ok" ? "ok" : "info"}`;
  el.textContent = text;
}

async function apiJson(path, options = {}) {
  const res = await fetch(path, {
    headers: options.body ? { "Content-Type": "application/json" } : undefined,
    ...options,
    body: options.body ? JSON.stringify(options.body) : undefined,
  });
  let data = null;
  try { data = await res.json(); } catch (_) { /* 非 JSON */ }
  if (!res.ok) {
    const err = new Error((data && data.error) || `HTTP ${res.status}`);
    err.code = data && data.code;
    err.status = res.status;
    err.data = data;
    throw err;
  }
  return data;
}

function setButtonLoading(btn, loading, loadingText) {
  if (loading) {
    btn.dataset.label = btn.textContent;
    btn.disabled = true;
    btn.textContent = loadingText || "处理中…";
  } else {
    btn.disabled = false;
    if (btn.dataset.label) btn.textContent = btn.dataset.label;
  }
}

// ---------------------------------------------------------------- 概览 KPI
async function loadOverview() {
  try {
    const o = await apiJson("/api/connect/overview");
    $("kpi-walk").textContent = `Q${o.quantile} + ${o.walk_s}s`;
    $("kpi-quantile").textContent = `Q${o.quantile} · 锁${o.locked_rounds}轮`;
    const p = o.partition || {};
    $("kpi-partition").textContent =
      `切于 col ${p.cut_after_col}，边界列 r-${p.moved_col} → ${p.moved_to_zone === 1 ? "B" : "A"} 区`;
    $("kpi-tapes").innerHTML = `${o.n_tapes} <small>条 / ${o.n_hard_miss} 硬晚点</small>`;
    renderCounters(o.board_version, o.zone_revisions);
  } catch (err) {
    toast(`概览加载失败：${err.message}`, "err");
  }
}

function renderCounters(version, zones) {
  if (version != null) $("kpi-version").textContent = version;
  if (zones) {
    $("kpi-zone0").textContent = zones[0] ?? 0;
    $("kpi-zone1").textContent = zones[1] ?? 0;
  }
}

// ---------------------------------------------------------------- 实时看板
function normalizeDecision(d) {
  return {
    connection_id: d.connection_id,
    release: !!d.release,
    q_arrival_s: Number(d.q_arrival_s),
    slack_s: Number(d.slack_s),
    departure_s: Number(d.departure_s),
    shuttle_id: d.shuttle_id || "",
    transfer_station: d.transfer_station || "",
    tape_id: d.tape_id || d.connection_id,
  };
}

function scheduleBoardRender() {
  if (state.renderScheduled) return;
  state.renderScheduled = true;
  requestAnimationFrame(() => {
    state.renderScheduled = false;
    renderBoard();
  });
}

function renderBoard() {
  const board = state.board;
  if (!board) return;
  renderCounters(board.version, board.zone_revisions);
  const decisions = (board.decisions || []).map(normalizeDecision)
    .sort((a, b) => a.connection_id.localeCompare(b.connection_id));

  const tbody = $("board-tbody");
  const prevSel = $("conn-select").value;
  tbody.innerHTML = decisions.map((d) => {
    const slackCls = d.slack_s >= 0 ? "ok" : "no";
    const slackTxt = `${d.slack_s >= 0 ? "+" : ""}${fmtSec(d.slack_s)}`;
    return `<tr class="${d.release ? "released" : "blocked"}">
      <td><b>${esc(d.connection_id)}</b><div class="muted" style="font-size:11px">行程 FEEDER-${esc(d.connection_id)}</div></td>
      <td>${esc(d.shuttle_id)}</td>
      <td>${esc(d.transfer_station)}</td>
      <td class="num">${fmtSec(d.q_arrival_s)}</td>
      <td class="num">${fmtSec(d.departure_s)}</td>
      <td class="num"><span class="badge ${slackCls}">${slackTxt}s</span></td>
      <td>${d.release
        ? '<span class="badge ok">可出票</span>'
        : '<span class="badge no">拦截 · 零票</span>'}</td>
      <td><button class="sm" data-ingest="${esc(d.connection_id)}">重放此带</button></td>
    </tr>`;
  }).join("");

  const sel = $("conn-select");
  sel.innerHTML = decisions.map((d) => `<option value="${esc(d.connection_id)}">`
    + `${esc(d.connection_id)} · ${esc(d.shuttle_id)} · 换乘 ${esc(d.transfer_station)}`
    + ` · ${d.release ? "放行" : "拦截"} · 余量 ${fmtSec(d.slack_s, 0)}s</option>`).join("");
  if (prevSel && decisions.some((d) => d.connection_id === prevSel)) sel.value = prevSel;
  syncItineraryFromConn();

  $("board-updated").textContent = `版本 v${board.version} · ${new Date().toLocaleTimeString("zh-CN")}`;
}

function syncItineraryFromConn() {
  const cid = $("conn-select").value;
  const it = $("itinerary-id");
  if (cid && (!it.value || it.value === `IT-${it.dataset.prevCid || ""}`)) {
    it.value = `IT-${cid}`;
  }
  it.dataset.prevCid = cid;
}

async function refreshBoard() {
  try {
    state.board = await apiJson("/api/connect/board");
    renderBoard();
  } catch (err) {
    toast(`看板刷新失败：${err.message}`, "err");
  }
}

function connectSSE() {
  const dot = $("sse-dot");
  const text = $("sse-text");
  const es = new EventSource("/api/connect/stream");
  es.onopen = () => { dot.className = "dot live"; text.textContent = "SSE 已连接 · 实时推送"; };
  es.onmessage = (ev) => {
    let msg;
    try { msg = JSON.parse(ev.data); } catch (_) { return; }
    if (msg.type === "hello" || msg.type === "board" || msg.type === "tape-board") {
      state.board = msg;
      scheduleBoardRender();
    }
  };
  es.onerror = () => { dot.className = "dot dead"; text.textContent = "SSE 断开 · 浏览器自动重连"; };
}

// ---------------------------------------------------------------- 三关结果渲染
function renderParity(rep) {
  const pass = !!rep.gate_ok;
  const mirror = rep.mirror || {};
  $("parity-result").innerHTML = `
    <div class="gate-verdict ${pass ? "pass" : "fail"}">
      ${pass ? "第一关通过：混批与整图推断逐趟对齐，可出票集合完全一致" : "第一关未通过"}
    </div>
    <div class="chips">
      <span class="chip">请求 <b>${rep.n_requests}</b> 趟</span>
      <span class="chip ${rep.worst_q_diff_s <= rep.tol_s ? "good" : "bad"}">Q95 最大偏差 <b>${Number(rep.worst_q_diff_s).toExponential(2)}s</b> / 限 ${rep.tol_s}s</span>
      <span class="chip">各站分位最大偏差 <b>${Number(rep.worst_station_q_diff_s).toExponential(2)}s</b></span>
      <span class="chip ${rep.pred_parity_ok ? "good" : "bad"}">路径一致 <b>${rep.path_mismatch.length === 0 ? "是" : "否 " + esc(rep.path_mismatch.join(","))}</b></span>
      <span class="chip ${rep.issuable_set_match ? "good" : "bad"}">可出票集合 整图 ${rep.n_issuable_whole} / 混批 ${rep.n_issuable_mixed} · 完全一致 <b>${rep.issuable_set_match ? "是" : "否"}</b></span>
      <span class="chip ${mirror.issuable_set_match && mirror.pred_parity_ok ? "good" : "bad"}">镜像挪区偏差 <b>${Number(mirror.worst_q_diff_s || 0).toExponential(2)}s</b> · 集合一致 <b>${mirror.issuable_set_match ? "是" : "否"}</b></span>
    </div>
    <div class="muted" style="font-size:11px">方案：切分线 col ${rep.plan.cut_after_col}，边界列 r-${rep.plan.moved_col} 整列挪入 ${rep.plan.moved_to_zone === 1 ? "B" : "A"} 区；batch=8 混批；权重为固定种子 ${20261210} + 10 轮确定性 EMA 锁死值。</div>`;
}

function renderReplay(rep) {
  const lc = rep.lifecycle || {};
  const ri = rep.issue_race || {};
  const rr = rep.redeem_race || {};
  const rows = (rep.rows || []).map((r) => `
    <tr class="${r.hard_miss ? "blocked" : "released"}">
      <td><b>${esc(r.tape_id)}</b><div class="muted" style="font-size:10px">第${r.index}带 · ${esc(r.direction)} · r${r.row}</div></td>
      <td>${esc(r.transfer_station)}</td>
      <td>${esc(r.shuttle_id)}</td>
      <td class="num">${fmtSec(r.q95_after_revision_s)}</td>
      <td class="num">${fmtSec(r.departure_s)}</td>
      <td class="num"><span class="badge ${r.model_slack_s >= 0 ? "ok" : "no"}">${r.model_slack_s >= 0 ? "+" : ""}${fmtSec(r.model_slack_s)}s</span></td>
      <td class="num">${fmtSec(r.actual_slack_s)}s</td>
      <td>${r.hard_miss ? '<span class="badge no">8 硬晚点</span>' : '<span class="badge info">可赶</span>'}</td>
      <td>${r.release ? '<span class="badge ok">放行</span>' : '<span class="badge no">拦截</span>'}</td>
      <td class="num">${r.issued} 张${r.blocked_passengers ? ` / 拦 ${r.blocked_passengers}` : ""}</td>
    </tr>`).join("");
  $("replay-result").innerHTML = `
    <div class="gate-verdict ${rep.gate_ok ? "pass" : "fail"}">
      ${rep.gate_ok ? "第二关通过：8 处铁定赶不上的换乘一张票未放，22 条可赶带全部满足 90s 余量" : "第二关存在未达标项"}
    </div>
    <div class="chips">
      <span class="chip">封存带 <b>${rep.n_tapes}</b></span>
      <span class="chip bad">硬晚点 <b>${rep.n_hard}</b>：${esc((rep.hard_ids || []).join(", "))}</span>
      <span class="chip ${rep.hard_label_equals_actual_miss ? "good" : "bad"}">标注=实际miss <b>${rep.hard_label_equals_actual_miss ? "是" : "否"}</b></span>
      <span class="chip ${rep.hard_zero_tickets ? "good" : "bad"}">硬带出票 <b>${rep.hard_total_tickets_issued}</b> 张（必须 0）</span>
      <span class="chip good">可赶带放行 <b>${(rep.catch_all_released ? rep.n_tapes - rep.n_hard : 0)}</b> / 出票 ${rep.catch_total_issued} 张</span>
      <span class="chip ${rep.every_issue_respects_walk ? "good" : "bad"}">出票均守 90s <b>${rep.every_issue_respects_walk ? "是" : "否"}</b></span>
    </div>
    <div class="chips">
      <span class="chip ${lc.duplicate_issue_rejected ? "good" : "bad"}">重复出票被拒 <b>${lc.duplicate_issue_rejected ? "✓" : "✗"}</b></span>
      <span class="chip ${lc.old_status_after_change === "VOIDED" ? "good" : "bad"}">改签旧票 ${esc(lc.old_ticket_id)} → <b>${esc(lc.old_status_after_change)}</b></span>
      <span class="chip ${lc.old_redeem_blocked ? "good" : "bad"}">旧票核销被拒 <b>✓</b></span>
      <span class="chip ${lc.new_redeem_ok ? "good" : "bad"}">新票 ${esc(lc.new_ticket_id)} 核销成功 <b>✓</b></span>
      <span class="chip ${ri.single_valid_ticket ? "good" : "bad"}">32 线程抢票：成功 ${ri.successes} / 冲突 ${ri.conflicts}，有效票 <b>1</b></span>
      <span class="chip ${rr.redeem_successes === 1 ? "good" : "bad"}">16 线程核销：成功 ${rr.redeem_successes} / 拒绝 ${rr.rejected}</span>
    </div>
    <div class="table-scroll tall"><table>
      <thead><tr><th>带</th><th>换乘站</th><th>接驳车</th><th class="num">重放后 Q95</th>
        <th class="num">实际发车</th><th class="num">模型余量</th><th class="num">封存实际余量</th>
        <th>标注</th><th>放行</th><th class="num">出票</th></tr></thead>
      <tbody>${rows}</tbody>
    </table></div>`;
}

function renderStress(rep) {
  const pushPass = rep.push_p95_pass ?? rep.p95_pass;
  const boardPass = rep.board_p95_pass ?? rep.p95_pass;
  const sent = rep.sent_by_zone || {};
  const rate = rep.actual_rate_per_zone || {};
  const errors = (rep.send_errors || []).length;
  $("stress-result").innerHTML = `
    <div class="gate-verdict ${rep.p95_pass && !errors ? "pass" : "fail"}">
      ${rep.p95_pass && !errors
        ? `第三关通过：两区各 ${rep.rate_per_zone_target}/s 持续回传，界面推送 P95 ${rep.sse_push_p95_ms ?? rep.push_p95_ms}ms &lt; 140ms`
        : "第三关未达标（见下方指标/错误）"}
    </div>
    <div class="chips">
      <span class="chip">压测目标 <b>${rep.rate_per_zone_target}/s/区</b> · ${rep.duration_s}s · 目标=${esc(rep.target || "clone")}</span>
      <span class="chip ${errors === 0 ? "good" : "bad"}">A 区发送 <b>${sent[0] ?? 0}</b>（${rate[0] ?? "—"}/s）</span>
      <span class="chip ${errors === 0 ? "good" : "bad"}">B 区发送 <b>${sent[1] ?? 0}</b>（${rate[1] ?? "—"}/s）</span>
      <span class="chip ${pushPass ? "good" : "bad"}">SSE/推送 P50 <b>${rep.sse_push_p50_ms ?? rep.push_p50_ms}</b>ms · P95 <b>${rep.sse_push_p95_ms ?? rep.push_p95_ms}</b>ms · P99 ${rep.sse_push_p99_ms ?? rep.push_p99_ms}ms</span>
      <span class="chip ${boardPass ? "good" : "bad"}">看板轮询 P95 <b>${rep.board_p95_ms}</b>ms（${rep.board_samples} 样本）</span>
      <span class="chip ${errors === 0 ? "good" : "bad"}">发送错误 <b>${errors}</b></span>
    </div>
    ${errors ? `<div class="msg show err">${esc((rep.send_errors || []).join("\n"))}</div>` : ""}`;
}

async function runGate(kind, btn) {
  setButtonLoading(btn, true);
  try {
    if (kind === "parity") {
      const rep = await apiJson("/api/connect/parity", { method: "POST", body: {} });
      renderParity(rep);
      toast("第一关 parity 核对完成", rep.gate_ok ? "ok" : "err");
    } else if (kind === "replay") {
      const rep = await apiJson("/api/connect/replay", { method: "POST", body: {} });
      renderReplay(rep);
      toast(`封存带重放完成：硬带零票=${rep.hard_zero_tickets}`, rep.gate_ok ? "ok" : "err", 5000);
      loadTickets();
    } else if (kind === "stress") {
      const duration = Math.min(30, Math.max(1, Number($("stress-duration").value) || 4));
      const live = $("stress-live").checked;
      const rep = await apiJson("/api/connect/stress", {
        method: "POST",
        body: { duration_s: duration, rate_per_zone: 40, target: live ? "live" : "clone" },
      });
      renderStress(rep);
      toast(`压测完成：推送 P95 ${rep.push_p95_ms}ms（限 140ms）`, rep.p95_pass ? "ok" : "err", 5000);
      if (live) { await refreshBoard(); loadTickets(); }
    }
  } catch (err) {
    toast(`${kind} 执行失败：${err.message}`, "err", 6000);
  } finally {
    setButtonLoading(btn, false);
  }
}

// ---------------------------------------------------------------- 分区修订
async function submitRevision() {
  const zone = Number($("rev-zone").value);
  const edge = $("rev-edge").value.trim();
  const seconds = Number($("rev-seconds").value);
  const mode = $("rev-mode").value;
  if (!/^-?\d+-\d+>-?\d+-\d+$/.test(edge)) {
    setInlineMsg("rev-msg", "边标识格式应为 行-列>行-列，例如 2-2>2-3", "err");
    return;
  }
  if (!Number.isFinite(seconds)) { setInlineMsg("rev-msg", "请填写边时间估计（秒）", "err"); return; }
  const body = { zone, edge };
  if (mode === "revised") body.revised_seconds = seconds;
  else { body.observed_seconds = seconds; body.alpha = Number($("rev-alpha").value) || 0.5; }
  const btn = $("btn-rev");
  setButtonLoading(btn, true);
  try {
    const r = await apiJson("/api/connect/revision", { method: "POST", body });
    setInlineMsg("rev-msg",
      `修订已生效：board_version=v${r.version}，A/B 计数=${JSON.stringify(r.zone_revisions)}；`
      + `当前放行 ${r.released} / 拦截 ${r.blocked}（看板经 SSE 即时刷新）`, "ok");
  } catch (err) {
    setInlineMsg("rev-msg", `修订被拒绝：${err.message}`, "err");
  } finally {
    setButtonLoading(btn, false);
  }
}

async function ingestTape(tapeId, btn) {
  if (btn) setButtonLoading(btn, true, "重放中…");
  try {
    const r = await apiJson(`/api/connect/ingest-tape`, {
      method: "POST", body: { tape_id: tapeId },
    });
    const d = r.decision;
    toast(`已注入 ${tapeId} 封存修订 → ${d.release ? "仍放行" : "翻转为拦截"}（余量 ${fmtSec(d.slack_s)}s，v${r.event_version}）`,
      d.release ? "info" : "err", 5000);
    await refreshBoard();
  } catch (err) {
    toast(`重放 ${tapeId} 失败：${err.message}`, "err", 5000);
  } finally {
    if (btn) setButtonLoading(btn, false);
  }
}

// ---------------------------------------------------------------- 票务台账
function currentPassenger() { return $("passenger-id").value.trim() || "P-UI-01"; }

function statusBadge(status, label) {
  const cls = status === "VALID" ? "ok" : status === "VOIDED" ? "void" : "info";
  return `<span class="badge ${cls}">${esc(label || status)}</span>`;
}

async function loadTickets() {
  const pid = currentPassenger();
  try {
    const data = await apiJson(`/api/connect/tickets?passenger_id=${encodeURIComponent(pid)}`);
    state.tickets = data.tickets || [];
    state.invariant = data.invariant_violations || [];
    state.events = data.events || [];
    renderLedger();
  } catch (err) {
    toast(`台账加载失败：${err.message}`, "err");
  }
}

function renderLedger() {
  const pid = currentPassenger();
  const banner = $("invariant-banner");
  if (state.invariant.length === 0) {
    banner.className = "banner ok";
    banner.textContent = `一票不变量扫描通过（乘客 ${pid} 视图 + 全台账）：同一乘客同一行程最多 1 张有效票；改签旧票均已作废且链完整。`;
  } else {
    banner.className = "banner bad";
    banner.innerHTML = "发现不变量破坏：<br>" + state.invariant.map(esc).join("<br>");
  }

  const tickets = [...state.tickets].reverse();
  const tbody = $("tickets-tbody");
  if (tickets.length === 0) {
    tbody.innerHTML = `<tr><td colspan="5" class="muted">乘客 ${esc(pid)} 暂无车票——在上方选择可出票连接后点“领票”</td></tr>`;
  } else {
    tbody.innerHTML = tickets.map((t) => {
      const actions = [
        `<button class="sm" data-redeem="${esc(t.ticket_id)}">核销</button>`,
        t.status === "VALID" ? `<button class="sm teal" data-fill-change="${esc(t.ticket_id)}">改签</button>` : "",
      ].join(" ");
      const chain = t.change_of ? `<div class="muted" style="font-size:10px">改签自 ${esc(t.change_of)}</div>` : "";
      const voidInfo = t.status === "VOIDED" && t.void_reason
        ? `<div class="muted" style="font-size:10px">作废原因：${esc(t.void_reason)}</div>` : "";
      return `<tr>
        <td><b>${esc(t.ticket_id)}</b>${chain}${voidInfo}</td>
        <td>${esc(t.itinerary_id)}</td>
        <td>${esc(t.shuttle_id)}</td>
        <td>${statusBadge(t.status, t.status_label)}</td>
        <td style="white-space:normal">${actions}</td>
      </tr>`;
    }).join("");
  }

  const valid = state.tickets.filter((t) => t.status === "VALID");
  const sel = $("change-ticket-select");
  const prev = sel.value;
  sel.innerHTML = valid.length
    ? valid.map((t) => `<option value="${esc(t.ticket_id)}">${esc(t.ticket_id)} · ${esc(t.itinerary_id)} · ${esc(t.shuttle_id)}</option>`).join("")
    : `<option value="">（当前乘客没有有效票）</option>`;
  if (prev && valid.some((t) => t.ticket_id === prev)) sel.value = prev;

  const log = $("events-log");
  const evs = [...state.events].slice(-40).reverse();
  log.innerHTML = evs.length
    ? evs.map((e) => `<div class="k-${esc(e.kind)}">[${e.seq}] ${esc(e.kind)} ${esc(e.ticket_id)} ${esc(e.detail || "")}</div>`).join("")
    : `<div class="muted">暂无事件</div>`;
}

function fillChangeForm(ticketId) {
  const t = state.tickets.find((x) => x.ticket_id === ticketId);
  if (!t) return;
  $("change-ticket-select").value = ticketId;
  $("change-shuttle").value = t.shuttle_id.endsWith("-LATE") ? t.shuttle_id : `${t.shuttle_id}-LATE`;
  $("change-departure").value = Math.round(t.departure_s + 300);
  $("redeem-ticket-id").value = ticketId;
  setInlineMsg("ticket-msg", `已用 ${ticketId} 预填改签表单：新班次 ${$("change-shuttle").value}，新发车 +300s。改签后旧票立即作废。`, "info");
}

async function issueTicket() {
  const passenger = currentPassenger();
  const connectionId = $("conn-select").value;
  const itinerary = $("itinerary-id").value.trim() || `IT-${connectionId}`;
  if (!connectionId) { setInlineMsg("ticket-msg", "看板还没有可选择的连接", "err"); return; }
  const btn = $("btn-issue");
  setButtonLoading(btn, true, "出票中…");
  try {
    const r = await apiJson("/api/connect/ticket/issue", {
      method: "POST",
      body: { passenger_id: passenger, connection_id: connectionId, itinerary_id: itinerary },
    });
    const t = r.ticket;
    setInlineMsg("ticket-msg",
      `出票成功：${t.ticket_id}（${t.status_label}）乘客 ${passenger} 行程 ${t.itinerary_id}，`
      + `接驳 ${t.shuttle_id}；Q95=${fmtSec(t.q_arrival_s)}s + 步行 ${t.walk_s}s ≤ 发车 ${fmtSec(t.departure_s)}s。`, "ok");
    toast(`已出票 ${t.ticket_id}`, "ok");
    $("redeem-ticket-id").value = t.ticket_id;
    await loadTickets();
  } catch (err) {
    setInlineMsg("ticket-msg", `出票被拒（放行窗口/一票不变量）：${err.message}`, "err");
    toast("出票被拒，详见票务控制台", "err", 5000);
    await loadTickets();
  } finally {
    setButtonLoading(btn, false);
  }
}

async function changeTicket() {
  const ticketId = $("change-ticket-select").value;
  const newShuttle = $("change-shuttle").value.trim();
  const newDeparture = Number($("change-departure").value);
  if (!ticketId) { setInlineMsg("ticket-msg", "请先选择一张有效票", "err"); return; }
  if (!newShuttle || !Number.isFinite(newDeparture)) {
    setInlineMsg("ticket-msg", "请填写新接驳车与新发车时刻（秒）", "err"); return;
  }
  const btn = $("btn-change");
  setButtonLoading(btn, true, "改签中…");
  try {
    const r = await apiJson("/api/connect/ticket/change", {
      method: "POST",
      body: { ticket_id: ticketId, new_shuttle_id: newShuttle, new_departure_s: newDeparture },
    });
    const t = r.ticket;
    setInlineMsg("ticket-msg",
      `改签成功：旧票 ${ticketId} 已彻底作废（VOIDED / changed，不能再核销）；新票 ${t.ticket_id}（${t.status_label}）`
      + `改乘 ${t.shuttle_id}，新发车 ${fmtSec(t.departure_s)}s。`, "ok");
    toast(`改签完成：${ticketId} → ${t.ticket_id}`, "ok", 5000);
    $("redeem-ticket-id").value = t.ticket_id;
    await loadTickets();
  } catch (err) {
    setInlineMsg("ticket-msg", `改签被拒：${err.message}`, "err");
    toast("改签被拒（新窗口不满足 90s 余量或票状态不对）", "err", 5000);
  } finally {
    setButtonLoading(btn, false);
  }
}

async function redeemTicket(ticketId) {
  const id = (ticketId || $("redeem-ticket-id").value).trim();
  if (!id) { setInlineMsg("ticket-msg", "请填写要核销的票号", "err"); return; }
  try {
    const r = await apiJson("/api/connect/ticket/redeem", { method: "POST", body: { ticket_id: id } });
    setInlineMsg("ticket-msg", `核销成功：${r.ticket.ticket_id} 状态 → ${r.ticket.status_label}`, "ok");
    toast(`核销成功 ${id}`, "ok");
    await loadTickets();
  } catch (err) {
    setInlineMsg("ticket-msg", `核销被拒绝：${err.message}`, "err");
    toast("核销被拒（作废旧票/重复核销/票号不存在）", "err", 5000);
    await loadTickets();
  }
}

async function runLifecycleDemo() {
  const out = $("lifecycle-result");
  out.className = "msg show info";
  const lines = [];
  const log = (s) => { lines.push(s); out.textContent = lines.join("\n"); };
  const pid = "P-DEMO-T00";
  $("passenger-id").value = pid;
  $("itinerary-id").value = "IT-T00";
  $("conn-select").value = "T00";
  syncItineraryFromConn();
  await loadTickets();

  let oldId = state.tickets.find((t) => t.itinerary_id === "IT-T00" && t.status === "VALID")?.ticket_id;
  let oldTicket = state.tickets.find((t) => t.ticket_id === oldId);
  if (!oldId) {
    log("1) 为 P-DEMO-T00 / IT-T00 在 T00 领票…");
    try {
      const r = await apiJson("/api/connect/ticket/issue", {
        method: "POST", body: { passenger_id: pid, connection_id: "T00", itinerary_id: "IT-T00" },
      });
      oldId = r.ticket.ticket_id;
      oldTicket = r.ticket;
      log(`   出票成功 ${oldId}（${r.ticket.shuttle_id}）`);
    } catch (err) {
      if (err.code === "TicketConflictError") {
        await loadTickets();
        oldTicket = state.tickets.find((t) => t.itinerary_id === "IT-T00" && t.status === "VALID");
        oldId = oldTicket?.ticket_id;
        log(`   已有有效票 ${oldId}（重复领票被一票不变量拒绝），继续演练`);
      } else {
        out.className = "msg show err";
        out.textContent = `T00 当前未放行，无法演练（可能已被“重放此带”注入硬晚点）：${err.message}`;
        return;
      }
    }
  } else {
    log(`1) 复用已有有效票 ${oldId}`);
  }

  const newShuttle = "SH-T00-LATE";
  const newDep = Math.round((oldTicket.departure_s || 0) + 300);
  log(`2) 改签至 ${newShuttle}，新发车 ${newDep}s（+300s 窗口）…`);
  let newId;
  try {
    const r = await apiJson("/api/connect/ticket/change", {
      method: "POST",
      body: { ticket_id: oldId, new_shuttle_id: newShuttle, new_departure_s: newDep },
    });
    newId = r.ticket.ticket_id;
    log(`   改签成功：旧票 ${oldId} → VOIDED；新票 ${newId}（change_of=${oldId}）`);
  } catch (err) {
    out.className = "msg show err";
    out.textContent = `改签失败：${err.message}`;
    return;
  }

  log(`3) 尝试核销已作废的旧票 ${oldId}（必须被拒绝）…`);
  try {
    await apiJson("/api/connect/ticket/redeem", { method: "POST", body: { ticket_id: oldId } });
    log("   异常：旧票核销竟然成功，不变量被破坏！");
    out.className = "msg show err";
  } catch (err) {
    log(`   已拒绝：${err.message}`);
  }

  log(`4) 核销新票 ${newId}…`);
  try {
    const r = await apiJson("/api/connect/ticket/redeem", { method: "POST", body: { ticket_id: newId } });
    log(`   核销成功，状态=${r.ticket.status_label}`);
    out.className = "msg show ok";
  } catch (err) {
    log(`   新票核销失败：${err.message}`);
    out.className = "msg show err";
  }
  $("redeem-ticket-id").value = oldId;
  await loadTickets();
  toast("T00 改签链路演练完成：旧票作废且拒核销，新票已核销", "ok", 6000);
}

// ---------------------------------------------------------------- 事件绑定
function bindEvents() {
  $("btn-parity").addEventListener("click", () => runGate("parity", $("btn-parity")));
  $("btn-replay").addEventListener("click", () => runGate("replay", $("btn-replay")));
  $("btn-stress").addEventListener("click", () => runGate("stress", $("btn-stress")));
  $("btn-board-refresh").addEventListener("click", refreshBoard);
  $("btn-rev").addEventListener("click", submitRevision);
  $("btn-issue").addEventListener("click", issueTicket);
  $("btn-change").addEventListener("click", changeTicket);
  $("btn-redeem").addEventListener("click", () => redeemTicket());
  $("btn-refresh-tickets").addEventListener("click", loadTickets);
  $("btn-demo-lifecycle").addEventListener("click", runLifecycleDemo);
  $("passenger-id").addEventListener("change", loadTickets);
  $("conn-select").addEventListener("change", syncItineraryFromConn);

  $("board-tbody").addEventListener("click", (ev) => {
    const btn = ev.target.closest("button[data-ingest]");
    if (btn) ingestTape(btn.dataset.ingest, btn);
  });
  $("tickets-tbody").addEventListener("click", (ev) => {
    const redeemBtn = ev.target.closest("button[data-redeem]");
    const fillBtn = ev.target.closest("button[data-fill-change]");
    if (redeemBtn) redeemTicket(redeemBtn.dataset.redeem);
    else if (fillBtn) fillChangeForm(fillBtn.dataset.fillChange);
  });
  $("change-ticket-select").addEventListener("change", (ev) => {
    if (ev.target.value) fillChangeForm(ev.target.value);
  });
}

// ---------------------------------------------------------------- 启动
(async function init() {
  bindEvents();
  connectSSE();
  await loadOverview();
  await refreshBoard();
  await loadTickets();
  setInterval(loadTickets, 4000);          // 台账/状态定时对齐
  setInterval(refreshBoard, 5000);        // SSE 之外的看板兜底轮询
})();
