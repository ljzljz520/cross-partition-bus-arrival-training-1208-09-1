const SVG_NS = "http://www.w3.org/2000/svg";
const svg = document.getElementById("map");
const logEl = document.getElementById("log");
const MARGIN = 60, DX = 110, DY = 56;
let NET = null, selected = [], pendingCut = null;

function log(msg, cls = "") {
  const d = document.createElement("div");
  if (cls) d.className = cls;
  d.textContent = `[${new Date().toLocaleTimeString()}] ${msg}`;
  logEl.appendChild(d);
  logEl.scrollTop = logEl.scrollHeight;
}

async function api(path, opts) {
  const r = await fetch(path, opts);
  const j = await r.json();
  if (j.error) throw new Error(j.error);
  return j;
}
const post = (path, body) => api(path, {
  method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
});

function xy(row, col) {
  return [MARGIN + (col + 1) * DX, MARGIN + row * DY + 20];
}

function renderMap() {
  svg.innerHTML = "";
  const active = new Set(NET.active_edges);
  const blind = new Set();
  // 边
  for (const line of NET.lines) {
    for (let i = 0; i < line.stations.length - 1; i++) {
      const [a, b] = [line.stations[i], line.stations[i + 1]];
      const pa = stationXY(a), pb = stationXY(b);
      const ln = document.createElementNS(SVG_NS, "line");
      ln.setAttribute("x1", pa[0]); ln.setAttribute("y1", pa[1]);
      ln.setAttribute("x2", pb[0]); ln.setAttribute("y2", pb[1]);
      ln.setAttribute("class", "edge-line" + (active.has(`${a}>${b}`) ? "" : " cut-line"));
      svg.appendChild(ln);
    }
  }
  // 站点
  for (const s of NET.stations) {
    const [x, y] = xy(s.row, s.col);
    if (!activeNeighbor(s.id)) blind.add(s.id);
    const c = document.createElementNS(SVG_NS, "circle");
    c.setAttribute("cx", x); c.setAttribute("cy", y); c.setAttribute("r", 9);
    c.setAttribute("fill", s.zone === 0 ? "#2b6cb0" : "#c05621");
    const cls = ["station"];
    if (NET.boundary.includes(s.id)) cls.push("boundary");
    if (blind.has(s.id)) cls.push("blind");
    if (selected.includes(s.id)) cls.push("selected");
    c.setAttribute("class", cls.join(" "));
    c.addEventListener("click", () => selectStation(s.id));
    svg.appendChild(c);
    const t = document.createElementNS(SVG_NS, "text");
    t.setAttribute("x", x - 14); t.setAttribute("y", y - 13);
    t.textContent = s.id;
    svg.appendChild(t);
  }
  drawBoundaryLine(NET.cut_after_col);
}

function stationXY(id) {
  const idx = id.indexOf("-");
  const r = Number(id.slice(0, idx));
  const c = Number(id.slice(idx + 1));
  return xy(r, c);
}
function activeNeighbor(id) {
  return NET.active_edges.some(e => e.startsWith(`${id}>`));
}

function drawBoundaryLine(col) {
  const x = MARGIN + (col + 1) * DX + DX / 2;
  const ln = document.createElementNS(SVG_NS, "line");
  ln.setAttribute("x1", x); ln.setAttribute("x2", x);
  ln.setAttribute("y1", 30); ln.setAttribute("y2", MARGIN + NET.n_rows * DY + 10);
  ln.setAttribute("class", "boundary-line");
  ln.id = "boundary-line";
  svg.appendChild(ln);
  makeDraggable(ln);
}

function makeDraggable(el) {
  const startDrag = e => {
    e.preventDefault();
    const move = ev => {
      const rect = svg.getBoundingClientRect();
      const x = (ev.touches ? ev.touches[0].clientX : ev.clientX) - rect.left;
      const col = Math.round((x - MARGIN) / DX - 1.5);
      const clamped = Math.max(0, Math.min(NET.n_cols - 2, col));
      document.getElementById("cut-col").value = clamped;
      const old = document.getElementById("boundary-line");
      if (old) old.remove();
      pendingCut = clamped;
      drawBoundaryLine(clamped);
    };
    const up = () => {
      window.removeEventListener("mousemove", move);
      window.removeEventListener("mouseup", up);
      if (pendingCut !== null && pendingCut !== NET.cut_after_col)
        log(`拖拽分区线：申请切到列 ${pendingCut} 之后（下轮边界生效）`);
    };
    window.addEventListener("mousemove", move);
    window.addEventListener("mouseup", up);
  };
  el.addEventListener("mousedown", startDrag);
}

async function selectStation(id) {
  if (selected.length >= 2) selected = [];
  if (!selected.includes(id)) selected.push(id);
  renderMap();
  const panel = document.getElementById("station-panel");
  if (selected.length < 2) {
    panel.innerHTML = `<span class="muted">已选 ${selected.join(" → ") || ""}，再点一个站作为讫点。</span>`;
    return;
  }
  const [start, end] = selected;
  const mode = document.getElementById("mode").value;
  try {
    const [pred, ref] = await Promise.all([
      api(`/api/predict?start=${start}&end=${end}&mode=${mode}`),
      api(`/api/reference?start=${start}&end=${end}&mode=${mode}`),
    ]);
    renderStationPanel(start, end, pred, ref);
  } catch (err) {
    panel.innerHTML = `<span class="bad">${err.message}</span>`;
  }
}

function renderStationPanel(start, end, p, ref) {
  const rows = [];
  rows.push(kv("起讫站", `${start} → ${end}`));
  rows.push(kv("快照版本", `v${p.snapshot_version}`));
  rows.push(kv("类型", p.reachable ? (p.kind === "detour" ? "盲站绕行" : "路径") : "孤立不可达"));
  if (p.reachable) {
    rows.push(kv("预测到达", `<b>${p.predicted_minutes.toFixed(3)} 分钟</b>`));
    rows.push(kv("实车记录", p.actual_minutes === null || p.actual_minutes === undefined
      ? '<span class="muted">无该 OD 实车</span>' : `${p.actual_minutes.toFixed(3)} 分钟`));
    if (p.abs_error_minutes !== null && p.abs_error_minutes !== undefined)
      rows.push(kv("绝对误差", `${p.abs_error_minutes.toFixed(4)} 分钟`));
    if (p.via) rows.push(kv("绕行经停", p.via));
    if (p.path) rows.push(kv("路径", p.path.join(" → ")));
  }
  rows.push(kv("独立参考", ref.reference.minutes === null ? "孤立" : `${ref.reference.minutes.toFixed(3)} 分钟 (${ref.reference.kind})`));
  if (p.edge_versions)
    rows.push(kv("边训练版本", Object.values(p.edge_versions).join(",")));
  document.getElementById("station-panel").innerHTML =
    `<div>${rows.join("")}</div>`;
}
const kv = (k, v) => `<div class="kv"><span>${k}</span><span>${v}</span></div>`;

async function refresh() {
  NET = await api("/api/network");
  renderMap();
  const st = await api("/api/status");
  const mode = document.getElementById("mode").value;
  const s = st[mode];
  document.getElementById("status").innerHTML = `
    <div class="kv"><span>运行模式</span><span>${mode === "dual" ? "双进程" : "单进程"}</span></div>
    <div class="kv"><span>已跑轮次</span><span>${s.round}</span></div>
    <div class="kv"><span>当前快照</span><span>v${s.snapshot_version}（切分列 ${s.cut_after_col}）</span></div>
    <div class="kv"><span>断线</span><span>${s.cut_lines.join(",") || "无"}</span></div>
    <div class="kv"><span>待交边界更新</span><span>${s.handover_pending ? s.handover_pending.edges + " 条" : "无"}</span></div>
    <div class="kv"><span>累计耗时</span><span>${s.total_elapsed.toFixed(3)} 秒</span></div>`;
}

document.getElementById("btn-train").onclick = async () => {
  const rounds = Number(document.getElementById("rounds").value);
  const mode = document.getElementById("mode").value;
  const cutLines = document.getElementById("cut-lines").value.split(",").map(s => s.trim()).filter(Boolean);
  const cutCol = document.getElementById("cut-col").value;
  if (pendingCut !== null || cutLines.length || cutCol !== "") {
    await post("/api/switch", {
      cut_after_col: cutCol === "" ? null : Number(cutCol),
      cut_lines: cutLines,
      modes: [mode],
    });
    log(`已登记切换请求（切分列=${cutCol || "不变"}，断线=${cutLines.join(",") || "无"}）`);
    pendingCut = null;
  }
  const t0 = performance.now();
  const r = await post("/api/train", { rounds, mode });
  const dt = (performance.now() - t0) / 1000;
  const last = r.reports[r.reports.length - 1];
  log(`训练完成 ${rounds} 轮，快照 v${last.snapshot_version}，交接 ${last.handover_delivered} 条，耗时 ${dt.toFixed(2)}s`, "ok");
  await refresh();
};

document.getElementById("btn-switch").onclick = async () => {
  const cutCol = document.getElementById("cut-col").value;
  const cutLines = document.getElementById("cut-lines").value.split(",").map(s => s.trim()).filter(Boolean);
  await post("/api/switch", { cut_after_col: cutCol === "" ? null : Number(cutCol), cut_lines: cutLines });
  log(`切换请求已登记，下一轮训练边界处生效`, "ok");
  pendingCut = null;
};

document.getElementById("btn-reset").onclick = async () => {
  await post("/api/reset", {});
  selected = [];
  log("沙盘已重置为锁死初值");
  await refresh();
};

document.getElementById("btn-accept").onclick = async () => {
  // 两种模式各跑 10 轮，再抽 24 个边界站预测对照
  await post("/api/reset", {});
  await post("/api/train", { rounds: 10, mode: "single" });
  await post("/api/train", { rounds: 10, mode: "dual" });
  const net = await api("/api/network");
  let maxDiff = 0;
  // 12 条纵向跨区线 × 正反方向 = 24 个边界站预测
  const cut = net.cut_after_col;
  for (let r = 0; r < net.n_rows; r++) {
    const left = `${r}-${cut}`, right = `${r}-${cut + 1}`;    for (const [s, e] of [[left, right], [right, left]]) {
      const [a, b] = await Promise.all([
        api(`/api/predict?start=${s}&end=${e}&mode=single`),
        api(`/api/predict?start=${s}&end=${e}&mode=dual`),
      ]);
      maxDiff = Math.max(maxDiff, Math.abs(a.predicted_minutes - b.predicted_minutes));
    }
  }
  const ok = maxDiff <= 0.05;
  log(`单/双对照：24 个边界站预测，最大差 ${maxDiff.toExponential(2)} 分钟，阈值 0.05 —— ${ok ? "通过" : "不通过"}`, ok ? "ok" : "bad");
  await refresh();
};

document.getElementById("btn-switch-accept").onclick = async () => {
  const cutLines = document.getElementById("cut-lines").value.split(",").map(s => s.trim()).filter(Boolean);
  const cutCol = document.getElementById("cut-col").value;
  const r = await post("/api/switch-acceptance", {
    new_cut: cutCol === "" ? 4 : Number(cutCol), cut_lines: cutLines.length ? cutLines : ["H2"],
  });
  const ok = r.frozen_repro_max_diff <= 0.05;
  log(`切换验收：单进程交接 ${r.handover_edges_single} 条 / 双进程 ${r.handover_edges_dual} 条；` +
      `冻结新旧视图复现最大差 ${r.frozen_repro_max_diff.toExponential(2)} —— ${ok ? "通过" : "不通过"}`, ok ? "ok" : "bad");
  await refresh();
};

refresh().then(() => log("沙盘就绪：6 万条示例行程已加载，初值已锁死"));
