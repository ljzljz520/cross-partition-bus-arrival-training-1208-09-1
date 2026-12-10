"""HTTP 服务：把引擎、版本管理和参考试验暴露给 Web 沙盘。"""

from __future__ import annotations

import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

from .connect_flow import (
    build_world,
    run_inprocess_stress,
    run_parity_gate,
    run_tape_gate,
)
from .dataset import build_dataset, load_csv, write_csv
from .engine import TrainingEngine
from .network import N_ROWS, N_COLS
from .release import ReleaseBlockedError, ReleaseService
from .reference import reference_eta
from .switching import run_switch_scenario, reproduce_from_frozen
from .tickets import TicketError
from .versioning import VersionMismatchError

WEB_DIR = Path(__file__).parent / "web"

CONNECT_WORLD = None
CONNECT_SERVICE = None
CONNECT_LOCK = threading.RLock()


def _edge_key(e):
    return f"{e[0]}>{e[1]}"


def _parse_edge(value) -> tuple[str, str]:
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return (str(value[0]), str(value[1]))
    text = str(value)
    if ">" not in text:
        raise ValueError(f"非法边标识：{value!r}")
    a, b = text.split(">", 1)
    return (a, b)


def get_connect_world():
    """接驳世界（锁权重分位数模型 + 30 封存带），惰性构建一次。"""
    global CONNECT_WORLD
    with CONNECT_LOCK:
        if CONNECT_WORLD is None:
            CONNECT_WORLD = build_world(STATE.dataset)
        return CONNECT_WORLD


def get_connect_service() -> ReleaseService:
    """乘客界面/修订接入共用的活的放行服务（模型是锁死原件的克隆）。"""
    global CONNECT_SERVICE
    with CONNECT_LOCK:
        if CONNECT_SERVICE is None:
            world = get_connect_world()
            svc = ReleaseService(world.model.clone(), plan=world.plan)
            for tape in world.library.tapes:
                svc.register_tape(tape)
            CONNECT_SERVICE = svc
        return CONNECT_SERVICE


def reset_connect_runtime() -> None:
    global CONNECT_WORLD, CONNECT_SERVICE
    with CONNECT_LOCK:
        CONNECT_WORLD = None
        CONNECT_SERVICE = None


class SandboxState:
    def __init__(self):
        self.dataset = build_dataset()
        self.engines: dict[int, TrainingEngine] = {
            1: TrainingEngine(self.dataset, n_workers=1),
            2: TrainingEngine(self.dataset, n_workers=2),
        }
        self.lock = threading.Lock()

    def engine(self, mode: str) -> TrainingEngine:
        return self.engines[2 if mode == "dual" else 1]

    def reset(self):
        self.engines = {
            1: TrainingEngine(self.dataset, n_workers=1),
            2: TrainingEngine(self.dataset, n_workers=2),
        }


STATE = SandboxState()


def network_payload() -> dict:
    net = STATE.dataset.network
    snap = STATE.engine("single").versions.current
    return {
        "n_rows": N_ROWS,
        "n_cols": N_COLS,
        "cut_after_col": snap.cut_after_col,
        "snapshot_version": snap.version,
        "stations": [
            {"id": s, "row": r, "col": c,
             "zone": 0 if c <= snap.cut_after_col else 1,
             "lines": net.station_lines[s]}
            for s, (r, c) in sorted(net.stations.items())
        ],
        "lines": [
            {"id": lid, "kind": ln.kind, "stations": list(ln.stations),
             "cut": lid in snap.cut_lines}
            for lid, ln in sorted(net.lines.items())
        ],
        "edges": [_edge_key(e) for e in sorted(net.directed_edges)],
        "active_edges": [_edge_key(e) for e in sorted(snap.active_edges)],
        "boundary": net.boundary_stations(snap.cut_after_col),
    }


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        return

    def setup(self):
        super().setup()
        # 关闭 Nagle：小 JSON 响应与 SSE 帧立即发出，避免 Nagle+延迟 ACK 的 ~40ms 停顿
        try:
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass

    def _send(self, obj, status=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_error(self, exc: Exception, status: int = 500):
        self._send({"error": str(exc), "code": type(exc).__name__}, status)

    def _file(self, name: str, ctype: str):
        p = WEB_DIR / name
        if not p.exists():
            self._send({"error": "not found"}, 404)
            return
        body = p.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _write_sse_chunk(self, obj: dict) -> None:
        data = f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")
        self.wfile.write(f"{len(data):X}\r\n".encode("ascii") + data + b"\r\n")
        self.wfile.flush()

    def do_GET(self):
        parsed = urlparse(self.path)
        path, qs = parsed.path, parse_qs(parsed.query)
        try:
            if path in ("/", "/index.html"):
                return self._file("index.html", "text/html; charset=utf-8")
            if path == "/app.js":
                return self._file("app.js", "application/javascript; charset=utf-8")
            if path in ("/connect.html",):
                return self._file("connect.html", "text/html; charset=utf-8")
            if path == "/connect.js":
                return self._file("connect.js", "application/javascript; charset=utf-8")
            if path == "/api/network":
                with STATE.lock:
                    return self._send(network_payload())
            if path == "/api/status":
                with STATE.lock:
                    return self._send(self._status_payload())
            if path == "/api/predict":
                return self._handle_predict(qs)
            if path == "/api/reference":
                return self._handle_reference(qs)
            if path == "/api/connect/overview":
                return self._handle_connect_overview()
            if path == "/api/connect/board":
                return self._handle_connect_board(qs)
            if path == "/api/connect/tickets":
                return self._handle_connect_tickets(qs)
            if path == "/api/connect/stream":
                return self._handle_connect_stream()
            return self._send({"error": "unknown path"}, 404)
        except VersionMismatchError as exc:
            return self._send({"error": str(exc)}, 409)
        except TicketError as exc:
            return self._send_error(exc, 409)
        except Exception as exc:  # noqa: BLE001
            return self._send_error(exc, 500)

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length) or b"{}")
            if path == "/api/train":
                return self._handle_train(payload)
            if path == "/api/switch":
                return self._handle_switch(payload)
            if path == "/api/reset":
                with STATE.lock:
                    STATE.reset()
                reset_connect_runtime()
                return self._send({"ok": True})
            if path == "/api/import":
                return self._handle_import(payload)
            if path == "/api/export-sample":
                write_csv(STATE.dataset, payload.get("path", "data/sample_trips_60k.csv"))
                return self._send({"ok": True, "path": payload.get("path")})
            if path == "/api/switch-acceptance":
                return self._handle_switch_acceptance(payload)
            if path == "/api/connect/revision":
                return self._handle_connect_revision(payload)
            if path == "/api/connect/replay":
                return self._handle_connect_replay()
            if path == "/api/connect/parity":
                return self._send(run_parity_gate(get_connect_world()))
            if path == "/api/connect/stress":
                return self._handle_connect_stress(payload)
            if path == "/api/connect/ingest-tape":
                return self._handle_connect_ingest_tape(payload)
            if path == "/api/connect/ticket/issue":
                return self._handle_ticket_issue(payload)
            if path == "/api/connect/ticket/change":
                return self._handle_ticket_change(payload)
            if path == "/api/connect/ticket/redeem":
                return self._handle_ticket_redeem(payload)
            return self._send({"error": "unknown path"}, 404)
        except VersionMismatchError as exc:
            return self._send({"error": str(exc)}, 409)
        except ReleaseBlockedError as exc:
            return self._send_error(exc, 409)
        except TicketError as exc:
            return self._send_error(exc, 409)
        except Exception as exc:  # noqa: BLE001
            return self._send_error(exc, 500)

    # ------------------------------------------------------------------ #
    def _status_payload(self) -> dict:
        out = {}
        for mode, eng in (("single", STATE.engines[1]), ("dual", STATE.engines[2])):
            snap = eng.versions.current
            out[mode] = {
                "round": eng.round_index,
                "snapshot_version": snap.version,
                "cut_after_col": snap.cut_after_col,
                "cut_lines": sorted(snap.cut_lines),
                "pending_switch": eng.versions.pending_switch,
                "handover_pending": (
                    None if eng.versions.handover is None
                    else {
                        "from_version": eng.versions.handover.from_version,
                        "edges": len(eng.versions.handover.remaining()),
                    }
                ),
                "last_round_elapsed": eng.history[-1].elapsed if eng.history else None,
                "total_elapsed": sum(r.elapsed for r in eng.history),
            }
        return out

    def _handle_train(self, payload):
        rounds = int(payload.get("rounds", 1))
        mode = payload.get("mode", "single")
        with STATE.lock:
            eng = STATE.engine(mode)
            reports = eng.run(rounds)
            return self._send({
                "reports": [
                    {"round": r.round_index, "mode": r.mode, "elapsed": r.elapsed,
                     "snapshot_version": r.snapshot_version,
                     "handover_delivered": len(r.handover_delivered),
                     "n_updated": r.n_updated}
                    for r in reports
                ],
                "status": self._status_payload(),
            })

    def _handle_switch(self, payload):
        cut_after_col = payload.get("cut_after_col")
        cut_lines = set(payload.get("cut_lines", ()))
        apply_modes = payload.get("modes", ["single", "dual"])
        with STATE.lock:
            results = {}
            for mode in apply_modes:
                eng = STATE.engine(mode)
                next_v = eng.request_switch(
                    None if cut_after_col is None else int(cut_after_col),
                    cut_lines,
                )
                results[mode] = {"next_version": next_v}
            return self._send({"ok": True, "requested": results})

    def _handle_predict(self, qs):
        start = qs["start"][0]
        end = qs["end"][0]
        mode = qs.get("mode", ["single"])[0]
        with STATE.lock:
            eng = STATE.engine(mode)
            result = eng.predict(start, end)
            return self._send(result)

    def _handle_reference(self, qs):
        start = qs["start"][0]
        end = qs["end"][0]
        mode = qs.get("mode", ["single"])[0]
        with STATE.lock:
            eng = STATE.engine(mode)
            snap = eng.versions.current
            ref = reference_eta(STATE.dataset, snap, start, end)
            return self._send({"reference": ref, "snapshot_version": snap.version})

    def _handle_import(self, payload):
        path = payload["path"]
        with STATE.lock:
            ds = load_csv(path)
            STATE.dataset = ds
            STATE.reset()
        reset_connect_runtime()
        return self._send({"ok": True, "trips": len(ds.trips),
                           "eval": len(ds.eval_trips)})

    def _handle_switch_acceptance(self, payload):
        new_cut = payload.get("new_cut")
        cut_lines = frozenset(payload.get("cut_lines", ()))
        with STATE.lock:
            ds = STATE.dataset
            res1 = run_switch_scenario(ds, new_cut=new_cut, cut_lines=cut_lines, n_workers=1)
            res2 = run_switch_scenario(ds, new_cut=new_cut, cut_lines=cut_lines, n_workers=2)
            # 冻结视图复现（新快照），单/双进程对照
            from .model import init_parameters
            p0 = init_parameters(ds.network.directed_edges)
            fv1 = reproduce_from_frozen(ds, res1["new_view"], p0, 1)
            fv2 = reproduce_from_frozen(ds, res2["new_view"], p0, 2)
            max_diff = max(abs(fv1[e] - fv2[e]) for e in fv1)
            return self._send({
                "handover_edges_single": len(res1["handover"]),
                "handover_edges_dual": len(res2["handover"]),
                "frozen_repro_max_diff": max_diff,
                "boundary_predictions": [
                    {"start": p["start"], "end": p["end"],
                     "predicted_minutes": p.get("predicted_minutes"),
                     "snapshot_version": p["snapshot_version"],
                     "edge_versions": p.get("edge_versions")}
                    for p in res1["boundary_predictions"]
                ],
            })

    # ------------------------------------------------------------------ #
    # 接驳放行：概览 / 乘客看板 / SSE 推送 / 修订 / 封存带重放 / 车票
    # ------------------------------------------------------------------ #
    def _handle_connect_overview(self):
        world = get_connect_world()
        svc = get_connect_service()
        with svc._lock:
            version = svc._version
            zone_rev = dict(svc._zone_revisions)
            n_conn = len(svc._connections)
        return self._send({
            "walk_s": 90.0,
            "quantile": world.model.quantile,
            "locked_rounds": 10,
            "pred_parity_tol_s": 0.2,
            "p95_limit_s": 0.140,
            "partition": world.plan.describe(),
            "n_tapes": len(world.library.tapes),
            "n_hard_miss": len(world.library.hard_tapes),
            "board_version": version,
            "zone_revisions": zone_rev,
            "n_connections": n_conn,
        })

    def _handle_connect_board(self, qs):
        passenger = qs.get("passenger_id", [None])[0]
        svc = get_connect_service()
        return self._send(svc.board_payload(passenger))

    def _handle_connect_tickets(self, qs):
        passenger = qs.get("passenger_id", [""])[0]
        svc = get_connect_service()
        tickets = svc.ledger.for_passenger(passenger) if passenger else svc.ledger.all_tickets()
        return self._send({
            "passenger_id": passenger or None,
            "tickets": [t.as_dict() for t in tickets],
            "events": [e.as_dict() for e in svc.ledger.events()[-200:]],
            "invariant_violations": svc.ledger.invariant_violations(),
        })

    def _handle_connect_stream(self):
        svc = get_connect_service()
        q = svc.subscribe()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        try:
            hello = svc.board_payload()
            hello["type"] = "hello"
            self._write_sse_chunk(hello)
            while True:
                try:
                    event = q.get(timeout=15.0)
                except Exception:  # queue.Empty：发心跳保活
                    self._write_sse_chunk({"type": "ping", "wall_ts": time.time()})
                    continue
                self._write_sse_chunk(event)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            svc.unsubscribe(q)
            try:
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            except OSError:
                pass

    def _handle_connect_revision(self, payload):
        svc = get_connect_service()
        zone = int(payload.get("zone", 0))
        edge = _parse_edge(payload["edge"])
        kwargs = {}
        if payload.get("revised_seconds") is not None:
            kwargs["revised_seconds"] = float(payload["revised_seconds"])
        else:
            kwargs["observed_seconds"] = float(payload.get("observed_seconds", 0.0))
            kwargs["alpha"] = float(payload.get("alpha", 0.5))
        event = svc.apply_revision(zone, edge, **kwargs)
        return self._send({
            "ok": True,
            "version": event["version"],
            "zone_revisions": event["zone_revisions"],
            "released": sum(1 for d in event["decisions"] if d["release"]),
            "blocked": sum(1 for d in event["decisions"] if not d["release"]),
        })

    def _handle_connect_replay(self):
        report = run_tape_gate(get_connect_world())
        return self._send(report)

    def _handle_connect_stress(self, payload):
        world = get_connect_world()
        duration = float(payload.get("duration_s", 4.0))
        rate = int(payload.get("rate_per_zone", 40))
        target = str(payload.get("target", "clone"))
        if target == "live":
            svc = get_connect_service()
            report = run_inprocess_stress(world, duration_s=duration,
                                          rate_per_zone=rate, service=svc)
        else:
            report = run_inprocess_stress(world, duration_s=duration,
                                           rate_per_zone=rate)
        return self._send(report)

    def _handle_connect_ingest_tape(self, payload):
        world = get_connect_world()
        svc = get_connect_service()
        tape = world.library.get(str(payload["tape_id"]))
        event = svc.ingest_tape(tape)
        decision = svc.evaluate(tape.tape_id)
        return self._send({"ok": True, "event_version": event["version"],
                           "decision": decision.as_dict()})

    def _handle_ticket_issue(self, payload):
        svc = get_connect_service()
        passenger = str(payload["passenger_id"])
        connection_id = str(payload["connection_id"])
        itinerary = str(payload.get("itinerary_id") or f"IT-{connection_id}")
        ticket = svc.issue_for_connection(passenger, itinerary, connection_id)
        return self._send({"ok": True, "ticket": ticket.as_dict()}, 201)

    def _handle_ticket_change(self, payload):
        svc = get_connect_service()
        ticket = svc.change_ticket(
            str(payload["ticket_id"]),
            str(payload["new_shuttle_id"]),
            float(payload["new_departure_s"]),
        )
        return self._send({"ok": True, "ticket": ticket.as_dict()}, 201)

    def _handle_ticket_redeem(self, payload):
        svc = get_connect_service()
        ticket = svc.redeem_ticket(str(payload["ticket_id"]))
        return self._send({"ok": True, "ticket": ticket.as_dict()})


def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    httpd = ThreadingHTTPServer((host, port), Handler)
    print(f"公交路网沙盘运行在 http://{host}:{port}")
    httpd.serve_forever()