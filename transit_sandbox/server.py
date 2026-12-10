"""HTTP 服务：把引擎、版本管理和参考试验暴露给 Web 沙盘。"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

from .dataset import build_dataset, load_csv, write_csv
from .engine import TrainingEngine
from .network import N_ROWS, N_COLS
from .reference import reference_eta
from .switching import run_switch_scenario, reproduce_from_frozen
from .versioning import VersionMismatchError

WEB_DIR = Path(__file__).parent / "web"


def _edge_key(e):
    return f"{e[0]}>{e[1]}"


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
    def log_message(self, fmt, *args):
        return

    def _send(self, obj, status=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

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

    def do_GET(self):
        parsed = urlparse(self.path)
        path, qs = parsed.path, parse_qs(parsed.query)
        try:
            if path in ("/", "/index.html"):
                return self._file("index.html", "text/html; charset=utf-8")
            if path == "/app.js":
                return self._file("app.js", "application/javascript; charset=utf-8")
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
            return self._send({"error": "unknown path"}, 404)
        except VersionMismatchError as exc:
            return self._send({"error": str(exc)}, 409)
        except Exception as exc:  # noqa: BLE001
            return self._send({"error": f"{type(exc).__name__}: {exc}"}, 500)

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
                return self._send({"ok": True})
            if path == "/api/import":
                return self._handle_import(payload)
            if path == "/api/export-sample":
                write_csv(STATE.dataset, payload.get("path", "data/sample_trips_60k.csv"))
                return self._send({"ok": True, "path": payload.get("path")})
            if path == "/api/switch-acceptance":
                return self._handle_switch_acceptance(payload)
            return self._send({"error": "unknown path"}, 404)
        except VersionMismatchError as exc:
            return self._send({"error": str(exc)}, 409)
        except Exception as exc:  # noqa: BLE001
            return self._send({"error": f"{type(exc).__name__}: {exc}"}, 500)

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


def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    httpd = ThreadingHTTPServer((host, port), Handler)
    print(f"公交路网沙盘运行在 http://{host}:{port}")
    httpd.serve_forever()
