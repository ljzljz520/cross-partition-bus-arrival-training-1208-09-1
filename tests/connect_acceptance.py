"""接驳放行三关验收（用户口径的可运行版本）。

三关对应任务书的硬性核对口径：

1. **权重定死 + 边界站挪隔壁分区混批 parity**
   锁死 10 轮训练权重；把切分线左侧边界列 ``r-2`` 整列挪入 B 区，
   两分区混批预测 30 条封存行程 + 24 个边界 OD；每条到站 Q95 与
   整张图单班独立推断偏差 ≤ 0.2 秒；按 90 秒步行余量筛出的可出票
   班次集合必须完全一致（镜像挪区同样核对）。

2. **30 次跨区晚点封存行车带重放**
   30 条带中固定 8 条按封存实际记录铁定赶不上（实际到站+90s > 接驳
   实际发车）。逐条重放分区修订后，这 8 条必须全部拦截、一张票不放；
   其余 22 条全部放行且每条都满足 Q95+90s ≤ 发车。并演练：
   同乘客同行程重复出票被拒、改签后旧票 VOIDED 且核销被拒、新票可核销、
   32 线程抢票恰好 1 张有效、16 线程并发核销恰好 1 次成功。

3. **两区各 40 修订/秒并发 + 乘客界面可见 P95 < 140ms**
   起真实 HTTP 服务，两个发送线程分别以严格 40Hz 向
   ``/api/connect/revision`` 回传修订；一条长连 SSE 监听器逐帧测量
   “修订入内核 → 乘客界面收到 board 推送”的端到端延迟（主指标），
   两个定节奏（20ms）看板轮询线程模拟真实乘客界面的拉取通路；
   另做修订→硬带翻转轮询可见延迟与独立 SSE 推送核对。

直接运行：``python3 tests/connect_acceptance.py``
或：``python run.py connect-acceptance [--duration 5] [--rate 40]``
"""

from __future__ import annotations

import http.client
import json
import os
import socket
import sys
import threading
import time
from http.server import ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transit_sandbox.connect_flow import (
    P95_LATENCY_LIMIT_S,
    PRED_PARITY_TOL_S,
    REVISION_RATE_PER_ZONE,
    build_world,
    run_parity_gate,
    run_tape_gate,
)
from transit_sandbox.partitioned import WALK_MARGIN_SECONDS
from transit_sandbox.tapes import N_HARD_MISSES, N_TAPES

DEFAULT_DURATION_S = 5.0
WORLD = None


def get_world():
    global WORLD
    if WORLD is None:
        WORLD = build_world()
    return WORLD


def _percentile(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    idx = min(len(xs) - 1, max(0, int(q * len(xs) + 0.999999) - 1))
    return xs[idx]


# ---------------------------------------------------------------------- #
# 第一关：分区混批 parity
# ---------------------------------------------------------------------- #
def gate_parity() -> dict:
    world = get_world()
    rep = run_parity_gate(world)
    worst = rep["worst_q_diff_s"]
    assert worst <= PRED_PARITY_TOL_S, f"预测偏差 {worst}s > {PRED_PARITY_TOL_S}s"
    assert rep["pred_parity_ok"], f"路径或分位不一致：{rep['path_mismatch']}"
    assert rep["issuable_set_match"], "90 秒余量筛出的可出票班次集合不一致"
    assert rep["mirror"]["pred_parity_ok"] is True
    assert rep["mirror"]["issuable_set_match"], "镜像挪区的可出票集合不一致"
    print(f"  请求 {rep['n_requests']} 趟（30 封存行程 + 24 边界 OD），"
          f"混批 batch=8，分区方案：边界列 r-2 挪入 B 区")
    print(f"  每趟 Q95 最大偏差 {worst:.3e}s（阈值 {PRED_PARITY_TOL_S}s）；"
          f"各站分位最大偏差 {rep['worst_station_q_diff_s']:.3e}s；路径全部一致")
    print(f"  90s 步行余量可出票班次：整图 {rep['n_issuable_whole']} / "
          f"混批 {rep['n_issuable_mixed']}，集合完全相同 = {rep['issuable_set_match']}")
    print(f"  镜像（r-3 挪入 A 区）最大偏差 {rep['mirror']['worst_q_diff_s']:.3e}s，"
          f"集合一致 = {rep['mirror']['issuable_set_match']}")
    return rep


# ---------------------------------------------------------------------- #
# 第二关：30 封存带重放 + 车票不变量
# ---------------------------------------------------------------------- #
def gate_tapes() -> dict:
    world = get_world()
    rep = run_tape_gate(world)
    assert rep["n_tapes"] == N_TAPES == 30
    assert rep["n_hard"] == N_HARD_MISSES == 8
    assert rep["hard_label_equals_actual_miss"], "硬晚点标注与封存实际记录不一致"
    assert rep["hard_all_blocked"], "存在硬晚点带未被放行规则拦截"
    assert rep["hard_zero_tickets"], f"8 处铁定赶不上的换乘放出了 {rep['hard_total_tickets_issued']} 张票"
    assert rep["catch_all_released"], "存在可赶班次被错误拦截"
    assert rep["every_issue_respects_walk"], "存在出票不满足 90 秒步行余量"
    lc = rep["lifecycle"]
    assert lc["duplicate_issue_rejected"], "同行程重复出票未被拒绝"
    assert lc["old_status_after_change"] == "VOIDED", "改签后旧票未作废"
    assert lc["old_redeem_blocked"], "改签旧票仍可核销"
    assert lc["new_redeem_ok"], "改签新票核销失败"
    assert not lc["invariant_violations"], lc["invariant_violations"]
    ri = rep["issue_race"]
    assert ri["single_valid_ticket"], f"并发出票未保证唯一：{ri}"
    rr = rep["redeem_race"]
    assert rr["redeem_successes"] == 1, f"并发核销成功次数应为 1：{rr}"
    print(f"  封存带 {rep['n_tapes']} 条；按实际记录铁定赶不上 {rep['n_hard']} 条 "
          f"{rep['hard_ids']}，与生成标注完全一致")
    print(f"  重放修订后：8 条硬带全部拦截（模型余量 "
          f"{min(r['model_slack_s'] for r in rep['rows'] if r['hard_miss']):.1f}~"
          f"{max(r['model_slack_s'] for r in rep['rows'] if r['hard_miss']):.1f}s），"
          f"硬带出票 {rep['hard_total_tickets_issued']} 张")
    catch_slacks = [r["model_slack_s"] for r in rep["rows"] if not r["hard_miss"]]
    print(f"  22 条可赶带全部放行，模型余量 {min(catch_slacks):.1f}~{max(catch_slacks):.1f}s；"
          f"共出票 {rep['catch_total_issued']} 张（每带 4 名乘客）")
    print(f"  改签链路：重复出票被拒；旧票 {lc['old_ticket_id']} → VOIDED；"
          f"旧票核销被拒（{lc['old_redeem_error'][:48]}…）；新票 {lc['new_ticket_id']} 核销成功")
    print(f"  并发不变量：32 线程抢同一行程 → 成功 {ri['successes']} / 冲突 {ri['conflicts']}，"
          f"有效票恰 1 张；16 线程核销同票 → 成功 {rr['redeem_successes']} / 拒绝 {rr['rejected']}")
    return rep


# ---------------------------------------------------------------------- #
# 第三关：真实 HTTP 并发，两区 40/s，乘客看板 P95 < 140ms
# ---------------------------------------------------------------------- #
def _client_conn(port: int) -> http.client.HTTPConnection:
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.connect()
    try:
        c.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except OSError:
        pass
    return c


def _http_post(port: int, path: str, body: dict, conn: http.client.HTTPConnection | None = None):
    own = conn is None
    c = conn or _client_conn(port)
    data = json.dumps(body).encode("utf-8")
    c.request("POST", path, body=data, headers={"Content-Type": "application/json",
                                                "Content-Length": str(len(data))})
    r = c.getresponse()
    raw = r.read()
    if own:
        c.close()
    return r.status, json.loads(raw or b"{}")


def _http_get(port: int, path: str, conn: http.client.HTTPConnection):
    conn.request("GET", path)
    r = conn.getresponse()
    raw = r.read()
    return r.status, json.loads(raw or b"{}")


UI_POLL_INTERVAL_S = 0.02
UI_POLL_THREADS = 2


def _sse_visibility_listener(port: int, stop: threading.Event, sink: dict) -> None:
    """长连 SSE：解析 chunked/SSE 帧，测修订生成到界面收到的端到端延迟。

    服务端与验收脚本同进程，事件里的 ``perf_ts`` 与本线程的
    ``time.perf_counter`` 同一时钟，差值即“推送可见延迟”。
    """
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    sink["conn"] = conn
    try:
        conn.request("GET", "/api/connect/stream",
                     headers={"Accept": "text/event-stream",
                              "Cache-Control": "no-cache"})
        resp = conn.getresponse()
        try:
            conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.sock.settimeout(1.0)  # 停机时读循环最多 1s 内感知停止
        except OSError:
            pass
        sink["hello"] = False
        while not stop.is_set():
            try:
                line = resp.readline()
            except (socket.timeout, TimeoutError):
                continue
            except OSError:
                if stop.is_set():
                    break
                raise
            if not line:
                break
            if not line.startswith(b"data:"):
                continue
            try:
                ev = json.loads(line[5:].strip().decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                continue
            if ev.get("type") == "hello":
                sink["hello"] = True
            elif ev.get("type") == "board":
                pts = ev.get("perf_ts")
                if pts is not None:
                    sink["latencies"].append(max(0.0, time.perf_counter() - float(pts)))
                sink["versions"].append(int(ev["version"]))
                sink["events"] += 1
    except Exception as exc:  # noqa: BLE001
        if not stop.is_set():
            sink["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            conn.close()
        except Exception:  # noqa: BLE001
            pass


def gate_concurrency(duration_s: float = DEFAULT_DURATION_S,
                     rate_per_zone: int = REVISION_RATE_PER_ZONE) -> dict:
    from transit_sandbox import server as server_mod

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server_mod.Handler)
    port = httpd.server_address[1]
    server_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    server_thread.start()

    try:
        svc = server_mod.get_connect_service()  # 与 HTTP Handler 同一单例
        edges_by_zone: dict[int, list[tuple[str, str]]] = {0: [], 1: []}
        for e in svc.model.center_s:
            edges_by_zone[svc.plan.edge_owner(e)].append(e)
        for z in edges_by_zone:
            edges_by_zone[z].sort()

        stop = threading.Event()
        sent = {0: 0, 1: 0}
        send_errors: list[str] = []
        latencies: list[float] = []
        lat_lock = threading.Lock()
        last_boards: list[dict] = []
        post_latencies: dict[int, list[float]] = {0: [], 1: []}
        span_first: dict[int, float | None] = {0: None, 1: None}
        span_last: dict[int, float | None] = {0: None, 1: None}

        def sender(zone: int) -> None:
            c = _client_conn(port)
            edges = edges_by_zone[zone]
            interval = 1.0 / rate_per_zone
            next_at = time.perf_counter()
            i = 0
            try:
                while not stop.is_set():
                    e = edges[i % len(edges)]
                    cur = svc.model.center_s[e]
                    jitter = (((i * 1103515245 + 12345) >> 16) % 13 - 6) * 0.25
                    body = {
                        "zone": zone,
                        "edge": f"{e[0]}>{e[1]}",
                        "observed_seconds": cur + jitter,
                        "alpha": 0.5,
                    }
                    if span_first[zone] is None:
                        span_first[zone] = time.perf_counter()
                    t_post = time.perf_counter()
                    try:
                        status, _ = _http_post(port, "/api/connect/revision", body, conn=c)
                        post_latencies[zone].append(time.perf_counter() - t_post)
                        if status != 200:
                            send_errors.append(f"zone{zone} HTTP {status}")
                        else:
                            sent[zone] += 1
                    except Exception as exc:  # noqa: BLE001
                        send_errors.append(f"zone{zone} {type(exc).__name__}: {exc}")
                    span_last[zone] = time.perf_counter()
                    i += 1
                    next_at += interval
                    wait = next_at - time.perf_counter()
                    if wait > 0:
                        time.sleep(wait)
                    else:
                        next_at = time.perf_counter()
            finally:
                c.close()

        def prober() -> None:
            c = _client_conn(port)
            try:
                while not stop.is_set():
                    t0 = time.perf_counter()
                    status, board = _http_get(port, "/api/connect/board?passenger_id=P-UI-01", c)
                    dt = time.perf_counter() - t0
                    if status == 200:
                        with lat_lock:
                            latencies.append(dt)
                            last_boards.append(board)
                    else:
                        send_errors.append(f"prober HTTP {status}")
                    time.sleep(UI_POLL_INTERVAL_S)  # 真实 UI 定节奏轮询，不紧密空转
            except Exception as exc:  # noqa: BLE001
                send_errors.append(f"prober {type(exc).__name__}: {exc}")
            finally:
                c.close()

        # ---- SSE 乘客界面长连：负载开始前接入，全程测量推送可见延迟 ----
        sse_sink: dict = {"latencies": [], "versions": [], "events": 0,
                          "hello": False, "error": None, "conn": None}
        sse_stop = threading.Event()
        sse_thread = threading.Thread(
            target=_sse_visibility_listener, args=(port, sse_stop, sse_sink), daemon=True)
        sse_thread.start()
        hello_deadline = time.perf_counter() + 5.0
        while not sse_sink["hello"] and time.perf_counter() < hello_deadline:
            time.sleep(0.01)
        assert sse_sink["hello"], "SSE 长连未收到 hello 帧"

        threads = [threading.Thread(target=sender, args=(z,), daemon=True) for z in (0, 1)]
        threads += [threading.Thread(target=prober, daemon=True)
                    for _ in range(UI_POLL_THREADS)]
        t_start = time.perf_counter()
        for t in threads:
            t.start()
        time.sleep(duration_s)
        stop.set()
        for t in threads:
            t.join(timeout=10)
        elapsed = time.perf_counter() - t_start

        expected_events = sum(sent.values())
        drain_deadline = time.perf_counter() + 2.0
        while (sse_sink["events"] < expected_events
               and time.perf_counter() < drain_deadline):
            time.sleep(0.01)
        sse_stop.set()
        if sse_sink["conn"] is not None:
            try:
                sse_sink["conn"].close()
            except Exception:  # noqa: BLE001
                pass
        sse_thread.join(timeout=5)

        # ---- 正确性：HTTP 看板与服务端当前重算结果逐项一致 ----
        check_conn = _client_conn(port)
        try:
            status, board = _http_get(port, "/api/connect/board?passenger_id=P-UI-01", check_conn)
        finally:
            check_conn.close()
        assert status == 200
        with svc._lock:
            svc.decisions()
            server_dec = {d["connection_id"]: d for d in board["decisions"]}
            for cid, dec in svc._decisions.items():
                got = server_dec[cid]
                assert abs(got["q_arrival_s"] - dec.q_arrival_s) < 1e-6, cid
                assert got["release"] == dec.release, cid
                assert abs(got["slack_s"] - dec.slack_s) < 1e-6, cid
            assert board["version"] == svc._version
        consistency_ok = True

        # ---- 翻转可见延迟：对硬带 T02 注入封存修订，轮询乘客看板 ----
        flip_lag_s = None
        before = svc._decisions["T02"].release
        t0 = time.perf_counter()
        st, ingest = _http_post(port, "/api/connect/ingest-tape", {"tape_id": "T02"})
        assert st == 200, ingest
        poll_conn = _client_conn(port)
        try:
            deadline = time.perf_counter() + 2.0
            while time.perf_counter() < deadline:
                _, b = _http_get(port, "/api/connect/board", poll_conn)
                d = next(x for x in b["decisions"] if x["connection_id"] == "T02")
                if d["release"] is False:
                    flip_lag_s = time.perf_counter() - t0
                    break
                time.sleep(0.005)
        finally:
            poll_conn.close()
        assert before is True, "压测前 T02 基线应放行（锁权重无晚点修订）"
        assert flip_lag_s is not None, "T02 修订后看板未翻转为拦截"

        # ---- SSE 推送通路：建立流后发一条修订，应收到 board 事件 ----
        sse_func_ok = _check_sse_push(port)

        latencies.sort()
        p50 = _percentile(latencies, 0.50)
        p95 = _percentile(latencies, 0.95)
        p99 = _percentile(latencies, 0.99)

        push_lat = sorted(sse_sink["latencies"])
        push_p50 = _percentile(push_lat, 0.50)
        push_p95 = _percentile(push_lat, 0.95)
        push_p99 = _percentile(push_lat, 0.99)
        versions = sse_sink["versions"]
        versions_monotonic = all(b > a for a, b in zip(versions, versions[1:]))

        post_all = sorted(post_latencies[0] + post_latencies[1])
        post_p95 = _percentile(post_all, 0.95)

        measured_rate = {z: round(sent[z] / duration_s, 1) for z in sent}
        span_rate: dict[int, float] = {}
        for z in sent:
            first, last = span_first[z], span_last[z]
            span_rate[z] = (
                round((sent[z] - 1) / max(1e-6, last - first), 1)
                if first is not None and last is not None else 0.0
            )

        push_p95_ok = push_p95 < P95_LATENCY_LIMIT_S
        board_p95_ok = p95 < P95_LATENCY_LIMIT_S
        sse_load_ok = (
            sse_sink["error"] is None
            and versions_monotonic
            and sse_sink["events"] >= expected_events * 0.95
        )
        report = {
            "duration_s": round(elapsed, 3),
            "load_window_s": duration_s,
            "rate_target_per_zone": rate_per_zone,
            "sent_by_zone": sent,
            "actual_rate_per_zone": measured_rate,
            "span_rate_per_zone": span_rate,
            "send_errors": send_errors[:5],
            "board_samples": len(latencies),
            "board_p50_ms": round(p50 * 1000, 2),
            "board_p95_ms": round(p95 * 1000, 2),
            "board_p99_ms": round(p99 * 1000, 2),
            "board_p95_pass": board_p95_ok,
            "post_p95_ms": round(post_p95 * 1000, 2),
            "sse_events": sse_sink["events"],
            "sse_expected_events": expected_events,
            "sse_push_p50_ms": round(push_p50 * 1000, 2),
            "sse_push_p95_ms": round(push_p95 * 1000, 2),
            "sse_push_p99_ms": round(push_p99 * 1000, 2),
            "sse_push_p95_pass": push_p95_ok,
            "sse_versions_monotonic": versions_monotonic,
            "sse_listener_error": sse_sink["error"],
            "p95_limit_ms": P95_LATENCY_LIMIT_S * 1000,
            "p95_pass": push_p95_ok and board_p95_ok,
            "consistency_ok": consistency_ok,
            "flip_visibility_ms": round(flip_lag_s * 1000, 1),
            "sse_push_ok": sse_func_ok and sse_load_ok,
        }
        assert not send_errors, f"修订/探针请求出错：{send_errors[:3]}"
        assert all(sent[z] >= rate_per_zone * duration_s * 0.9 for z in (0, 1)), \
            f"未达到 40/s 加载强度：sent={sent} 实测速率={measured_rate} 窗口={duration_s}s"
        assert len(latencies) >= 100, f"看板样本不足：{len(latencies)}"
        assert sse_load_ok, (
            f"SSE 负载推送不完整：events={sse_sink['events']}/{expected_events} "
            f"monotonic={versions_monotonic} error={sse_sink['error']}")
        assert push_p95_ok, f"SSE 推送可见 P95 {push_p95*1000:.1f}ms >= 140ms"
        assert board_p95_ok, f"看板轮询 P95 {p95*1000:.1f}ms >= 140ms"
        assert sse_func_ok, "独立 SSE 通路未收到修订后的 board 事件"
        return report
    finally:
        httpd.shutdown()
        httpd.server_close()
        server_thread.join(timeout=5)


def _check_sse_push(port: int) -> bool:
    sock = socket.create_connection(("127.0.0.1", port), timeout=5)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sock.settimeout(3.0)
    buf = b""
    try:
        sock.sendall(
            b"GET /api/connect/stream HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            b"Accept: text/event-stream\r\nConnection: close\r\n\r\n"
        )
        deadline = time.time() + 3.0
        while b'"type": "hello"' not in buf and time.time() < deadline:
            chunk = sock.recv(4096)
            if not chunk:
                return False
            buf += chunk
        # 经另一条连接发一条修订
        c = _client_conn(port)
        try:
            _http_post(port, "/api/connect/revision",
                       {"zone": 0, "edge": "0-0>0-1", "observed_seconds": 200.0,
                        "alpha": 0.5}, conn=c)
        finally:
            c.close()
        deadline = time.time() + 3.0
        while b'"type": "board"' not in buf and time.time() < deadline:
            chunk = sock.recv(4096)
            if not chunk:
                break
            buf += chunk
        return b'"type": "board"' in buf
    except OSError:
        return False
    finally:
        try:
            sock.close()
        except OSError:
            pass


# ---------------------------------------------------------------------- #
# 汇总入口
# ---------------------------------------------------------------------- #
def run_all(duration_s: float = DEFAULT_DURATION_S,
            rate_per_zone: int = REVISION_RATE_PER_ZONE) -> bool:
    print("=" * 72)
    print("接驳放行验收：跨区图分位数 → 放行窗口 → 一票到底")
    print("=" * 72)
    failures: list[tuple[str, str]] = []

    gates = [
        ("第一关  锁权重 + 边界站挪区混批 parity（≤0.2s / 可出票集合完全一致）",
         lambda: gate_parity()),
        ("第二关  30 次跨区晚点封存带重放（8 处铁定赶不上零票 + 一票不变量）",
         lambda: gate_tapes()),
        (f"第三关  两区各 {rate_per_zone}/s 修订并发，乘客看板 P95 < 140ms",
         lambda: gate_concurrency(duration_s, rate_per_zone)),
    ]
    for name, fn in gates:
        print(f"\n[{name}]")
        t0 = time.perf_counter()
        try:
            rep = fn()
            print(f"  通过（{time.perf_counter() - t0:.2f}s）")
            if name.startswith("第三关"):
                print(f"  实际发送 {rep['sent_by_zone']}（窗口速率 "
                      f"{rep['actual_rate_per_zone']}/s/区，按首尾跨度 "
                      f"{rep['span_rate_per_zone']}/s/区），看板轮询样本 {rep['board_samples']}")
                print(f"  乘客界面 SSE 推送可见延迟 P50={rep['sse_push_p50_ms']}ms "
                      f"P95={rep['sse_push_p95_ms']}ms P99={rep['sse_push_p99_ms']}ms"
                      f"（{rep['sse_events']}/{rep['sse_expected_events']} 帧，"
                      f"版本连续={rep['sse_versions_monotonic']}，上限 "
                      f"{rep['p95_limit_ms']}ms）—— {'达标' if rep['sse_push_p95_pass'] else '不达标'}")
                print(f"  看板轮询延迟 P50={rep['board_p50_ms']}ms P95={rep['board_p95_ms']}ms "
                      f"P99={rep['board_p99_ms']}ms；修订 POST P95={rep['post_p95_ms']}ms")
                print(f"  看板与服务端重算一致={rep['consistency_ok']}；"
                      f"硬带翻转可见={rep['flip_visibility_ms']}ms；独立 SSE 复核={rep['sse_push_ok']}")
        except AssertionError as exc:
            failures.append((name, str(exc)))
            print(f"  失败（断言）：{exc}")
        except Exception as exc:  # noqa: BLE001
            failures.append((name, f"{type(exc).__name__}: {exc}"))
            print(f"  异常：{type(exc).__name__}: {exc}")

    print("\n" + "=" * 72)
    if failures:
        print(f"{len(failures)} 关未通过：")
        for n, why in failures:
            print(f"  - {n}\n    {why}")
        return False
    print("接驳放行三关全部通过")
    return True


# pytest 细粒度入口（无 pytest 时可直接运行本文件）
def test_gate_parity():
    assert gate_parity() is not None


def test_gate_tapes():
    assert gate_tapes() is not None


def test_gate_concurrency():
    rep = gate_concurrency(duration_s=3.0, rate_per_zone=40)
    assert rep["p95_pass"] and rep["consistency_ok"] and rep["sse_push_ok"]


if __name__ == "__main__":
    raise SystemExit(0 if run_all() else 1)
