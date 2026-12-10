"""接驳放行三关的编排层：被 tests/connect_acceptance.py 与 HTTP 接口共用。

- :func:`build_world`：锁死 10 轮训练权重 → 分位数模型 → 30 条封存带；
- :func:`run_parity_gate`：边界站挪区 + 混批 vs 整图单班独立推断；
- :func:`run_tape_gate`：30 条封存带逐条独立重放、放行、出票，
  并演练改签作废旧票/旧票拒核销与同行程并发出票唯一票；
- :func:`run_inprocess_stress`：两区各 40 修订/秒下的看板延迟与推送延迟。
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass

from .dataset import Dataset, build_dataset
from .engine import TrainingEngine
from .partitioned import (
    PartitionPlan,
    TripRequest,
    parity_report,
    WALK_MARGIN_SECONDS,
)
from .quantiles import DEFAULT_QUANTILE, GraphQuantileModel
from .release import ReleaseBlockedError, ReleaseService
from .tapes import (
    FEEDER_PASSENGERS,
    HARD_MISS_INDICES,
    N_HARD_MISSES,
    N_TAPES,
    TapeLibrary,
    build_tape_library,
)
from .tickets import TicketConflictError, TicketStateError, TicketVoidedError

LOCKED_ROUNDS = 10
PRED_PARITY_TOL_S = 0.2
P95_LATENCY_LIMIT_S = 0.140
REVISION_RATE_PER_ZONE = 40


@dataclass
class ConnectWorld:
    dataset: Dataset
    engine: TrainingEngine
    model: GraphQuantileModel
    library: TapeLibrary
    plan: PartitionPlan

    def clone_service(self) -> ReleaseService:
        return ReleaseService(self.model.clone(), plan=self.plan)


def build_world(dataset: Dataset | None = None, rounds: int = LOCKED_ROUNDS) -> ConnectWorld:
    ds = dataset or build_dataset()
    engine = TrainingEngine(ds, n_workers=1)
    engine.run(rounds)  # 固定种子初值 + 确定性 EMA：权重从此定死
    model = GraphQuantileModel.from_engine(ds, engine, DEFAULT_QUANTILE)
    library = build_tape_library(ds, model)
    return ConnectWorld(dataset=ds, engine=engine, model=model, library=library,
                        plan=PartitionPlan())


def build_parity_requests(library: TapeLibrary) -> tuple[list[TripRequest], dict[str, float]]:
    """30 条封存行程（给定实际路径）+ 24 个规范边界 OD（整图最短路推断）。"""
    requests: list[TripRequest] = []
    departures: dict[str, float] = {}
    for tape in library.tapes:
        requests.append(
            TripRequest(
                trip_id=tape.tape_id,
                start=tape.path[0],
                end=tape.transfer_station,
                path=tape.path,
            )
        )
        departures[tape.tape_id] = tape.departure_s
    for r in range(12):
        left, right = f"{r}-2", f"{r}-3"
        requests.append(TripRequest(f"B{r}-L2R3", left, right))
        requests.append(TripRequest(f"B{r}-R3L2", right, left))
    return requests, departures


def run_parity_gate(world: ConnectWorld, *, moved_to_zone: int = 1,
                     batch_size: int = 8) -> dict:
    requests, departures = build_parity_requests(world.library)
    plan = PartitionPlan(moved_col=2, moved_to_zone=moved_to_zone)
    report = parity_report(
        world.model,
        requests,
        departures,
        plan=plan,
        batch_size=batch_size,
        tol_s=PRED_PARITY_TOL_S,
    )
    # 镜像方案：把右侧边界列 r-3 挪回 A 区，同样必须逐位对齐
    mirror = PartitionPlan(moved_col=3, moved_to_zone=0)
    mirror_report = parity_report(
        world.model, requests, departures, plan=mirror, batch_size=batch_size,
        tol_s=PRED_PARITY_TOL_S,
    )
    report["mirror"] = {
        "worst_q_diff_s": mirror_report["worst_q_diff_s"],
        "pred_parity_ok": mirror_report["pred_parity_ok"],
        "issuable_set_match": mirror_report["issuable_set_match"],
        "plan": mirror_report["plan"],
    }
    report["gate_ok"] = (
        report["pred_parity_ok"]
        and report["issuable_set_match"]
        and report["worst_q_diff_s"] <= PRED_PARITY_TOL_S
        and mirror_report["pred_parity_ok"]
        and mirror_report["issuable_set_match"]
    )
    return report


def _percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    xs = sorted(sorted_values)
    idx = min(len(xs) - 1, max(0, math.ceil(q * len(xs)) - 1))
    return xs[idx]


def concurrent_issue_race(service: ReleaseService, passenger: str, itinerary: str,
                          connection_id: str, n_threads: int = 32) -> dict:
    """同一乘客同一行程并发出票：必须恰好 1 张有效票。"""
    successes: list[str] = []
    conflicts = 0
    other_errors: list[str] = []
    barrier = threading.Barrier(n_threads)

    def worker() -> None:
        nonlocal conflicts
        barrier.wait()
        try:
            t = service.issue_for_connection(passenger, itinerary, connection_id)
            successes.append(t.ticket_id)
        except TicketConflictError:
            conflicts += 1
        except Exception as exc:  # noqa: BLE001
            other_errors.append(f"{type(exc).__name__}: {exc}")

    threads = [threading.Thread(target=worker) for _ in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    valid = service.ledger.valid_ticket(passenger, itinerary)
    return {
        "threads": n_threads,
        "successes": len(successes),
        "success_ticket_ids": sorted(successes),
        "conflicts": conflicts,
        "other_errors": other_errors,
        "single_valid_ticket": valid is not None and len(successes) == 1,
        "invariant_violations": service.ledger.invariant_violations(),
    }


def concurrent_redeem_race(service: ReleaseService, ticket_id: str,
                           n_threads: int = 16) -> dict:
    """同一张票并发核销：恰好一次成功。"""
    successes = 0
    rejected = 0
    other: list[str] = []
    lock = threading.Lock()
    barrier = threading.Barrier(n_threads)

    def worker() -> None:
        nonlocal successes, rejected
        barrier.wait()
        try:
            service.redeem_ticket(ticket_id)
            with lock:
                successes += 1
        except (TicketStateError, TicketVoidedError):
            with lock:
                rejected += 1
        except Exception as exc:  # noqa: BLE001
            with lock:
                other.append(f"{type(exc).__name__}: {exc}")

    threads = [threading.Thread(target=worker) for _ in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    ticket = service.ledger.get(ticket_id)
    return {
        "threads": n_threads,
        "redeem_successes": successes,
        "rejected": rejected,
        "other_errors": other,
        "final_status": ticket.status,
    }


def run_tape_gate(world: ConnectWorld) -> dict:
    """30 条封存带重放核对 + 车票生命周期与并发竞态。"""
    library = world.library
    rows: list[dict] = []
    total_issued = 0
    hard_issued = 0
    lifecycle: dict = {}
    race_issue: dict = {}
    race_redeem: dict = {}
    services: dict[str, ReleaseService] = {}

    for tape in library.tapes:
        service = world.clone_service()
        service.register_tape(tape)
        event = service.ingest_tape(tape)  # 封存带修订经同一修订入口进入
        decision = service.evaluate(tape.tape_id)
        services[tape.tape_id] = service

        issued_ids: list[str] = []
        blocked_passengers = 0
        for pid in tape.passengers:
            try:
                ticket = service.issue_for_connection(pid, tape.itinerary_id, tape.tape_id)
                issued_ids.append(ticket.ticket_id)
                total_issued += 1
            except ReleaseBlockedError:
                blocked_passengers += 1
        if tape.hard_miss:
            hard_issued += len(issued_ids)

        rows.append(
            {
                "tape_id": tape.tape_id,
                "index": tape.index,
                "row": tape.row,
                "direction": tape.direction,
                "transfer_station": tape.transfer_station,
                "shuttle_id": tape.shuttle_id,
                "hard_miss": tape.hard_miss,
                "actual_miss": tape.is_actual_miss(),
                "actual_slack_s": round(tape.actual_slack_s(), 3),
                "delay_s": tape.incident_delay_s,
                "q95_after_revision_s": round(decision.q_arrival_s, 3),
                "mean_after_revision_s": round(decision.mean_arrival_s, 3),
                "departure_s": round(tape.departure_s, 3),
                "model_slack_s": round(decision.slack_s, 3),
                "release": decision.release,
                "revision_version": event["version"],
                "passengers": len(tape.passengers),
                "issued": len(issued_ids),
                "issued_ticket_ids": issued_ids,
                "blocked_passengers": blocked_passengers,
            }
        )

    # ---- 车票生命周期：在 T00（可赶）的重放服务上演练 领票→冲突→改签→旧票拒核销→新票核销
    t00 = library.get("T00")
    svc0 = services["T00"]
    pid0 = t00.passengers[0]
    first = svc0.ledger.valid_ticket(pid0, t00.itinerary_id)
    assert first is not None
    duplicate_rejected = False
    duplicate_error = ""
    try:
        svc0.issue_for_connection(pid0, t00.itinerary_id, "T00")
    except TicketConflictError as exc:
        duplicate_rejected = True
        duplicate_error = str(exc)

    late_departure = t00.departure_s + 300.0
    replacement = svc0.change_ticket(first.ticket_id, t00.alt_shuttle_id, late_departure)
    old_after_change = svc0.ledger.get(first.ticket_id)
    old_redeem_blocked = False
    old_redeem_error = ""
    try:
        svc0.redeem_ticket(first.ticket_id)
    except TicketVoidedError as exc:
        old_redeem_blocked = True
        old_redeem_error = str(exc)
    new_redeem_ok = False
    try:
        svc0.redeem_ticket(replacement.ticket_id)
        new_redeem_ok = svc0.ledger.get(replacement.ticket_id).status == "REDEEMED"
    except TicketError as exc:  # noqa: BLE001
        old_redeem_error = f"新票核销异常: {exc}"
    lifecycle = {
        "passenger_id": pid0,
        "old_ticket_id": first.ticket_id,
        "new_ticket_id": replacement.ticket_id,
        "old_status_after_change": old_after_change.status,
        "old_void_reason": old_after_change.void_reason,
        "new_change_of": replacement.change_of,
        "duplicate_issue_rejected": duplicate_rejected,
        "duplicate_error": duplicate_error,
        "old_redeem_blocked": old_redeem_blocked,
        "old_redeem_error": old_redeem_error,
        "new_redeem_ok": new_redeem_ok,
        "invariant_violations": svc0.ledger.invariant_violations(),
    }

    # ---- 并发出票竞态：独立服务，同一乘客同一行程 32 线程抢票
    race_tape = library.get("T03")  # 普通可赶带
    race_svc = world.clone_service()
    race_svc.register_tape(race_tape)
    race_svc.ingest_tape(race_tape)
    race_issue = concurrent_issue_race(
        race_svc, "P-RACE-001", race_tape.itinerary_id, race_tape.tape_id, n_threads=32
    )
    win_id = race_issue["success_ticket_ids"][0]
    race_redeem = concurrent_redeem_race(race_svc, win_id, n_threads=16)

    hard_rows = [r for r in rows if r["hard_miss"]]
    catch_rows = [r for r in rows if not r["hard_miss"]]
    actual_bad_ids = {r["tape_id"] for r in rows if r["actual_miss"]}
    hard_ids = {t.tape_id for t in library.hard_tapes}
    report = {
        "n_tapes": len(rows),
        "n_hard": len(hard_rows),
        "hard_ids": sorted(hard_ids),
        "actual_miss_ids": sorted(actual_bad_ids),
        "hard_label_equals_actual_miss": actual_bad_ids == hard_ids,
        "hard_all_blocked": all(not r["release"] for r in hard_rows),
        "hard_total_tickets_issued": hard_issued,
        "hard_zero_tickets": hard_issued == 0,
        "catch_all_released": all(r["release"] for r in catch_rows),
        "catch_total_issued": sum(r["issued"] for r in catch_rows),
        "total_issued": total_issued,
        "every_issue_respects_walk": all(
            r["model_slack_s"] >= 0 for r in rows if r["issued"] > 0
        ),
        "rows": rows,
        "lifecycle": lifecycle,
        "issue_race": race_issue,
        "redeem_race": race_redeem,
        "gate_ok": (
            len(rows) == N_TAPES
            and len(hard_rows) == N_HARD_MISSES
            and actual_bad_ids == hard_ids
            and all(not r["release"] for r in hard_rows)
            and hard_issued == 0
            and all(r["release"] for r in catch_rows)
            and lifecycle["old_status_after_change"] == "VOIDED"
            and lifecycle["duplicate_issue_rejected"]
            and lifecycle["old_redeem_blocked"]
            and lifecycle["new_redeem_ok"]
            and not lifecycle["invariant_violations"]
            and race_issue["single_valid_ticket"]
            and not race_issue["invariant_violations"]
            and race_redeem["redeem_successes"] == 1
        ),
    }
    return report


def run_inprocess_stress(
    world: ConnectWorld,
    duration_s: float = 4.0,
    rate_per_zone: int = REVISION_RATE_PER_ZONE,
    n_probe_threads: int = 2,
    probe_interval_s: float = 0.02,
    service: ReleaseService | None = None,
) -> dict:
    """进程内压测：两区按 40/s 发 EMA 修订，同时以 UI 定节奏采样看板。

    传入 ``service`` 时压在活的放行服务上（界面 SSE 可同步看到版本飞涨）；
    否则克隆一个独立服务（验收/按钮自检互不污染台账与看板）。
    """
    own_service = service is None
    if service is None:
        service = world.clone_service()
        for tape in world.library.tapes:
            service.register_tape(tape)
    edges_by_zone: dict[int, list[tuple[str, str]]] = {0: [], 1: []}
    for e in world.model.center_s:
        edges_by_zone[world.plan.edge_owner(e)].append(e)
    for z in edges_by_zone:
        edges_by_zone[z].sort()

    stop = threading.Event()
    sent = {0: 0, 1: 0}
    send_errors: list[str] = []
    latencies: list[float] = []
    lat_lock = threading.Lock()
    push_latencies: list[float] = []
    push_q = service.subscribe()

    def push_collector() -> None:
        while not stop.is_set():
            try:
                ev = push_q.get(timeout=0.05)
            except Exception:  # noqa: BLE001
                continue
            push_latencies.append(max(0.0, time.perf_counter() - ev["perf_ts"]))

    def producer(zone: int) -> None:
        edges = edges_by_zone[zone]
        interval = 1.0 / rate_per_zone
        next_at = time.perf_counter()
        i = 0
        while not stop.is_set():
            e = edges[i % len(edges)]
            cur = service.model.center_s[e]
            jitter = (((i * 1103515245 + 12345) >> 16) % 13 - 6) * 0.25
            try:
                service.apply_revision(
                    zone, e, observed_seconds=cur + jitter, alpha=0.5
                )
                sent[zone] += 1
            except Exception as exc:  # noqa: BLE001
                send_errors.append(f"z{zone} {type(exc).__name__}: {exc}")
            i += 1
            next_at += interval
            sleep_for = next_at - time.perf_counter()
            if sleep_for > 0:
                time.sleep(sleep_for)
            else:
                next_at = time.perf_counter()

    def prober() -> None:
        while not stop.is_set():
            t0 = time.perf_counter()
            service.board_payload(passenger_id="P-STRESS-01")
            dt = time.perf_counter() - t0
            with lat_lock:
                latencies.append(dt)
            time.sleep(probe_interval_s)  # 真实 UI 定节奏轮询，避免紧密空转饿死生产者

    threads = [threading.Thread(target=push_collector, daemon=True)]
    threads += [threading.Thread(target=producer, args=(z,), daemon=True) for z in (0, 1)]
    threads += [threading.Thread(target=prober, daemon=True) for _ in range(n_probe_threads)]
    for t in threads:
        t.start()
    time.sleep(duration_s)
    stop.set()
    for t in threads:
        t.join(timeout=5)
    service.unsubscribe(push_q)

    latencies.sort()
    push_latencies.sort()
    p95 = _percentile(latencies, 0.95)
    push_p95 = _percentile(push_latencies, 0.95)
    return {
        "duration_s": duration_s,
        "rate_per_zone_target": rate_per_zone,
        "probe_interval_s": probe_interval_s,
        "target": "live" if not own_service else "clone",
        "sent_by_zone": sent,
        "sent_total": sum(sent.values()),
        "actual_rate_per_zone": {z: round(sent[z] / duration_s, 1) for z in sent},
        "send_errors": send_errors[:5],
        "board_samples": len(latencies),
        "board_p50_ms": round(_percentile(latencies, 0.50) * 1000, 3),
        "board_p95_ms": round(p95 * 1000, 3),
        "board_p99_ms": round(_percentile(latencies, 0.99) * 1000, 3),
        "push_samples": len(push_latencies),
        "push_p50_ms": round(_percentile(push_latencies, 0.50) * 1000, 3),
        "push_p95_ms": round(push_p95 * 1000, 3),
        "push_p99_ms": round(_percentile(push_latencies, 0.99) * 1000, 3),
        "p95_limit_ms": P95_LATENCY_LIMIT_S * 1000,
        "board_p95_pass": p95 < P95_LATENCY_LIMIT_S,
        "push_p95_pass": push_p95 < P95_LATENCY_LIMIT_S,
        "p95_pass": p95 < P95_LATENCY_LIMIT_S and push_p95 < P95_LATENCY_LIMIT_S,
    }
