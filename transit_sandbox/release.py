"""接驳放行服务：图分位数 → 放行窗口 → 出票/改签/核销。

放行判据（90 秒步行余量）：

    Q_q(该趟跨区行程到换乘站) + WALK_SECONDS <= 接驳车实际发车时刻

满足才允许为该连接出票；修订（两个分区异步回传的边估计）到达后
立即重算全部连接的放行结果，单调递增 board_version，并向乘客界面
订阅者推送最新看板。车票台账自身保证一票不变量。
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import asdict, dataclass

from .partitioned import PartitionPlan, WALK_MARGIN_SECONDS
from .quantiles import DEFAULT_QUANTILE, GraphQuantileModel
from .tapes import SealedTape
from .tickets import Ticket, TicketLedger, TicketError


class ReleaseBlockedError(TicketError):
    """放行窗口不满足步行余量，不能出票/改签。"""

    def __init__(self, decision: "ReleaseDecision"):
        self.decision = decision
        super().__init__(
            f"连接 {decision.connection_id} 不予放行：Q{decision.quantile:.2f} 到站 "
            f"{decision.q_arrival_s:.1f}s + 步行 {decision.walk_s:.0f}s > 发车 "
            f"{decision.departure_s:.1f}s（缺口 {-decision.slack_s:.1f}s）"
        )


@dataclass(frozen=True)
class Connection:
    connection_id: str
    trip_id: str
    path: tuple[str, ...]
    transfer_station: str
    shuttle_id: str
    departure_s: float
    tape_id: str | None = None

    @classmethod
    def from_tape(cls, tape: SealedTape) -> "Connection":
        return cls(
            connection_id=tape.tape_id,
            trip_id=f"FEEDER-{tape.tape_id}",
            path=tape.path,
            transfer_station=tape.transfer_station,
            shuttle_id=tape.shuttle_id,
            departure_s=tape.departure_s,
            tape_id=tape.tape_id,
        )


@dataclass
class ReleaseDecision:
    connection_id: str
    release: bool
    q_arrival_s: float
    mean_arrival_s: float
    quantile: float
    walk_s: float
    departure_s: float
    slack_s: float
    version: int
    generated_perf_s: float

    def as_dict(self) -> dict:
        return asdict(self)


class ReleaseService:
    """线程安全的放行内核；HTTP 层与验收脚本共用它。"""

    def __init__(
        self,
        model: GraphQuantileModel,
        plan: PartitionPlan | None = None,
        walk_s: float = WALK_MARGIN_SECONDS,
        quantile: float = DEFAULT_QUANTILE,
        clock=time.perf_counter,
    ):
        self.model = model
        self.plan = plan or PartitionPlan()
        self.walk_s = walk_s
        self.quantile = quantile if model.quantile == quantile else model.quantile
        self._clock = clock
        self.ledger = TicketLedger(clock=clock)
        self._connections: dict[str, Connection] = {}
        self._decisions: dict[str, ReleaseDecision] = {}
        self._lock = threading.RLock()
        self._version = 0
        self._zone_revisions: dict[int, int] = {0: 0, 1: 0}
        self._subscribers: list[queue.Queue] = []

    # ------------------------------------------------------------------ #
    # 连接登记与放行计算
    # ------------------------------------------------------------------ #
    def register_connection(self, conn: Connection) -> None:
        with self._lock:
            self._connections[conn.connection_id] = conn

    def register_tape(self, tape: SealedTape) -> Connection:
        conn = Connection.from_tape(tape)
        self.register_connection(conn)
        return conn

    def _compute_locked(self, conn: Connection, version: int) -> ReleaseDecision:
        sq = self.model.station_quantiles(conn.path, self.quantile)
        end = sq[-1]
        slack = conn.departure_s - (end.q_arrival_s + self.walk_s)
        return ReleaseDecision(
            connection_id=conn.connection_id,
            release=slack >= 0.0,
            q_arrival_s=end.q_arrival_s,
            mean_arrival_s=end.mean_arrival_s,
            quantile=self.quantile,
            walk_s=self.walk_s,
            departure_s=conn.departure_s,
            slack_s=slack,
            version=version,
            generated_perf_s=self._clock(),
        )

    def recompute_all_locked(self) -> dict[str, ReleaseDecision]:
        self._decisions = {
            cid: self._compute_locked(conn, self._version)
            for cid, conn in sorted(self._connections.items())
        }
        return self._decisions

    def evaluate(self, connection_id: str) -> ReleaseDecision:
        with self._lock:
            if connection_id not in self._connections:
                raise KeyError(f"未登记连接：{connection_id}")
            self.recompute_all_locked()
            return self._decisions[connection_id]

    def decisions(self) -> dict[str, ReleaseDecision]:
        with self._lock:
            self.recompute_all_locked()
            return dict(self._decisions)

    # ------------------------------------------------------------------ #
    # 分区修订摄入
    # ------------------------------------------------------------------ #
    def _decision_brief_locked(self, d: ReleaseDecision) -> dict:
        conn = self._connections.get(d.connection_id)
        return {
            "connection_id": d.connection_id,
            "release": d.release,
            "q_arrival_s": round(d.q_arrival_s, 3),
            "slack_s": round(d.slack_s, 3),
            "departure_s": d.departure_s,
            "shuttle_id": conn.shuttle_id if conn is not None else None,
            "transfer_station": conn.transfer_station if conn is not None else None,
            "tape_id": conn.tape_id if conn is not None else None,
        }

    def _decision_full_locked(self, d: ReleaseDecision) -> dict:
        view = d.as_dict()
        conn = self._connections.get(d.connection_id)
        if conn is not None:
            view.update({
                "trip_id": conn.trip_id,
                "shuttle_id": conn.shuttle_id,
                "transfer_station": conn.transfer_station,
                "tape_id": conn.tape_id,
                "path": list(conn.path),
            })
        return view

    def _board_event_locked(self, kind: str = "board") -> dict:
        return {
            "type": kind,
            "version": self._version,
            "perf_ts": self._clock(),
            "wall_ts": time.time(),
            "walk_s": self.walk_s,
            "quantile": self.quantile,
            "zone_revisions": dict(self._zone_revisions),
            "decisions": [
                self._decision_brief_locked(d)
                for d in sorted(self._decisions.values(), key=lambda x: x.connection_id)
            ],
        }

    def _publish_locked(self, event: dict) -> None:
        dead: list[queue.Queue] = []
        for q in self._subscribers:
            try:
                q.put_nowait(event)
            except queue.Full:  # 理论上无界队列不会满；保守剔除慢消费者
                dead.append(q)
        for q in dead:
            self._subscribers.remove(q)

    def apply_revision(
        self,
        zone: int,
        edge: tuple[str, str],
        *,
        revised_seconds: float | None = None,
        observed_seconds: float | None = None,
        alpha: float = 0.5,
    ) -> dict:
        """摄入一条分区修订并立即重算/推送。"""
        with self._lock:
            if revised_seconds is not None:
                self.model.set_edge_estimate(edge, revised_seconds)
            elif observed_seconds is not None:
                self.model.revise_ema(edge, observed_seconds, alpha)
            else:
                raise ValueError("修订必须提供 revised_seconds 或 observed_seconds")
            self._version += 1
            self._zone_revisions[zone] = self._zone_revisions.get(zone, 0) + 1
            self.recompute_all_locked()
            event = self._board_event_locked()
            self._publish_locked(event)
            return event

    def apply_revision_batch(self, revisions: list[dict], *, source: str = "") -> dict:
        """一批分区修订一次生效（封存带重放按整条行程批量回传）。"""
        with self._lock:
            zones_touched: set[int] = set()
            for rev in revisions:
                edge = rev["edge"]
                zone = int(rev.get("zone", self.plan.edge_owner(edge)))
                if "revised_seconds" in rev and rev["revised_seconds"] is not None:
                    self.model.set_edge_estimate(edge, float(rev["revised_seconds"]))
                else:
                    self.model.revise_ema(
                        edge,
                        float(rev["observed_seconds"]),
                        float(rev.get("alpha", 0.5)),
                    )
                self._zone_revisions[zone] = self._zone_revisions.get(zone, 0) + 1
                zones_touched.add(zone)
            self._version += 1
            self.recompute_all_locked()
            event = self._board_event_locked(kind="tape-board" if source else "board")
            event["source"] = source
            event["zones_touched"] = sorted(zones_touched)
            self._publish_locked(event)
            return event

    def ingest_tape(self, tape: SealedTape) -> dict:
        """重放封存行车带：逐段实测时间作为各属主分区的修订权重回传。"""
        revisions = []
        for a, b in zip(tape.path, tape.path[1:]):
            e = (a, b)
            revisions.append(
                {
                    "zone": self.plan.edge_owner(e),
                    "edge": e,
                    "revised_seconds": tape.sealed_edge_times_s[e],
                }
            )
        return self.apply_revision_batch(revisions, source=tape.tape_id)

    # ------------------------------------------------------------------ #
    # 乘客界面看板 / 推送订阅
    # ------------------------------------------------------------------ #
    def board_payload(self, passenger_id: str | None = None) -> dict:
        with self._lock:
            self.recompute_all_locked()
            payload = {
                "type": "board",
                "version": self._version,
                "walk_s": self.walk_s,
                "quantile": self.quantile,
                "zone_revisions": dict(self._zone_revisions),
                "server_perf_s": self._clock(),
                "decisions": [self._decision_full_locked(d)
                              for d in sorted(self._decisions.values(),
                                              key=lambda x: x.connection_id)],
            }
            if passenger_id is not None:
                payload["passenger_id"] = passenger_id
                payload["tickets"] = [t.as_dict() for t in self.ledger.for_passenger(passenger_id)]
            return payload

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=0)
        with self._lock:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    # ------------------------------------------------------------------ #
    # 票务实操（放行结果作为出票前置条件）
    # ------------------------------------------------------------------ #
    def issue_for_connection(
        self,
        passenger_id: str,
        itinerary_id: str,
        connection_id: str,
    ) -> Ticket:
        with self._lock:
            conn = self._connections.get(connection_id)
            if conn is None:
                raise KeyError(f"未登记连接：{connection_id}")
            decision = self.evaluate(connection_id)
            if not decision.release:
                raise ReleaseBlockedError(decision)
            return self.ledger.issue(
                passenger_id=passenger_id,
                itinerary_id=itinerary_id,
                shuttle_id=conn.shuttle_id,
                q_arrival_s=decision.q_arrival_s,
                departure_s=decision.departure_s,
                walk_s=self.walk_s,
                connection_id=connection_id,
                source_tape=conn.tape_id,
            )

    def change_ticket(
        self,
        ticket_id: str,
        new_shuttle_id: str,
        new_departure_s: float,
    ) -> Ticket:
        """改签：新班次同样必须满足 90 秒步行余量，随后旧票作废、新票生效。"""
        with self._lock:
            old = self.ledger.get(ticket_id)
            conn = self._connections.get(old.connection_id or "") if old.connection_id else None
            if conn is not None:
                q_now = self.model.arrival_quantile(conn.path, self.quantile)
                mean_now = self.model.arrival_mean_s(conn.path)
            else:
                q_now = old.q_arrival_s
                mean_now = old.q_arrival_s
            if q_now + self.walk_s > new_departure_s:
                raise ReleaseBlockedError(
                    ReleaseDecision(
                        connection_id=old.connection_id or "unknown",
                        release=False,
                        q_arrival_s=q_now,
                        mean_arrival_s=mean_now,
                        quantile=self.quantile,
                        walk_s=self.walk_s,
                        departure_s=float(new_departure_s),
                        slack_s=new_departure_s - (q_now + self.walk_s),
                        version=self._version,
                        generated_perf_s=self._clock(),
                    )
                )
            return self.ledger.change(
                ticket_id,
                new_shuttle_id,
                q_arrival_s=q_now,
                departure_s=float(new_departure_s),
                walk_s=self.walk_s,
            )

    def redeem_ticket(self, ticket_id: str) -> Ticket:
        return self.ledger.redeem(ticket_id)
