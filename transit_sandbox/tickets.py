"""接驳车票台账：出票 / 改签 / 核销与一票到底的不变量。

底线（并发刷新分区预测时也不允许破坏）：

1. 同一个乘客在同一趟行程（``(passenger_id, itinerary_id)``）手里，
   任意时刻最多只有一张 ``VALID`` 票；重复出票抛 ``TicketConflictError``。
2. 改签 = 在同一行程下把旧票彻底置为 ``VOIDED``（reason=changed），
   同时开出一张新的 ``VALID`` 票并以 ``change_of`` 串链。
3. ``VOIDED`` 旧票永远不能再核销：``redeem`` 抛 ``TicketVoidedError``，
   且不产生任何核销记录；``REDEEMED`` 票重复核销抛 ``TicketStateError``。

所有状态变更在同一把可重入锁内完成，可被两个分区的修订线程与
乘客界面请求并发调用。
"""

from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass, field

VALID = "VALID"
VOIDED = "VOIDED"
REDEEMED = "REDEEMED"

STATUS_LABELS = {
    VALID: "有效",
    VOIDED: "已作废（改签旧票）",
    REDEEMED: "已核销",
}


class TicketError(RuntimeError):
    """车票操作基类错误。"""


class TicketConflictError(TicketError):
    """同一乘客同一行程已有有效票。"""


class TicketStateError(TicketError):
    """车票当前状态不允许该操作（如重复核销、改签已核销票）。"""


class TicketVoidedError(TicketStateError):
    """旧票已因改签作废，不能再核销。"""


class TicketNotFoundError(TicketError):
    """票号不存在。"""


@dataclass
class Ticket:
    ticket_id: str
    passenger_id: str
    itinerary_id: str
    connection_id: str | None
    shuttle_id: str
    status: str
    q_arrival_s: float
    departure_s: float
    walk_s: float
    issued_seq: int
    issued_at_ms: float
    source_tape: str | None = None
    change_of: str | None = None
    voided_at_ms: float | None = None
    void_reason: str | None = None
    redeemed_at_ms: float | None = None

    def as_dict(self) -> dict:
        d = asdict(self)
        d["status_label"] = STATUS_LABELS.get(self.status, self.status)
        return d


@dataclass
class LedgerEvent:
    seq: int
    at_ms: float
    kind: str
    ticket_id: str
    passenger_id: str
    itinerary_id: str
    detail: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


class TicketLedger:
    def __init__(self, clock=time.perf_counter):
        self._lock = threading.RLock()
        self._clock = clock
        self._tickets: dict[str, Ticket] = {}
        # (乘客, 行程) -> 当前有效票 id；终态票不在索引中
        self._valid_index: dict[tuple[str, str], str] = {}
        self._events: list[LedgerEvent] = []
        self._issue_seq = 0
        self._event_seq = 0

    # ------------------------------------------------------------------ #
    def _now_ms(self) -> float:
        return self._clock() * 1000.0

    def _log(self, kind: str, ticket: Ticket, detail: str = "") -> LedgerEvent:
        self._event_seq += 1
        ev = LedgerEvent(
            seq=self._event_seq,
            at_ms=self._now_ms(),
            kind=kind,
            ticket_id=ticket.ticket_id,
            passenger_id=ticket.passenger_id,
            itinerary_id=ticket.itinerary_id,
            detail=detail,
        )
        self._events.append(ev)
        return ev

    def issue(
        self,
        *,
        passenger_id: str,
        itinerary_id: str,
        shuttle_id: str,
        q_arrival_s: float,
        departure_s: float,
        walk_s: float,
        connection_id: str | None = None,
        source_tape: str | None = None,
    ) -> Ticket:
        with self._lock:
            key = (passenger_id, itinerary_id)
            existing_id = self._valid_index.get(key)
            if existing_id is not None:
                existing = self._tickets[existing_id]
                raise TicketConflictError(
                    f"乘客 {passenger_id} 在行程 {itinerary_id} 已有有效票 "
                    f"{existing_id}（班次 {existing.shuttle_id}），同一行程最多一张有效票"
                )
            self._issue_seq += 1
            ticket = Ticket(
                ticket_id=f"TKT-{self._issue_seq:06d}",
                passenger_id=passenger_id,
                itinerary_id=itinerary_id,
                connection_id=connection_id,
                shuttle_id=shuttle_id,
                status=VALID,
                q_arrival_s=q_arrival_s,
                departure_s=departure_s,
                walk_s=walk_s,
                issued_seq=self._issue_seq,
                issued_at_ms=self._now_ms(),
                source_tape=source_tape,
            )
            self._tickets[ticket.ticket_id] = ticket
            self._valid_index[key] = ticket.ticket_id
            self._log("ISSUE", ticket, f"shuttle={shuttle_id} q95={q_arrival_s:.1f}s")
            return ticket

    def change(
        self,
        old_ticket_id: str,
        new_shuttle_id: str,
        *,
        q_arrival_s: float,
        departure_s: float,
        walk_s: float,
    ) -> Ticket:
        """改签：旧票立即彻底作废，开出新票。"""
        with self._lock:
            old = self.get(old_ticket_id)
            if old.status != VALID:
                raise TicketStateError(
                    f"票 {old_ticket_id} 当前状态 {STATUS_LABELS[old.status]}，不能改签"
                )
            key = (old.passenger_id, old.itinerary_id)
            old.status = VOIDED
            old.voided_at_ms = self._now_ms()
            old.void_reason = "changed"
            if self._valid_index.get(key) == old.ticket_id:
                self._valid_index.pop(key)
            self._log("VOID", old, f"改签至 {new_shuttle_id}，旧票彻底作废")

            self._issue_seq += 1
            new = Ticket(
                ticket_id=f"TKT-{self._issue_seq:06d}",
                passenger_id=old.passenger_id,
                itinerary_id=old.itinerary_id,
                connection_id=old.connection_id,
                shuttle_id=new_shuttle_id,
                status=VALID,
                q_arrival_s=q_arrival_s,
                departure_s=departure_s,
                walk_s=walk_s,
                issued_seq=self._issue_seq,
                issued_at_ms=self._now_ms(),
                source_tape=old.source_tape,
                change_of=old.ticket_id,
            )
            self._tickets[new.ticket_id] = new
            self._valid_index[key] = new.ticket_id
            self._log("CHANGE", new, f"由 {old.ticket_id} 改签而来")
            return new

    def redeem(self, ticket_id: str) -> Ticket:
        """核销：只有 VALID 票可核销；作废旧票一律拒绝。"""
        with self._lock:
            ticket = self.get(ticket_id)
            if ticket.status == VOIDED:
                raise TicketVoidedError(
                    f"票 {ticket_id} 已因改签作废（{ticket.void_reason}），不能再核销"
                )
            if ticket.status == REDEEMED:
                raise TicketStateError(f"票 {ticket_id} 已核销，不能重复核销")
            ticket.status = REDEEMED
            ticket.redeemed_at_ms = self._now_ms()
            key = (ticket.passenger_id, ticket.itinerary_id)
            if self._valid_index.get(key) == ticket.ticket_id:
                self._valid_index.pop(key)
            self._log("REDEEM", ticket, "核销成功")
            return ticket

    # ------------------------------------------------------------------ #
    def get(self, ticket_id: str) -> Ticket:
        try:
            return self._tickets[ticket_id]
        except KeyError:
            raise TicketNotFoundError(f"票号不存在：{ticket_id}") from None

    def valid_ticket(self, passenger_id: str, itinerary_id: str) -> Ticket | None:
        with self._lock:
            tid = self._valid_index.get((passenger_id, itinerary_id))
            return self._tickets[tid] if tid else None

    def for_passenger(self, passenger_id: str) -> list[Ticket]:
        with self._lock:
            return [t for t in self._tickets.values() if t.passenger_id == passenger_id]

    def all_tickets(self) -> list[Ticket]:
        with self._lock:
            return list(self._tickets.values())

    def events(self) -> list[LedgerEvent]:
        with self._lock:
            return list(self._events)

    def invariant_violations(self) -> list[str]:
        """扫描全台账，返回破坏“同一行程最多一张有效票”的描述列表。"""
        violations: list[str] = []
        with self._lock:
            counts: dict[tuple[str, str], int] = {}
            for t in self._tickets.values():
                if t.status == VALID:
                    counts[(t.passenger_id, t.itinerary_id)] = (
                        counts.get((t.passenger_id, t.itinerary_id), 0) + 1
                    )
            for key, n in counts.items():
                if n > 1:
                    violations.append(f"{key} 有 {n} 张有效票")
            # 索引与票状态必须一致
            for key, tid in self._valid_index.items():
                t = self._tickets[tid]
                if t.status != VALID:
                    violations.append(f"索引 {key} 指向非有效票 {tid}")
            for t in self._tickets.values():
                if t.status == VOIDED and t.void_reason == "changed" and not any(
                    x.change_of == t.ticket_id and x.status == VALID
                    for x in self._tickets.values()
                ):
                    # 改签作废的旧票应当有一张替代新票（若新票随后被核销则属正常）
                    if not any(x.change_of == t.ticket_id for x in self._tickets.values()):
                        violations.append(f"作废旧票 {t.ticket_id} 缺少改签新票链")
        return violations
