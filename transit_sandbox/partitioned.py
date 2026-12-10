"""跨区分区 + 边界站挪区 + 混批预测，以及与整图单班推断的 parity 核对。

分区沿用旧沙盘的切分线（列 CUT_AFTER_COL 与 CUT_AFTER_COL+1 之间）。
本次接驳核对要求的关键动作是：**把边界站挪到隔壁分区再混批预测**——
把切分线左侧那一整列边界站 ``r-CUT_AFTER_COL`` 改划给相邻的 B 区，
于是跨区段 ``r-2 > r-3`` 的正反两条有向边都由同一个分区（B）持有，
边界处不再出现“一条跨区边两个分区各算一半”的脑分裂。

两种推断路径共用同一个锁死的 :class:`GraphQuantileModel`：

- :class:`WholeGraphPredictor`：整张图、每一趟单独独立推断（对照基准）；
- :class:`MixedBatchPredictor`：请求先混批，两个分区各自准备本批边表，
  路径上的边按属主切成连续段，由分片累计后在协调端合并到站分位数。

数学上二者必须一致；验收阈值 0.2 秒，90 秒步行余量筛出的可出票班次
要求集合完全相同。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .model import dijkstra
from .network import (
    CUT_AFTER_COL,
    ZONE_A,
    ZONE_B,
    Network,
    is_crossing,
)
from .quantiles import GraphQuantileModel, StationQuantile

PRED_PARITY_TOL_S = 0.2
WALK_MARGIN_SECONDS = 90.0


@dataclass(frozen=True)
class PartitionPlan:
    """分区方案；moved_col 列的边界站整体挪入 moved_to_zone。"""

    cut_after_col: int = CUT_AFTER_COL
    moved_col: int | None = CUT_AFTER_COL
    moved_to_zone: int = ZONE_B

    def station_zone(self, station: str) -> int:
        _row, col_text = station.split("-", 1)
        col = int(col_text)
        base = ZONE_A if col <= self.cut_after_col else ZONE_B
        if self.moved_col is not None and col == self.moved_col:
            return self.moved_to_zone
        return base

    def edge_owner(self, edge: tuple[str, str]) -> int:
        """有向边按起点站的（挪区后）分区归属。"""
        return self.station_zone(edge[0])

    def moved_boundary_stations(self, n_rows: int = 12) -> list[str]:
        if self.moved_col is None:
            return []
        return [f"{r}-{self.moved_col}" for r in range(n_rows)]

    def crossing_edges(self, active_edges) -> list[tuple[str, str]]:
        return sorted(e for e in active_edges if is_crossing(e, self.cut_after_col))

    def owner_edges(self, active_edges) -> dict[int, list[tuple[str, str]]]:
        owned: dict[int, list[tuple[str, str]]] = {ZONE_A: [], ZONE_B: []}
        for e in sorted(active_edges):
            owned[self.edge_owner(e)].append(e)
        return owned

    def describe(self) -> dict:
        return {
            "cut_after_col": self.cut_after_col,
            "moved_col": self.moved_col,
            "moved_to_zone": self.moved_to_zone,
            "moved_boundary_stations": self.moved_boundary_stations(),
        }


@dataclass
class ZoneShard:
    """一个分区持有的边分片与分片内的分位数累计。"""

    zone: int
    plan: PartitionPlan
    edges: tuple[tuple[str, str], ...]

    @classmethod
    def build(cls, zone: int, plan: PartitionPlan, active_edges) -> "ZoneShard":
        owned = plan.owner_edges(active_edges)[zone]
        return cls(zone=zone, plan=plan, edges=tuple(owned))

    @property
    def edge_set(self) -> set[tuple[str, str]]:
        return set(self.edges)

    def weight_slice(self, model: GraphQuantileModel) -> dict[tuple[str, str], float]:
        """混批时该分区回传的本批边权重表（秒）。"""
        return {e: model.center_s[e] for e in self.edges}

    def run_contribution(
        self,
        model: GraphQuantileModel,
        run_edges: list[tuple[str, str]],
    ) -> tuple[float, float]:
        """累计一段连续路径边（全部属于本分区）的均值和与方差和。"""
        mu = 0.0
        var = 0.0
        for e in run_edges:
            if self.plan.edge_owner(e) != self.zone:
                raise ValueError(f"边 {e} 不属于分区 {self.zone} 的分片")
            mu += model.center_s[e]
            sd = model.edge_std(e)
            var += sd * sd
        return mu, var


@dataclass(frozen=True)
class TripRequest:
    trip_id: str
    start: str
    end: str
    path: tuple[str, ...] | None = None  # 给定实际行程路径；None 时整图最短路推断


@dataclass
class TripPrediction:
    trip_id: str
    mode: str
    path: tuple[str, ...]
    mean_arrival_s: float
    arrival_q_s: float
    station_q_s: tuple[float, ...]
    route_source: str  # "given-path" / "dijkstra"

    def as_dict(self) -> dict:
        return {
            "trip_id": self.trip_id,
            "mode": self.mode,
            "path": list(self.path),
            "mean_arrival_s": self.mean_arrival_s,
            "arrival_q_s": self.arrival_q_s,
            "station_q_s": list(self.station_q_s),
            "route_source": self.route_source,
        }


class WholeGraphPredictor:
    """对照基准：整张图、每一趟独立推断（单班）。"""

    mode = "whole-graph-single"

    def __init__(
        self,
        model: GraphQuantileModel,
        active_edges: set[tuple[str, str]] | None = None,
    ):
        self.model = model
        self.network: Network = model.network
        self.active_edges = active_edges or set(self.network.directed_edges)

    def predict(self, req: TripRequest) -> TripPrediction:
        if req.path is not None:
            path = tuple(req.path)
            source = "given-path"
        else:
            result = dijkstra(
                self.network,
                self.active_edges,
                self.model.center_s,
                req.start,
                req.end,
            )
            if result is None:
                raise ValueError(f"整图不可达：{req.start} -> {req.end}")
            path, _mean = result
            source = "dijkstra"
        sq: list[StationQuantile] = self.model.station_quantiles(path)
        return TripPrediction(
            trip_id=req.trip_id,
            mode=self.mode,
            path=path,
            mean_arrival_s=sq[-1].mean_arrival_s,
            arrival_q_s=sq[-1].q_arrival_s,
            station_q_s=tuple(x.q_arrival_s for x in sq),
            route_source=source,
        )

    def predict_all(self, reqs: list[TripRequest]) -> list[TripPrediction]:
        return [self.predict(r) for r in reqs]


class MixedBatchPredictor:
    """边界站挪区后的两分区混批推断。"""

    mode = "partitioned-mixed-batch"

    def __init__(
        self,
        model: GraphQuantileModel,
        plan: PartitionPlan | None = None,
        batch_size: int = 8,
        active_edges: set[tuple[str, str]] | None = None,
    ):
        self.model = model
        self.network = model.network
        self.plan = plan or PartitionPlan()
        self.batch_size = max(1, int(batch_size))
        self.active_edges = active_edges or set(self.network.directed_edges)
        owned = self.plan.owner_edges(self.active_edges)
        self.shards: dict[int, ZoneShard] = {
            zone: ZoneShard(zone, self.plan, tuple(sorted(owned[zone])))
            for zone in (ZONE_A, ZONE_B)
        }
        # 分片必须不重不漏覆盖全部在用边
        all_shard_edges = [e for shard in self.shards.values() for e in shard.edges]
        assert len(all_shard_edges) == len(set(all_shard_edges)) == len(self.active_edges)

    def predict_all(self, reqs: list[TripRequest]) -> list[TripPrediction]:
        out: list[TripPrediction] = []
        for lo in range(0, len(reqs), self.batch_size):
            batch = reqs[lo:lo + self.batch_size]
            # 混批：两个分区各自回传本批边表，协调端合并成一张批权重表
            batch_table: dict[tuple[str, str], float] = {}
            for shard in self.shards.values():
                batch_table.update(shard.weight_slice(self.model))
            for req in batch:
                out.append(self._predict_one(req, batch_table))
        return out

    def _predict_one(
        self,
        req: TripRequest,
        batch_table: dict[tuple[str, str], float],
    ) -> TripPrediction:
        if req.path is not None:
            path = tuple(req.path)
            source = "given-path"
        else:
            result = dijkstra(
                self.network,
                self.active_edges,
                batch_table,
                req.start,
                req.end,
            )
            if result is None:
                raise ValueError(f"混批分区图不可达：{req.start} -> {req.end}")
            path, _mean = result
            source = "dijkstra"

        # 按边属主把路径切成连续段，各分区在自己分片内累计 (μ,σ²)，
        # 协调端按“段”合并；各站分位仍沿路径全局累计给出。
        station_q: list[float] = []
        mu_global = 0.0
        var_global = 0.0
        j = 0
        while j < len(path) - 1:
            edge = (path[j], path[j + 1])
            zone = self.plan.edge_owner(edge)
            k = j
            run_edges: list[tuple[str, str]] = []
            while k < len(path) - 1 and self.plan.edge_owner((path[k], path[k + 1])) == zone:
                run_edges.append((path[k], path[k + 1]))
                k += 1
            run_mu, run_var = self.shards[zone].run_contribution(self.model, run_edges)
            # 段内逐站全局累计（与整图同一套累加操作）；每条边恰好产出一个到站分位
            for e in run_edges:
                mu_global += self.model.center_s[e]
                sd = self.model.edge_std(e)
                var_global += sd * sd
                station_q.append(mu_global + self.model.z * math.sqrt(max(0.0, var_global)))
            # 段合并值与逐边累计一致；保留 run 合计供审计
            assert abs(run_mu - sum(self.model.center_s[e] for e in run_edges)) < 1e-9
            assert abs(run_var - sum(self.model.edge_std(e) ** 2 for e in run_edges)) < 1e-9
            j = k
        station_q = [0.0, *station_q]  # 起点为 t=0
        return TripPrediction(
            trip_id=req.trip_id,
            mode=self.mode,
            path=path,
            mean_arrival_s=mu_global,
            arrival_q_s=station_q[-1],
            station_q_s=tuple(station_q),
            route_source=source,
        )


def issuable_ids(
    q_by_trip: dict[str, float],
    departures: dict[str, float],
    walk_s: float = WALK_MARGIN_SECONDS,
) -> list[str]:
    """按 q 到站 + 步行余量 ≤ 接驳车实际发车 筛可出票班次（保持输入顺序）。"""
    return [
        tid
        for tid, dep in departures.items()
        if q_by_trip[tid] + walk_s <= dep
    ]


def parity_report(
    model: GraphQuantileModel,
    requests: list[TripRequest],
    departures: dict[str, float],
    plan: PartitionPlan | None = None,
    batch_size: int = 8,
    tol_s: float = PRED_PARITY_TOL_S,
) -> dict:
    """跑两种推断并给出偏差、路径一致性与可出票集合对照。"""
    plan = plan or PartitionPlan()
    whole = WholeGraphPredictor(model).predict_all(requests)
    mixed = MixedBatchPredictor(model, plan=plan, batch_size=batch_size).predict_all(requests)
    w_by_id = {p.trip_id: p for p in whole}
    m_by_id = {p.trip_id: p for p in mixed}
    diffs: list[float] = []
    path_mismatch: list[str] = []
    station_diffs: list[float] = []
    for req in requests:
        wp, mp = w_by_id[req.trip_id], m_by_id[req.trip_id]
        diffs.append(abs(wp.arrival_q_s - mp.arrival_q_s))
        if wp.path != mp.path:
            path_mismatch.append(req.trip_id)
        for a, b in zip(wp.station_q_s, mp.station_q_s):
            station_diffs.append(abs(a - b))
    q_whole = {tid: w_by_id[tid].arrival_q_s for tid in departures}
    q_mixed = {tid: m_by_id[tid].arrival_q_s for tid in departures}
    set_whole = issuable_ids(q_whole, departures)
    set_mixed = issuable_ids(q_mixed, departures)
    return {
        "plan": plan.describe(),
        "n_requests": len(requests),
        "worst_q_diff_s": max(diffs, default=0.0),
        "worst_station_q_diff_s": max(station_diffs, default=0.0),
        "tol_s": tol_s,
        "pred_parity_ok": max(diffs, default=0.0) <= tol_s and not path_mismatch,
        "path_mismatch": path_mismatch,
        "issuable_whole": set_whole,
        "issuable_mixed": set_mixed,
        "issuable_set_match": set_whole == set_mixed,
        "n_issuable_whole": len(set_whole),
        "n_issuable_mixed": len(set_mixed),
        "q_whole": q_whole,
        "q_mixed": q_mixed,
    }
