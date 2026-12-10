"""独立参考试验：不依赖引擎实现的盲站趋势对照。

参考实现独立编写（自带最短路），输入是数据生成时的真值段时间而非引擎参数，
用于核对断线后盲站预测是否按预期变化，而不是毫无反应或走偏。
"""

from __future__ import annotations

import heapq

from .model import DETOUR_PENALTY
from .network import Network
from .versioning import AdjacencySnapshot
from .dataset import Dataset


def _shortest_path(
    network: Network,
    active: set[tuple[str, str]],
    weights: dict[tuple[str, str], float],
    start: str,
    end: str,
):
    dist = {start: 0.0}
    heap = [(0.0, start)]
    seen = set()
    while heap:
        d, u = heapq.heappop(heap)
        if u in seen:
            continue
        seen.add(u)
        if u == end:
            return d
        for v in network.neighbors(u, active):
            nd = d + weights[(u, v)]
            if nd < dist.get(v, float("inf")):
                dist[v] = nd
                heapq.heappush(heap, (nd, v))
    return None


def _nearest_active_neighbor(network: Network, station: str, active: set[tuple[str, str]]):
    """盲站（无任何在用出边）在原线位上最近的仍在用站点。"""
    for lid in network.station_lines.get(station, []):
        seq = network.lines[lid].stations
        i = seq.index(station)
        for step in (1, -1):
            j = i + step
            while 0 <= j < len(seq):
                cand = seq[j]
                if network.neighbors(cand, active):
                    return cand
                j += step
    return None


def reference_eta(
    dataset: Dataset,
    snapshot: AdjacencySnapshot,
    start: str,
    end: str,
) -> dict:
    """用真值权重独立计算 ETA；盲站不可达时按最近在用邻站绕行 + 惩罚给出参考。"""
    network = dataset.network
    active = set(snapshot.active_edges)
    weights = dataset.ground_truth

    blind = not any((start, v) in active for v in network.neighbors(start, active))
    if blind:
        via = _nearest_active_neighbor(network, start, active)
        if via is None:
            return {"reachable": False, "minutes": None, "kind": "isolated"}
        d = _shortest_path(network, active, weights, via, end)
        if d is None:
            return {"reachable": False, "minutes": None, "kind": "isolated"}
        return {
            "reachable": True,
            "minutes": d + DETOUR_PENALTY,
            "kind": "detour",
            "via": via,
        }

    d = _shortest_path(network, active, weights, start, end)
    if d is None:
        return {"reachable": False, "minutes": None, "kind": "unreachable"}
    return {"reachable": True, "minutes": d, "kind": "path"}


def trend_table(
    dataset: Dataset,
    before: AdjacencySnapshot,
    after: AdjacencySnapshot,
    pairs: list[tuple[str, str]],
) -> list[dict]:
    rows = []
    for start, end in pairs:
        b = reference_eta(dataset, before, start, end)
        a = reference_eta(dataset, after, start, end)
        rows.append({
            "start": start,
            "end": end,
            "before": b,
            "after": a,
            "delta": None if (b["minutes"] is None or a["minutes"] is None)
            else a["minutes"] - b["minutes"],
        })
    return rows


def sign_agreement(engine_deltas: list[float], ref_deltas: list[float]) -> float:
    """变化方向一致率：引擎与参考对盲站变化趋势的吻合程度。"""
    assert len(engine_deltas) == len(ref_deltas)
    if not engine_deltas:
        return 0.0
    hits = sum(
        1 for x, y in zip(engine_deltas, ref_deltas)
        if (x > 0 and y > 0) or (x < 0 and y < 0) or (x == 0 and y == 0)
    )
    return hits / len(engine_deltas)


def rank_correlation(a: list[float], b: list[float]) -> float:
    """Spearman 秩相关，检查趋势是否走偏（变化幅度排序一致）。"""
    n = len(a)
    if n < 2:
        return 1.0

    def ranks(xs):
        order = sorted(range(n), key=lambda i: xs[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and xs[order[j + 1]] == xs[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    ra, rb = ranks(a), ranks(b)
    d2 = sum((x - y) ** 2 for x, y in zip(ra, rb))
    return 1 - 6 * d2 / (n * (n * n - 1))
