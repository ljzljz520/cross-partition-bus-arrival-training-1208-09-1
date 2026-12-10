"""参数模型与预测算法。

数学定义对单进程/双进程完全一致：每条有向边一个标量参数（行驶时间，分钟），
每轮更新为确定性 EMA，观测值按 (trip_id, 边序) 固定排序后求算术平均，
因此无论在哪个进程里计算，结果逐位相同。
"""

from __future__ import annotations

import heapq
import random

ENGINE_SEED = 20261210
LEARNING_RATE = 0.5
INIT_LOW = 2.0
INIT_HIGH = 4.0
DETOUR_PENALTY = 6.0  # 盲站绕行惩罚（分钟），断线后无邻边时使用


def init_parameters(edges: list[tuple[str, str]], seed: int = ENGINE_SEED) -> dict[tuple[str, str], float]:
    """锁死初值：边按 id 排序后用固定种子依次取数。"""
    rng = random.Random(seed)
    return {e: INIT_LOW + rng.random() * (INIT_HIGH - INIT_LOW) for e in sorted(edges)}


def edge_batch_mean(observations: list[float]) -> float:
    """观测值已按固定顺序存放，直接算术平均。"""
    if not observations:
        raise ValueError("empty observations")
    total = 0.0
    for v in observations:
        total += v
    return total / len(observations)


def update_edge(theta: float, batch_mean: float, lr: float = LEARNING_RATE) -> float:
    return (1.0 - lr) * theta + lr * batch_mean


def dijkstra(
    network,
    active_edges: set[tuple[str, str]],
    weights: dict[tuple[str, str], float],
    start: str,
    end: str,
) -> tuple[list[str], float] | None:
    if start == end:
        return [start], 0.0
    dist = {start: 0.0}
    prev: dict[str, str] = {}
    heap = [(0.0, start)]
    while heap:
        d, u = heapq.heappop(heap)
        if d != dist.get(u):
            continue
        if u == end:
            break
        for v in network.neighbors(u, active_edges):
            w = weights[(u, v)]
            nd = d + w
            if nd < dist.get(v, float("inf")):
                dist[v] = nd
                prev[v] = u
                heapq.heappush(heap, (nd, v))
    if end not in dist:
        return None
    path = [end]
    while path[-1] != start:
        path.append(prev[path[-1]])
    path.reverse()
    return path, dist[end]


def path_edges(path: list[str]) -> list[tuple[str, str]]:
    return list(zip(path, path[1:]))
