"""训练引擎：单进程与双进程两种跑法，数学路径完全相同。

确定性保证（误差 ≤ 0.05 分钟的根基）：
- 初值由固定种子锁死（model.init_parameters）；
- 每条边的观测值按 (trip_id, 边序) 固定排序，算术平均与 EMA 都是关联运算；
- 双进程只按分区把边切给两个 worker，worker 返回的新值由协调端按
  全局边 id 排序顺序写回，不改变任何一次浮点运算的操作数与顺序，
  因此与单进程逐位一致。
"""

from __future__ import annotations

import multiprocessing as mp
import time
from dataclasses import dataclass

from .model import (
    LEARNING_RATE,
    init_parameters,
    edge_batch_mean,
    update_edge,
    dijkstra,
    path_edges,
    DETOUR_PENALTY,
)
from .network import Network
from .versioning import VersionManager
from .dataset import Dataset, build_dataset


def compute_zone_updates(
    edges: list[tuple[str, str]],
    parameters: dict[tuple[str, str], float],
    observations: dict[tuple[str, str], list[float]],
    lr: float = LEARNING_RATE,
) -> dict[tuple[str, str], float]:
    """纯函数：给定一组边，返回这一轮的新参数。单/双进程都调用它。"""
    out: dict[tuple[str, str], float] = {}
    for e in sorted(edges):
        obs = observations.get(e)
        if not obs:
            out[e] = parameters[e]  # 本轮无样本的边保持不变（盲段）
            continue
        out[e] = update_edge(parameters[e], edge_batch_mean(obs), lr)
    return out


def _worker(conn, zone: int, payload: dict) -> None:
    edges = payload["edges"]
    params = payload["parameters"]
    obs = payload["observations"]
    result = compute_zone_updates(edges, params, obs)
    conn.send((zone, result))
    conn.close()


@dataclass
class RoundReport:
    round_index: int
    mode: str
    elapsed: float
    snapshot_version: int
    handover_delivered: dict[tuple[str, str], float]
    n_updated: int


class TrainingEngine:
    def __init__(self, dataset: Dataset | None = None, n_workers: int = 1):
        self.dataset = dataset or build_dataset()
        self.network: Network = self.dataset.network
        self.versions = VersionManager.boot(self.network)
        self.parameters: dict[tuple[str, str], float] = init_parameters(
            self.dataset.network.directed_edges
        )
        self.n_workers = n_workers
        self.ctx = mp.get_context("fork")
        self.round_index = 0
        self.history: list[RoundReport] = []
        # 每条边最后一次被更新时使用的快照版本（训练/预测同源审计）
        self.edge_train_version: dict[tuple[str, str], int] = {
            e: 0 for e in self.network.directed_edges
        }

    # ------------------------------------------------------------------ #
    # 分区切换 / 断线
    # ------------------------------------------------------------------ #
    def request_switch(
        self, cut_after_col: int | None = None, cut_lines: set[str] | frozenset | None = None
    ) -> int:
        return self.versions.request_switch(cut_after_col, cut_lines)

    def predict(self, start: str, end: str):
        snap = self.versions.current
        # 预测前先做训练/预测同源审计
        self.versions.require_consistent(start, list(snap.adjacency.get(start, ())))
        result = dijkstra(self.network, set(snap.active_edges), self.parameters, start, end)
        if result is None:
            detour = self._blind_detour(start, end, snap)
            base = {
                "start": start,
                "end": end,
                "snapshot_version": snap.version,
            }
            if detour is None:
                return {**base, "reachable": False, "minutes": None, "kind": "isolated"}
            via, d = detour
            return {
                **base,
                "reachable": True,
                "kind": "detour",
                "via": via,
                "predicted_minutes": d + DETOUR_PENALTY,
                "detour_penalty_minutes": DETOUR_PENALTY,
                "actual_minutes": None,
                "abs_error_minutes": None,
            }
        path, eta = result
        pedges = path_edges(path)
        snap.check_path_version(pedges)
        actual = self.dataset.actual_eta(start, end)
        return {
            "reachable": True,
            "kind": "path",
            "start": start,
            "end": end,
            "path": path,
            "predicted_minutes": eta,
            "actual_minutes": actual,
            "abs_error_minutes": None if actual is None else abs(eta - actual),
            "snapshot_version": snap.version,
            "edge_versions": {f"{u}>{v}": self.edge_train_version[(u, v)] for u, v in pedges},
        }

    def _blind_detour(self, start: str, end: str, snap):
        """盲站：沿原线位找到最近的在用站点，再从那里走最短路。"""
        active = set(snap.active_edges)
        if not self.network.neighbors(start, active):
            for lid in self.network.station_lines.get(start, []):
                seq = self.network.lines[lid].stations
                i = seq.index(start)
                for step in (1, -1):
                    j = i + step
                    while 0 <= j < len(seq):
                        cand = seq[j]
                        if self.network.neighbors(cand, active):
                            sub = dijkstra(self.network, active, self.parameters, cand, end)
                            if sub is not None:
                                return cand, sub[1]
                        j += step
        return None

    # ------------------------------------------------------------------ #
    # 一轮训练
    # ------------------------------------------------------------------ #
    def run_round(self) -> RoundReport:
        t0 = time.perf_counter()
        snap = self.versions.current
        mode = "dual" if self.n_workers == 2 else "single"

        if self.n_workers == 2:
            updates = self._run_round_dual(snap)
        else:
            updates = self._run_round_single(snap)

        # 旧分区边界更新挂账（跨区边），在边界处交付
        self.versions.stage_handover(updates)
        delivered = self.versions.deliver_handover()
        for e, v in delivered.items():
            if e in self.parameters:
                updates[e] = v

        # 按全局边 id 固定顺序写回 —— 单/双进程一致的关键
        for e in sorted(updates):
            if e in self.parameters:
                self.parameters[e] = updates[e]
                self.edge_train_version[e] = snap.version

        new_snap = self.versions.commit_switch()
        if new_snap is not None:
            for e in self.parameters:
                if e not in new_snap.active_edges:
                    self.edge_train_version[e] = new_snap.version  # 标记为断线冻结
                elif e in delivered:
                    self.edge_train_version[e] = new_snap.version

        elapsed = time.perf_counter() - t0
        report = RoundReport(
            round_index=self.round_index,
            mode=mode,
            elapsed=elapsed,
            snapshot_version=snap.version,
            handover_delivered=delivered,
            n_updated=len(updates),
        )
        self.history.append(report)
        self.round_index += 1
        return report

    def _run_round_single(self, snap) -> dict[tuple[str, str], float]:
        return compute_zone_updates(
            list(snap.active_edges), self.parameters, self.dataset.observations
        )

    def _run_round_dual(self, snap) -> dict[tuple[str, str], float]:
        payload_a = {
            "edges": list(snap.edges_for_zone(0)),
            "parameters": self.parameters,
            "observations": self.dataset.observations,
        }
        payload_b = {
            "edges": list(snap.edges_for_zone(1)),
            "parameters": self.parameters,
            "observations": self.dataset.observations,
        }
        pipes = []
        procs = []
        for zone, payload in ((0, payload_a), (1, payload_b)):
            pr, pw = self.ctx.Pipe(duplex=False)
            p = self.ctx.Process(target=_worker, args=(pw, zone, payload))
            p.start()
            pw.close()
            pipes.append(pr)
            procs.append(p)
        merged: dict[tuple[str, str], float] = {}
        for pr in pipes:
            _zone, result = pr.recv()
            merged.update(result)
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"worker 进程异常退出 code={p.exitcode}")
        return merged

    def run(self, rounds: int) -> list[RoundReport]:
        return [self.run_round() for _ in range(rounds)]
