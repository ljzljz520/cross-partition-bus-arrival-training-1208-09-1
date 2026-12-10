"""版本化邻接：不可变快照 + 边界更新交接 + 训练/预测版本一致性。

核心不变量：任一站点在某一轮训练中读取的邻接样本版本，与对它做地图预测时
使用的版本必须相同。切换分区不会就地修改旧快照，而是产生新快照；
旧分区尚未交付的边界更新通过 Handover 挂账，在下一轮边界处按旧版本交付。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .network import Network, edge_zone, is_crossing, ZONE_A, ZONE_B, CUT_AFTER_COL


@dataclass(frozen=True)
class AdjacencySnapshot:
    version: int
    cut_after_col: int
    cut_lines: frozenset[str]
    active_edges: frozenset[tuple[str, str]]
    edge_zones: dict[tuple[str, str], int]
    crossing_edges: frozenset[tuple[str, str]]
    # station -> 在用邻边（版本固定，训练与预测都从这里取）
    adjacency: dict[str, tuple[tuple[str, str], ...]]
    zone_edges: dict[int, tuple[tuple[str, str], ...]] = field(default_factory=dict)

    def edges_for_zone(self, zone: int) -> tuple[tuple[str, str], ...]:
        return self.zone_edges[zone]

    def check_path_version(self, path_edges_: list[tuple[str, str]]) -> None:
        """预测路径上的每条边都必须属于当前快照，否则拒绝。"""
        for e in path_edges_:
            if e not in self.active_edges:
                raise VersionMismatchError(
                    f"edge {e} 不属于快照 v{self.version}（可能来自已切换的旧分区）"
                )


class VersionMismatchError(RuntimeError):
    pass


@dataclass
class Handover:
    """旧分区一次尚未交付的边界更新。"""

    from_version: int
    updates: dict[tuple[str, str], float]
    delivered: bool = False

    def remaining(self) -> dict[tuple[str, str], float]:
        return {} if self.delivered else dict(self.updates)


def make_snapshot(
    network: Network,
    version: int,
    cut_after_col: int = CUT_AFTER_COL,
    cut_lines: frozenset[str] = frozenset(),
) -> AdjacencySnapshot:
    active: set[tuple[str, str]] = set()
    for lid, line in network.lines.items():
        if lid in cut_lines:
            continue
        for a, b in line.undirected_segments:
            active.add((a, b))
            active.add((b, a))

    edge_zones = {e: edge_zone(e, cut_after_col) for e in active}
    crossing = frozenset(e for e in active if is_crossing(e, cut_after_col))

    adjacency: dict[str, list[tuple[str, str]]] = {s: [] for s in network.stations}
    for e in active:
        adjacency[e[0]].append(e)
    zone_edges: dict[int, list[tuple[str, str]]] = {ZONE_A: [], ZONE_B: []}
    for e, z in edge_zones.items():
        zone_edges[z].append(e)

    return AdjacencySnapshot(
        version=version,
        cut_after_col=cut_after_col,
        cut_lines=frozenset(cut_lines),
        active_edges=frozenset(active),
        edge_zones=edge_zones,
        crossing_edges=crossing,
        adjacency={s: tuple(sorted(v)) for s, v in adjacency.items()},
        zone_edges={z: tuple(sorted(v)) for z, v in zone_edges.items()},
    )


@dataclass
class VersionManager:
    network: Network
    current: AdjacencySnapshot
    _next_version: int = 1
    pending_switch: dict | None = None  # {"cut_after_col", "cut_lines"}
    handover: Handover | None = None

    @classmethod
    def boot(cls, network: Network, cut_after_col: int = CUT_AFTER_COL) -> "VersionManager":
        snap = make_snapshot(network, 0, cut_after_col, frozenset())
        return cls(network=network, current=snap, _next_version=1)

    def request_switch(self, cut_after_col: int | None = None, cut_lines: set[str] | frozenset | None = None) -> int:
        """登记一次切换请求，等当前轮边界更新交付后生效。"""
        self.pending_switch = {
            "cut_after_col": self.current.cut_after_col if cut_after_col is None else cut_after_col,
            "cut_lines": frozenset() if cut_lines is None else frozenset(cut_lines),
        }
        return self._next_version

    def stage_handover(self, updates: dict[tuple[str, str], float]) -> Handover:
        """旧分区把跨区边的新值挂账，等待在边界处交付。"""
        pending = {e: v for e, v in updates.items() if e in self.current.crossing_edges}
        self.handover = Handover(from_version=self.current.version, updates=pending)
        return self.handover

    def deliver_handover(self) -> dict[tuple[str, str], float]:
        if self.handover is None or self.handover.delivered:
            return {}
        self.handover.delivered = True
        return dict(self.handover.updates)

    def commit_switch(self) -> AdjacencySnapshot | None:
        """边界处：先交付挂账，再让新快照生效。返回新快照（无请求时为 None）。"""
        if self.pending_switch is None:
            return None
        req = self.pending_switch
        self.pending_switch = None
        snap = make_snapshot(
            self.network,
            self._next_version,
            req["cut_after_col"],
            req["cut_lines"],
        )
        self._next_version += 1
        self.current = snap
        return snap

    def require_consistent(self, station: str, predict_edges: list[tuple[str, str]]) -> None:
        """训练/预测同源校验：预测所用邻边必须与当前快照中该站的邻接样本一致。"""
        allowed = set(self.current.adjacency.get(station, ()))
        for e in predict_edges:
            if e[0] != station:
                continue
            if e not in allowed:
                raise VersionMismatchError(
                    f"站点 {station} 的预测边 {e} 与快照 v{self.current.version} 的邻接样本不一致"
                )
