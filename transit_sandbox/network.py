"""图模型：12×8 网格路网、20 条线路、分区与断线。

约定：
- 站点 id 形如 "r-c"；横向线路在两端各加一个盲尾站（c=-1 与 c=N_COLS）。
- 分区切分线位于列 2 与列 3 之间，全部 12 条纵向线跨过切分线，
  产生恰好 24 个边界站（每条纵向线两个端点）。
- 边为有向段，id=(起点, 终点)；同一段正反方向参数各自独立。
"""

from __future__ import annotations

from dataclasses import dataclass, field, field

N_ROWS = 12
N_COLS = 8
CUT_AFTER_COL = 2  # 切分线在列 2 与列 3 之间
ZONE_A = 0
ZONE_B = 1


def station_id(row: int, col: int) -> str:
    return f"{row}-{col}"


def zone_of(row: int, col: int) -> int:
    return ZONE_A if col <= CUT_AFTER_COL else ZONE_B


@dataclass(frozen=True)
class Line:
    lid: str
    kind: str  # "H" 横向 / "V" 纵向
    index: int
    stations: tuple[str, ...]

    @property
    def undirected_segments(self) -> list[tuple[str, str]]:
        return [(a, b) for a, b in zip(self.stations, self.stations[1:])]


@dataclass
class Network:
    stations: dict[str, tuple[int, int]]
    lines: dict[str, Line]
    station_lines: dict[str, list[str]]
    directed_edges: list[tuple[str, str]]
    undirected_edges: list[tuple[str, str]]
    # station -> 同一线路上的物理邻站（与是否断线无关，active_edges 再过滤）
    physical_neighbors: dict[str, list[str]] = field(default_factory=dict)

    def neighbors(self, station: str, active_edges: set[tuple[str, str]]):
        return [nxt for nxt in self.physical_neighbors.get(station, ())
                if (station, nxt) in active_edges]

    def line_segments(self, lid: str) -> list[tuple[str, str]]:
        return self.lines[lid].undirected_segments

    def edges_of_line(self, lid: str) -> list[tuple[str, str]]:
        segs = self.line_segments(lid)
        return segs + [(b, a) for a, b in segs]

    def boundary_stations(self, cut_after_col: int = CUT_AFTER_COL) -> list[str]:
        out = []
        for r in range(N_ROWS):
            out.append(station_id(r, cut_after_col))
            out.append(station_id(r, cut_after_col + 1))
        return out

    def blind_stations(self, cut_lines: set[str]) -> list[str]:
        """断线后失去全部在用邻边的站点（横向线的尾站）。"""
        active = set()
        for lid, line in self.lines.items():
            if lid in cut_lines:
                continue
            for a, b in line.undirected_segments:
                active.add(a)
                active.add(b)
        blind = [s for s in self.stations if s not in active]
        return sorted(blind)


def build_network(n_rows: int = N_ROWS, n_cols: int = N_COLS) -> Network:
    stations: dict[str, tuple[int, int]] = {}
    lines: dict[str, Line] = {}
    station_lines: dict[str, list[str]] = {}

    # 横向线路（含两端盲尾）
    for r in range(n_rows):
        seq = [station_id(r, -1)]
        for c in range(n_cols):
            seq.append(station_id(r, c))
        seq.append(station_id(r, n_cols))
        lid = f"H{r}"
        lines[lid] = Line(lid, "H", r, tuple(seq))
        for s in seq:
            station_lines.setdefault(s, []).append(lid)
            if s not in stations:
                rr, cc = s.split("-", 1)
                stations[s] = (int(rr), int(cc))

    # 纵向线路
    for c in range(n_cols):
        seq = [station_id(r, c) for r in range(n_rows)]
        lid = f"V{c}"
        lines[lid] = Line(lid, "V", c, tuple(seq))
        for s in seq:
            station_lines.setdefault(s, []).append(lid)

    undirected: list[tuple[str, str]] = []
    directed: list[tuple[str, str]] = []
    physical: dict[str, list[str]] = {}
    for line in lines.values():
        for a, b in line.undirected_segments:
            undirected.append((a, b))
            directed.append((a, b))
            directed.append((b, a))
            physical.setdefault(a, []).append(b)
            physical.setdefault(b, []).append(a)

    return Network(
        stations=stations,
        lines=lines,
        station_lines=station_lines,
        directed_edges=directed,
        undirected_edges=undirected,
        physical_neighbors={s: sorted(v) for s, v in physical.items()},
    )


def edge_zone(edge: tuple[str, str], cut_after_col: int = CUT_AFTER_COL) -> int:
    """有向边按起点所在分区归属；跨区边的正向与反向分属两个分区。"""
    (u, _v) = edge
    _r, c = u.split("-", 1)
    return ZONE_A if int(c) <= cut_after_col else ZONE_B


def is_crossing(edge: tuple[str, str], cut_after_col: int = CUT_AFTER_COL) -> bool:
    u, v = edge
    cu = int(u.split("-", 1)[1])
    cv = int(v.split("-", 1)[1])
    return (cu <= cut_after_col) != (cv <= cut_after_col)
