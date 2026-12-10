"""行程数据：6 万条示例行程的确定性生成、实车到达记录与 CSV 导入。"""

from __future__ import annotations

import csv
import random
from dataclasses import dataclass

from .network import Network, build_network, station_id, N_ROWS, CUT_AFTER_COL
from .model import ENGINE_SEED

DATA_SEED = ENGINE_SEED + 1
N_TRIPS = 60_000
NOISE_SIGMA = 0.15
TRIP_KIND_H = 0
TRIP_KIND_V = 1


@dataclass(frozen=True)
class Trip:
    trip_id: str
    line_id: str
    path: tuple[str, ...]
    arrivals: tuple[float, ...]  # 与 path 对齐，首站为 0
    is_eval: bool = False

    @property
    def edges(self):
        return list(zip(self.path, self.path[1:]))


@dataclass
class Dataset:
    network: Network
    trips: list[Trip]
    eval_trips: list[Trip]
    ground_truth: dict[tuple[str, str], float]
    # edge -> 按 (trip_id, 边序) 固定排序的观测值列表
    observations: dict[tuple[str, str], list[float]]

    def actual_eta(self, start: str, end: str) -> float | None:
        """实车记录：该 OD 的评测行程平均到达时间。"""
        vals = [
            t.arrivals[t.path.index(end)] - t.arrivals[t.path.index(start)]
            for t in self.eval_trips
            if start in t.path and end in t.path
            and t.path.index(start) < t.path.index(end)
        ]
        if not vals:
            return None
        return sum(vals) / len(vals)


def ground_truth_weights(network: Network, seed: int = DATA_SEED) -> dict[tuple[str, str], float]:
    rng = random.Random(seed)
    weights: dict[tuple[str, str], float] = {}
    for a, b in network.undirected_edges:
        base = 1.8 + rng.random() * 2.4  # 1.8~4.2 分钟
        weights[(a, b)] = base + rng.random() * 0.3
        weights[(b, a)] = base + rng.random() * 0.3
    return weights


def _noisy_leg(rng: random.Random, truth: float) -> float:
    v = truth + rng.gauss(0.0, NOISE_SIGMA)
    return v if v > 0.2 else 0.2


def _make_trip(
    tid: str,
    lid: str,
    seq: list[str],
    truth: dict[tuple[str, str], float],
    rng: random.Random,
    is_eval: bool,
) -> Trip:
    arrivals = [0.0]
    for a, b in zip(seq, seq[1:]):
        arrivals.append(arrivals[-1] + _noisy_leg(rng, truth[(a, b)]))
    return Trip(tid, lid, tuple(seq), tuple(arrivals), is_eval)


def generate_trips(
    network: Network,
    n_trips: int = N_TRIPS,
    seed: int = DATA_SEED,
) -> tuple[list[Trip], list[Trip], dict[tuple[str, str], float]]:
    rng = random.Random(seed)
    truth = ground_truth_weights(network, seed)
    eval_trips: list[Trip] = []
    train_trips: list[Trip] = []

    # 每个边界 OD（纵向线跨切分线，正反方向）各 12 条评测行程
    eid = 0
    for r in range(N_ROWS):
        left = station_id(r, CUT_AFTER_COL)
        right = station_id(r, CUT_AFTER_COL + 1)
        lid = f"V{CUT_AFTER_COL + 1}"
        for pair in ((left, right), (right, left)):
            for _ in range(12):
                eval_trips.append(
                    _make_trip(f"E{eid:04d}", lid, list(pair), truth, rng, True)
                )
                eid += 1

    n_eval = len(eval_trips)
    n_train = n_trips - n_eval
    h_ids = [lid for lid, ln in network.lines.items() if ln.kind == "H"]
    v_ids = [lid for lid, ln in network.lines.items() if ln.kind == "V"]

    for i in range(n_train):
        kind = rng.choice((TRIP_KIND_H, TRIP_KIND_V))
        if kind == TRIP_KIND_H:
            lid = h_ids[rng.randrange(len(h_ids))]
            seq = list(network.lines[lid].stations)
            lo = rng.randrange(0, len(seq) - 2)
            hi = rng.randrange(lo + 2, len(seq))
            seq = seq[lo:hi + 1]
        else:
            lid = v_ids[rng.randrange(len(v_ids))]
            seq = list(network.lines[lid].stations)
            lo = rng.randrange(0, len(seq) - 2)
            hi = rng.randrange(lo + 2, len(seq))
            if rng.random() < 0.5:
                seq = seq[lo:hi + 1]
            else:
                seq = list(reversed(seq[lo:hi + 1]))
        train_trips.append(_make_trip(f"T{i:06d}", lid, seq, truth, rng, False))

    rng.shuffle(train_trips)
    return train_trips, eval_trips, truth


def build_dataset(n_trips: int = N_TRIPS, seed: int = DATA_SEED) -> Dataset:
    network = build_network()
    trips, eval_trips, truth = generate_trips(network, n_trips, seed)
    observations: dict[tuple[str, str], list[float]] = {e: [] for e in network.directed_edges}
    # 固定排序：先 trip_id，再边序，保证单/双进程求和顺序一致
    for t in sorted(trips, key=lambda x: x.trip_id):
        for j, (a, b) in enumerate(zip(t.path, t.path[1:])):
            observations[(a, b)].append(t.arrivals[j + 1] - t.arrivals[j])
    return Dataset(network, trips, eval_trips, truth, observations)


def write_csv(dataset: Dataset, path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["trip_id", "line_id", "is_eval", "path", "arrivals"])
        for t in [*dataset.eval_trips, *sorted(dataset.trips, key=lambda x: x.trip_id)]:
            w.writerow([
                t.trip_id,
                t.line_id,
                int(t.is_eval),
                ">".join(t.path),
                ";".join(f"{x:.6f}" for x in t.arrivals),
            ])


def load_csv(path: str, network: Network | None = None) -> Dataset:
    network = network or build_network()
    trips: list[Trip] = []
    eval_trips: list[Trip] = []
    observations: dict[tuple[str, str], list[float]] = {e: [] for e in network.directed_edges}
    with open(path, newline="", encoding="utf-8") as fh:
        r = csv.DictReader(fh)
        for row in r:
            t = Trip(
                row["trip_id"],
                row["line_id"],
                tuple(row["path"].split(">")),
                tuple(float(x) for x in row["arrivals"].split(";")),
                bool(int(row["is_eval"])),
            )
            (eval_trips if t.is_eval else trips).append(t)
    truth = ground_truth_weights(network)
    for t in sorted(trips, key=lambda x: x.trip_id):
        for j, (a, b) in enumerate(zip(t.path, t.path[1:])):
            observations.setdefault((a, b), []).append(
                t.arrivals[j + 1] - t.arrivals[j]
            )
    return Dataset(network, trips, eval_trips, truth, observations)
