"""30 次跨区晚点的封存行车带（确定性生成，可重放）。

每条封存带记录一趟跨区接驳行程：

- ``path``：行车带实际走过的图上路径（横向 H 线跨过 col2/3 切分线），
  终点即换乘站，也是接驳车停靠站；
- ``sealed_edge_times_s``：封存的逐段实测行驶时间（由数据集真值权重 +
  与 6 万行程同源的高斯噪声生成，秒）；
- ``actual_arrival_s``：到达换乘站的实际时刻（行程起点 t=0）；
- ``departure_s``：接驳车**实际发车**时刻（调度员可见的事实）。

30 条里固定 8 条（``HARD_MISS_INDICES``）注入足够大的跨区晚点，
并把接驳车实际发车时刻定在“实际到站 + 90 秒步行”之前，构成
“铁定赶不上”的换乘；其余 22 条在 90 秒步行余量之外还留有充裕窗口。

发车时刻以“正常封存段累计 ``A_base``”为锚：
``D = A_base + 90 + window``（window ∈ [150, 300] 秒）。
硬晚点只加到跨区段上，``A = A_base + delay``，于是：

- 普通带重放修订后 Q95 ≈ A + 分位缓冲（≤ ~41s），
  放行余量 window - 缓冲 ≥ ~109s；
- 硬带 Q95 ≈ A + 缓冲，放行余量 window - delay - 缓冲 ≤ -160s，
  必然拦截。
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from .dataset import Dataset
from .quantiles import DEFAULT_EDGE_STD_S, GraphQuantileModel

TAPE_SEED = 20261241
N_TAPES = 30
N_HARD_MISSES = 8
WALK_MARGIN_SECONDS = 90.0

# 30 条中恰好 8 条铁定赶不上（固定下标，便于核对与回归）
HARD_MISS_INDICES: tuple[int, ...] = (2, 6, 9, 13, 17, 20, 24, 28)

FEEDER_PASSENGERS = 4


@dataclass(frozen=True)
class SealedTape:
    tape_id: str
    index: int
    row: int
    direction: str  # "A2B"（列小 -> 列大）或 "B2A"
    path: tuple[str, ...]
    transfer_station: str
    crossing_edge: tuple[str, str]
    shuttle_id: str
    alt_shuttle_id: str
    departure_s: float
    scheduled_departure_s: float
    sealed_edge_times_s: dict[tuple[str, str], float]
    base_arrival_s: float
    actual_arrival_s: float
    incident_delay_s: float
    hard_miss: bool
    passengers: tuple[str, ...]
    walk_s: float = WALK_MARGIN_SECONDS

    @property
    def itinerary_id(self) -> str:
        return f"IT-{self.tape_id}"

    def actual_slack_s(self) -> float:
        """实际到站 + 步行 与 接驳实际发车 的差（<0 即铁定赶不上）。"""
        return self.departure_s - (self.actual_arrival_s + self.walk_s)

    def is_actual_miss(self) -> bool:
        return self.actual_slack_s() < 0.0


@dataclass
class TapeLibrary:
    tapes: list[SealedTape]
    model: GraphQuantileModel
    seed: int = TAPE_SEED

    def get(self, tape_id: str) -> SealedTape:
        for t in self.tapes:
            if t.tape_id == tape_id:
                return t
        raise KeyError(tape_id)

    @property
    def hard_tapes(self) -> list[SealedTape]:
        return [t for t in self.tapes if t.hard_miss]

    @property
    def catchable_tapes(self) -> list[SealedTape]:
        return [t for t in self.tapes if not t.hard_miss]


def _tape_path(i: int, r: int) -> tuple[tuple[str, ...], str, tuple[str, str]]:
    """返回 (路径, 换乘站, 跨区段)，三种长度交替，覆盖正反两个方向。"""
    variant = i % 3
    if i % 2 == 0:  # A 区 -> B 区，沿 H{r} 正向（列递增）
        if variant == 0:
            path = (f"{r}--1", f"{r}-0", f"{r}-1", f"{r}-2", f"{r}-3")
        elif variant == 1:
            path = (f"{r}-0", f"{r}-1", f"{r}-2", f"{r}-3")
        else:
            path = (f"{r}-1", f"{r}-2", f"{r}-3")
        return path, f"{r}-3", (f"{r}-2", f"{r}-3")
    # B 区 -> A 区，沿 H{r} 反向（列递减）
    if variant == 0:
        path = (f"{r}-8", f"{r}-7", f"{r}-6", f"{r}-5", f"{r}-4", f"{r}-3", f"{r}-2")
    elif variant == 1:
        path = (f"{r}-7", f"{r}-6", f"{r}-5", f"{r}-4", f"{r}-3", f"{r}-2")
    else:
        path = (f"{r}-4", f"{r}-3", f"{r}-2")
    return path, f"{r}-2", (f"{r}-3", f"{r}-2")


def build_tape_library(
    dataset: Dataset,
    model: GraphQuantileModel,
    n_tapes: int = N_TAPES,
    seed: int = TAPE_SEED,
) -> TapeLibrary:
    """确定性构造封存带库；model 仅用于报告锁死权重下的修订前 Q95。"""
    if n_tapes != N_TAPES:
        raise ValueError("验收口径固定为 30 条封存行车带")
    rng = random.Random(seed)
    hard_set = set(HARD_MISS_INDICES)
    tapes: list[SealedTape] = []

    for i in range(n_tapes):
        r = i % 12
        path, transfer, crossing = _tape_path(i, r)
        direction = "A2B" if i % 2 == 0 else "B2A"
        edges = list(zip(path, path[1:]))

        sealed: dict[tuple[str, str], float] = {}
        base_total = 0.0
        for e in edges:
            truth_min = dataset.ground_truth[e]
            observed_s = max(12.0, truth_min * 60.0 + rng.gauss(0.0, 9.0))
            sealed[e] = observed_s
            base_total += observed_s

        hard = i in hard_set
        delay_s = 0.0
        if hard:
            # 跨区晚点规模 420~720 秒（7~12 分钟），保证“铁定”
            delay_s = 420.0 + 60.0 * ((i * 37) % 6)
            sealed[crossing] = sealed[crossing] + delay_s

        window_s = 150.0 + 50.0 * ((i * 11) % 4)  # 150/200/250/300
        departure_s = base_total + WALK_MARGIN_SECONDS + window_s
        # 调度计划发车锚在正常运行窗口；硬晚点下实际发车不变（车不等人）
        scheduled_departure_s = departure_s

        actual_arrival = sum(sealed.values())
        tape_id = f"T{i:02d}"
        passengers = tuple(f"P-{tape_id}-{k:02d}" for k in range(FEEDER_PASSENGERS))
        tapes.append(
            SealedTape(
                tape_id=tape_id,
                index=i,
                row=r,
                direction=direction,
                path=path,
                transfer_station=transfer,
                crossing_edge=crossing,
                shuttle_id=f"SH-{tape_id}",
                alt_shuttle_id=f"SH-{tape_id}-LATE",
                departure_s=departure_s,
                scheduled_departure_s=scheduled_departure_s,
                sealed_edge_times_s=sealed,
                base_arrival_s=base_total,
                actual_arrival_s=actual_arrival,
                incident_delay_s=delay_s,
                hard_miss=hard,
                passengers=passengers,
            )
        )

    assert len([t for t in tapes if t.hard_miss]) == N_HARD_MISSES
    # 生成器自检：8 条硬带按封存实际记录确实赶不上，其余 22 条确实赶得上
    actual_miss = {t.tape_id for t in tapes if t.is_actual_miss()}
    assert actual_miss == {t.tape_id for t in tapes if t.hard_miss}, actual_miss
    return TapeLibrary(tapes=tapes, model=model, seed=seed)
