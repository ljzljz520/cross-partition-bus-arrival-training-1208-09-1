"""图模型到站分位数。

在“之前那套”确定性训练产物（锁死的有向边权重）之上，为每条边维护：

- ``center_s``：边行驶时间的点估计（秒），来自 10 轮锁死初值的 EMA 参数 ×60；
- ``std_s``：边观测样本的离散度（秒）。训练集里没有观测的反向横边
  （横向行程只生成正向）回落到数据生成噪声 σ=0.15 分钟 = 9 秒的先验。

一条行程的到站分位数按边可加性传播：累计均值 μ=Σw_e，累计方差
σ²=Σs_e²，第 q 分位数 Q_q = μ + z_q·σ。因此可以直接给出
“各站到站分位数”序列，放行窗口用保守的 q=0.95。

分区混批与整图单班独立推断共用同一套数学，只允许求和/分片顺序不同，
所以二者偏差应当为 0（验收上限 0.2 秒）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .network import Network

MS_PER_MINUTE = 60.0
NOISE_SIGMA_MINUTES = 0.15
DEFAULT_EDGE_STD_S = NOISE_SIGMA_MINUTES * MS_PER_MINUTE  # 9.0 秒
DEFAULT_QUANTILE = 0.95

QUANTILE_Z: dict[float, float] = {
    0.5: 0.0,
    0.8: 0.8416212335729143,
    0.9: 1.2815515655446004,
    0.95: 1.6448536269583457,
    0.99: 2.3263478740408408,
}


@dataclass(frozen=True)
class StationQuantile:
    station: str
    index: int
    mean_arrival_s: float
    std_arrival_s: float
    q_arrival_s: float


class GraphQuantileModel:
    """锁权重的图分位数模型；修订只改边估计，不改图结构。"""

    def __init__(
        self,
        network: Network,
        center_s: dict[tuple[str, str], float],
        std_s: dict[tuple[str, str], float],
        quantile: float = DEFAULT_QUANTILE,
    ):
        if quantile not in QUANTILE_Z:
            raise ValueError(f"不支持的分位数 {quantile}，可选 {sorted(QUANTILE_Z)}")
        self.network = network
        self.center_s: dict[tuple[str, str], float] = dict(center_s)
        self.std_s: dict[tuple[str, str], float] = dict(std_s)
        self.quantile = quantile
        self.z = QUANTILE_Z[quantile]

    @classmethod
    def from_engine(cls, dataset, engine, quantile: float = DEFAULT_QUANTILE) -> "GraphQuantileModel":
        """用锁死的训练参数（分钟）与数据集边观测构造秒级分位数模型。"""
        network = dataset.network
        center_s = {e: float(w) * MS_PER_MINUTE for e, w in engine.parameters.items()}
        std_s: dict[tuple[str, str], float] = {}
        for e in network.directed_edges:
            xs = dataset.observations.get(e) or ()
            if len(xs) >= 2:
                mean_min = sum(xs) / len(xs)
                var_min2 = sum((x - mean_min) ** 2 for x in xs) / (len(xs) - 1)
                std_s[e] = math.sqrt(var_min2) * MS_PER_MINUTE
            else:
                std_s[e] = DEFAULT_EDGE_STD_S
        return cls(network, center_s, std_s, quantile)

    def clone(self) -> "GraphQuantileModel":
        """复制一份可被单次重放/压测修订的模型，锁死原件保持不变。"""
        return GraphQuantileModel(
            self.network,
            dict(self.center_s),
            dict(self.std_s),
            self.quantile,
        )

    def set_edge_estimate(
        self,
        edge: tuple[str, str],
        center_s: float,
        std_s: float | None = None,
    ) -> None:
        """分区回传一条修订后的边估计（封存带重放 / 权威修订）。"""
        self.center_s[edge] = float(center_s)
        if std_s is not None:
            self.std_s[edge] = float(std_s)

    def revise_ema(
        self,
        edge: tuple[str, str],
        observed_s: float,
        alpha: float = 0.5,
    ) -> float:
        """高频修订：与训练侧一致的确定性 EMA（alpha 即学习率）。"""
        old = self.center_s[edge]
        new = (1.0 - alpha) * old + alpha * float(observed_s)
        self.center_s[edge] = new
        return new

    def edge_std(self, edge: tuple[str, str]) -> float:
        return self.std_s.get(edge, DEFAULT_EDGE_STD_S)

    def station_quantiles(
        self,
        path: tuple[str, ...] | list[str],
        quantile: float | None = None,
    ) -> list[StationQuantile]:
        """沿路径给出每个站（含起点）的累计均值/标准差/分位数。"""
        z = self.z if quantile is None else QUANTILE_Z[quantile]
        mu = 0.0
        var = 0.0
        out: list[StationQuantile] = []
        for j, station in enumerate(path):
            if j > 0:
                edge = (path[j - 1], station)
                mu += self.center_s[edge]
                sd = self.edge_std(edge)
                var += sd * sd
            sd_total = math.sqrt(var)
            out.append(StationQuantile(station, j, mu, sd_total, mu + z * sd_total))
        return out

    def arrival_quantile(
        self,
        path: tuple[str, ...] | list[str],
        quantile: float | None = None,
    ) -> float:
        return self.station_quantiles(path, quantile)[-1].q_arrival_s

    def arrival_mean_s(self, path: tuple[str, ...] | list[str]) -> float:
        return sum(self.center_s[(a, b)] for a, b in zip(path, path[1:]))
