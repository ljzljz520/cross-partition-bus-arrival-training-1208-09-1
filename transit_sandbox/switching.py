"""训练中切换分区的验收编排。

场景：旧分区尚有一次边界更新待交，同时一条线路已申请断开。
要求各站使用哪一版邻接样本，在实际下一轮训练与地图预测中完全一致；
并分别从冻结的旧版/新版实跑集训练，复现交接步与换乘（跨边界）预测。
"""

from __future__ import annotations

from dataclasses import dataclass

from .dataset import Dataset
from .engine import TrainingEngine
from .model import path_edges
from .versioning import AdjacencySnapshot


@dataclass
class FrozenView:
    """某一版本快照下的冻结实跑集：只保留该版本在用边的样本。"""

    version: int
    snapshot: AdjacencySnapshot
    observations: dict[tuple[str, str], list[float]]

    @classmethod
    def freeze(cls, dataset: Dataset, snapshot: AdjacencySnapshot) -> "FrozenView":
        obs = {
            e: list(dataset.observations.get(e, ()))
            for e in snapshot.active_edges
        }
        return cls(snapshot.version, snapshot, obs)


def run_switch_scenario(
    dataset: Dataset,
    rounds_before: int = 3,
    rounds_after: int = 3,
    new_cut: int | None = None,
    cut_lines: frozenset[str] = frozenset(),
    n_workers: int = 1,
) -> dict:
    """完整跑一遍切换场景并返回可核对的全部状态。"""
    eng = TrainingEngine(dataset, n_workers=n_workers)
    eng.run(rounds_before)
    old_snap = eng.versions.current
    old_view = FrozenView.freeze(dataset, old_snap)

    # 同时登记分区变更与断线请求（下一轮边界处生效）
    eng.request_switch(cut_after_col=new_cut, cut_lines=set(cut_lines))
    switch_report = eng.run_round()  # 这一轮：旧快照训练 -> 边界挂账交付 -> 切到新快照
    new_snap = eng.versions.current
    new_view = FrozenView.freeze(dataset, new_snap)

    handover = switch_report.handover_delivered
    # 交接的每条边在旧快照里确实是跨区边
    assert all(e in old_snap.crossing_edges for e in handover), "挂账边必须来自旧分区跨区边"
    # 断线边不得出现在新快照中
    for lid in cut_lines:
        for e in dataset.network.edges_of_line(lid):
            assert e not in new_snap.active_edges, f"断线 {lid} 的边 {e} 不应在新快照中"

    eng.run(rounds_after)

    # 边界站换乘预测：全部用新快照，且边版本可审计
    from .network import N_ROWS
    boundary_ods = [
        (f"{r}-{new_snap.cut_after_col}", f"{r}-{new_snap.cut_after_col + 1}")
        for r in range(N_ROWS)
    ]
    predictions = []
    for s, e in boundary_ods:
        if (s, e) not in new_snap.active_edges:
            continue
        p = eng.predict(s, e)
        predictions.append(p)

    return {
        "engine": eng,
        "old_snapshot": old_snap,
        "new_snapshot": new_snap,
        "old_view": old_view,
        "new_view": new_view,
        "handover": handover,
        "switch_report": switch_report,
        "boundary_predictions": predictions,
    }


def reproduce_from_frozen(
    dataset: Dataset,
    view: FrozenView,
    start_params: dict[tuple[str, str], float],
    n_workers: int = 1,
) -> dict[tuple[str, str], float]:
    """从冻结视图独立训练一轮，返回更新后的参数。

    只使用该版本在用边的样本，与主引擎在同一快照下的那一轮必须逐位一致。
    """
    from .engine import compute_zone_updates

    snap = view.snapshot
    if n_workers == 1:
        return compute_zone_updates(list(snap.active_edges), start_params, view.observations)

    # 双进程：按快照分区切开，再按边 id 固定顺序合并
    merged: dict[tuple[str, str], float] = {}
    for zone in (0, 1):
        merged.update(
            compute_zone_updates(
                list(snap.edges_for_zone(zone)), start_params, view.observations
            )
        )
    return {e: merged[e] for e in sorted(merged)}


def audit_prediction_versions(eng: TrainingEngine, path: list[str]) -> dict:
    """核对一条预测路径上每条边的训练版本与当前快照一致。"""
    snap = eng.versions.current
    pedges = path_edges(path)
    snap.check_path_version(pedges)
    return {
        f"{u}>{v}": {
            "trained_on_version": eng.edge_train_version[(u, v)],
            "current_version": snap.version,
            "consistent": (u, v) in snap.active_edges,
        }
        for u, v in pedges
    }
