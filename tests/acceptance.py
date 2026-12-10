"""五项硬性验收：

1. 6 万条示例行程，24 个边界站单/双进程预测误差 ≤ 0.05 分钟（锁死初值与轮次）；
2. 4 核预算下 10 轮更新总耗时 ≤ 18 秒；
3. 断线后盲站预测与独立参考试验变化趋势一致；
4. 训练中切换分区：待交边界更新、冻结旧/新视图复现、训练/预测版本一致；
5. 数据导入导出往返一致。
"""

from __future__ import annotations

import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transit_sandbox.dataset import build_dataset, write_csv, load_csv, N_TRIPS
from transit_sandbox.engine import TrainingEngine
from transit_sandbox.model import dijkstra, init_parameters
from transit_sandbox.network import N_ROWS, CUT_AFTER_COL
from transit_sandbox.reference import reference_eta, sign_agreement, rank_correlation
from transit_sandbox.switching import (
    run_switch_scenario,
    reproduce_from_frozen,
    audit_prediction_versions,
)
from transit_sandbox.versioning import VersionMismatchError

TOL_MINUTES = 0.05
TIME_BUDGET_SECONDS = 18.0
ROUNDS = 10


def _boundary_ods():
    return [
        (f"{r}-{CUT_AFTER_COL}", f"{r}-{CUT_AFTER_COL + 1}") for r in range(N_ROWS)
    ]


def test_dataset_shape():
    ds = build_dataset()
    total = len(ds.trips) + len(ds.eval_trips)
    assert total == N_TRIPS, total
    assert len(ds.network.boundary_stations()) == 24
    assert len(ds.network.lines) == 20
    print(f"  数据量 {total} 条（训练 {len(ds.trips)} / 评测 {len(ds.eval_trips)}），边界站 24 个")
    return ds


def test_determinism(ds):
    single = TrainingEngine(ds, n_workers=1)
    dual = TrainingEngine(ds, n_workers=2)
    single.run(ROUNDS)
    dual.run(ROUNDS)

    # 参数表逐位一致
    max_param_diff = max(abs(single.parameters[e] - dual.parameters[e]) for e in single.parameters)
    assert max_param_diff == 0.0, max_param_diff

    # 24 个边界站（12 条纵向线 × 正反方向）预测误差
    diffs = []
    for s, e in _boundary_ods():
        for a, b in ((s, e), (e, s)):
            pa = single.predict(a, b)
            pb = dual.predict(a, b)
            assert pa["reachable"] and pb["reachable"]
            diffs.append(abs(pa["predicted_minutes"] - pb["predicted_minutes"]))
    assert len(diffs) == 24
    worst = max(diffs)
    assert worst <= TOL_MINUTES, worst
    print(f"  双进程 {ROUNDS} 轮后参数最大差 {max_param_diff:.2e}；24 边界站预测最大差 {worst:.2e} 分钟（阈值 {TOL_MINUTES}）")
    return worst


def test_speed(ds):
    # 单进程与双进程各跑 10 轮，取双进程（进程开销更大）计时
    dual = TrainingEngine(ds, n_workers=2)
    t0 = time.perf_counter()
    dual.run(ROUNDS)
    elapsed = time.perf_counter() - t0
    assert elapsed <= TIME_BUDGET_SECONDS, elapsed
    print(f"  双进程 {ROUNDS} 轮总耗时 {elapsed:.3f}s（预算 {TIME_BUDGET_SECONDS}s）")

    single = TrainingEngine(ds, n_workers=1)
    t0 = time.perf_counter()
    single.run(ROUNDS)
    elapsed_s = time.perf_counter() - t0
    print(f"  单进程 {ROUNDS} 轮总耗时 {elapsed_s:.3f}s")
    return elapsed


def test_disconnect_trend(ds):
    cut = {"H0", "H1"}
    eng = TrainingEngine(ds, n_workers=2)
    eng.run(ROUNDS)
    before = eng.versions.current
    blind = ds.network.blind_stations(cut)
    assert len(blind) == 4, blind

    pairs = [
        (blind[0], "0-3"), (blind[1], "0-4"),
        (blind[2], "1-3"), (blind[3], "1-4"),
    ]
    eng_before = [dijkstra(ds.network, set(before.active_edges), eng.parameters, s, e)[1]
                  for s, e in pairs]
    ref_before = [reference_eta(ds, before, s, e)["minutes"] for s, e in pairs]

    eng.request_switch(cut_lines=cut)
    eng.run_round()
    after = eng.versions.current
    assert after.version == before.version + 1

    eng_after = [eng.predict(s, e)["predicted_minutes"] for s, e in pairs]
    ref_after = [reference_eta(ds, after, s, e)["minutes"] for s, e in pairs]

    ed = [a - b for a, b in zip(eng_after, eng_before)]
    rd = [a - b for a, b in zip(ref_after, ref_before)]
    agreement = sign_agreement(ed, rd)
    rho = rank_correlation(ed, rd)
    assert all(x > 0 for x in ed), "盲站预测必须对断线有反应（绕行成本上升）"
    assert agreement >= 0.75, agreement
    assert rho >= 0.5, rho
    print(f"  盲站 {blind} 方向一致率 {agreement:.2f}，Spearman {rho:.2f}，全部呈上升趋势")
    return agreement, rho


def test_mid_training_switch(ds):
    cut = frozenset({"H2"})
    res = run_switch_scenario(
        ds, rounds_before=3, rounds_after=2, new_cut=4, cut_lines=cut, n_workers=2
    )
    old, new = res["old_snapshot"], res["new_snapshot"]
    assert new.version == old.version + 1
    # 旧分区待交的边界更新：跨区边数量与旧快照一致并全部交付
    assert len(res["handover"]) == len(old.crossing_edges) == 24
    assert all(e in old.crossing_edges for e in res["handover"])

    # 断线边不在新快照
    for e in ds.network.edges_of_line("H2"):
        assert e not in new.active_edges

    # 分别从冻结的旧版/新版实跑集训练，单/双进程逐位一致
    p0 = init_parameters(ds.network.directed_edges)
    for view in (res["old_view"], res["new_view"]):
        r1 = reproduce_from_frozen(ds, view, p0, 1)
        r2 = reproduce_from_frozen(ds, view, p0, 2)
        d = max(abs(r1[e] - r2[e]) for e in r1)
        assert d == 0.0, (view.version, d)

    # 训练/预测同源：新快照下边界预测的边都属于新快照，版本可审计
    eng = res["engine"]
    pred = res["boundary_predictions"][0]
    audit = audit_prediction_versions(eng, pred["path"])
    assert all(v["consistent"] for v in audit.values())

    # 用旧快照的边在新快照上预测必须被拒绝
    stale = next(iter(old.active_edges - new.active_edges))
    rejected = False
    try:
        new.check_path_version([stale])
    except VersionMismatchError:
        rejected = True
    assert rejected
    print(f"  交接 {len(res['handover'])} 条跨区边；冻结旧/新视图单双进程差 0.0；"
          f"旧边在新快照预测被正确拒绝；边界预测 {len(res['boundary_predictions'])} 条可复现")


def test_parity_survives_switch(ds):
    """切换分区 + 断线之后，单/双进程参数与盲站绕行预测仍须逐位一致。"""
    s = TrainingEngine(ds, 1)
    d = TrainingEngine(ds, 2)
    s.run(3)
    d.run(3)
    s.request_switch(cut_after_col=4, cut_lines={"H5"})
    d.request_switch(cut_after_col=4, cut_lines={"H5"})
    s.run(2)
    d.run(2)
    diff = max(abs(s.parameters[e] - d.parameters[e]) for e in s.parameters)
    assert diff == 0.0, diff
    assert s.versions.current.version == d.versions.current.version == 1
    p1, p2 = s.predict("3-4", "3-5"), d.predict("3-4", "3-5")
    assert p1["predicted_minutes"] == p2["predicted_minutes"]
    b1, b2 = s.predict("5--1", "5-2"), d.predict("5--1", "5-2")
    assert b1["predicted_minutes"] == b2["predicted_minutes"] and b1["via"] == b2["via"]
    print("  切换后参数最大差 0.0，边界预测与盲站绕行单/双进程逐位一致")


def test_csv_roundtrip(ds):
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "trips.csv")
        write_csv(ds, path)
        ds2 = load_csv(path)
        assert len(ds2.trips) + len(ds2.eval_trips) == N_TRIPS
        # 观测聚合一致（CSV 保留 6 位小数，按容差比较）
        for e, obs in ds.observations.items():
            obs2 = ds2.observations.get(e, [])
            assert len(obs) == len(obs2), e
            assert all(abs(x - y) <= 1e-5 for x, y in zip(obs, obs2)), e
    print("  CSV 导出再导入，行程数与边观测聚合完全一致")


def run_all() -> bool:
    tests = [
        ("数据规模（6 万行程 / 24 边界站）", lambda: test_dataset_shape()),
        ("单/双进程确定性（≤0.05 分钟）", lambda d: test_determinism(d)),
        ("10 轮速度（≤18 秒）", lambda d: test_speed(d)),
        ("断线盲站趋势对照", lambda d: test_disconnect_trend(d)),
        ("训练中切换分区与冻结视图复现", lambda d: test_mid_training_switch(d)),
        ("切换后单/双进程仍逐位一致", lambda d: test_parity_survives_switch(d)),
        ("CSV 导入导出往返", lambda d: test_csv_roundtrip(d)),
    ]
    print("=" * 68)
    print("公交路网训练沙盘验收")
    print("=" * 68)
    ds = build_dataset()
    failures = []
    for name, fn in tests:
        print(f"\n[{name}]")
        t0 = time.perf_counter()
        try:
            fn(ds) if fn.__code__.co_argcount else fn()
            print(f"  通过（{time.perf_counter() - t0:.2f}s）")
        except AssertionError as exc:
            failures.append((name, str(exc)))
            print(f"  失败：{exc}")
        except Exception as exc:  # noqa: BLE001
            failures.append((name, f"{type(exc).__name__}: {exc}"))
            print(f"  异常：{type(exc).__name__}: {exc}")
    print("\n" + "=" * 68)
    if failures:
        print(f"{len(failures)} 项未通过：")
        for n, why in failures:
            print(f"  - {n}: {why}")
        return False
    print("全部验收通过")
    return True


if __name__ == "__main__":
    raise SystemExit(0 if run_all() else 1)
