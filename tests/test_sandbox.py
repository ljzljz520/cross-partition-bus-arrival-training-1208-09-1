"""pytest 风格单元测试，验收指标的细粒度版本。"""

import os
import sys

try:
    import pytest
except ImportError:  # 无 pytest 时仍可用 __main__ 直接运行
    class _SimpleFixture:
        @staticmethod
        def fixture(*_args, **_kwargs):
            def deco(fn):
                fn._is_fixture = True
                return fn
            return deco

        @staticmethod
        def raises(exc_type):
            class _Ctx:
                def __enter__(self_):
                    return self_

                def __exit__(self_, exc, value, tb):
                    assert exc is not None and issubclass(exc, exc_type), f"期望 {exc_type}"
                    return True
            return _Ctx()
    pytest = _SimpleFixture()

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transit_sandbox.dataset import build_dataset, N_TRIPS
from transit_sandbox.engine import TrainingEngine, compute_zone_updates
from transit_sandbox.model import init_parameters
from transit_sandbox.network import CUT_AFTER_COL, N_ROWS
from transit_sandbox.versioning import VersionMismatchError


@pytest.fixture(scope="module")
def ds():
    return build_dataset()


def test_dataset_size(ds):
    assert len(ds.trips) + len(ds.eval_trips) == N_TRIPS
    assert len(ds.network.boundary_stations()) == 24


def test_initial_values_locked(ds):
    a = init_parameters(ds.network.directed_edges)
    b = init_parameters(ds.network.directed_edges)
    assert a == b


def test_single_dual_bit_identical(ds):
    s = TrainingEngine(ds, 1)
    d = TrainingEngine(ds, 2)
    s.run(10)
    d.run(10)
    assert s.parameters == d.parameters


def test_boundary_predictions_within_tolerance(ds):
    s = TrainingEngine(ds, 1)
    d = TrainingEngine(ds, 2)
    s.run(10)
    d.run(10)
    worst = 0.0
    for r in range(N_ROWS):
        a, b = f"{r}-{CUT_AFTER_COL}", f"{r}-{CUT_AFTER_COL + 1}"
        for x, y in ((a, b), (b, a)):
            pa, pb = s.predict(x, y), d.predict(x, y)
            worst = max(worst, abs(pa["predicted_minutes"] - pb["predicted_minutes"]))
    assert worst <= 0.05


def test_dual_uses_two_zones(ds):
    eng = TrainingEngine(ds, 2)
    snap = eng.versions.current
    assert len(snap.edges_for_zone(0)) > 0
    assert len(snap.edges_for_zone(1)) > 0
    assert set(snap.edges_for_zone(0)).isdisjoint(snap.edges_for_zone(1))


def test_stale_edge_rejected_after_switch(ds):
    eng = TrainingEngine(ds, 1)
    old = eng.versions.current
    eng.request_switch(cut_lines={"H3"})
    eng.run_round()
    new = eng.versions.current
    stale = next(iter(old.active_edges - new.active_edges))
    with pytest.raises(VersionMismatchError):
        new.check_path_version([stale])


def test_compute_zone_updates_pure(ds):
    params = init_parameters(ds.network.directed_edges)
    edges = list(ds.network.directed_edges)[:20]
    r1 = compute_zone_updates(edges, params, ds.observations)
    r2 = compute_zone_updates(edges, params, ds.observations)
    assert r1 == r2


def _run_standalone():
    """无 pytest 环境下的直接运行入口。"""
    data = build_dataset()
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn(data)
        print(f"PASS {fn.__name__}")
    print(f"\n{len(fns)} 个单元测试全部通过")


if __name__ == "__main__":
    _run_standalone()
