from pathlib import Path

import numpy as np
import pytest

from optx import market, surface, svi
from optx.report import run

needs_snapshot = pytest.mark.skipif(not Path("snapshot/chain.csv").exists(),
                                    reason="needs snapshot/, run python -m optx.market")


@pytest.fixture(scope="module")
def surf():
    if not Path("snapshot/chain.csv").exists():
        pytest.skip("needs snapshot/, run python -m optx.market")
    chain, meta = market.load()
    return surface.build(market.clean(chain, meta)), meta


def test_snapshot_surface_is_free_of_static_arbitrage(surf):
    s, _ = surf
    t = s["table"]
    assert len(t) >= 6
    assert t.butterfly_wide.sum() == 0
    assert s["calendar"].violations.sum() == 0


def test_fit_quality_and_shape(surf):
    s, _ = surf
    t = s["table"]
    assert t.rmse_vol_pts.max() < 0.5                    # vol points
    assert (t["skew"] < 0).all()                         # equity index: puts cost more than calls
    assert t.discount.between(0.9, 1.0).all()
    assert (t.forward.diff().dropna() > 0).all()         # forwards rise with maturity when rates exceed dividends


def test_interpolation_hits_the_slices_and_stays_between(surf):
    s, _ = surf
    t = s["table"]
    e0, e1 = t.expiry.iloc[1], t.expiry.iloc[2]
    T0, T1 = t["T"].iloc[1], t["T"].iloc[2]
    assert surface.vol(s, -0.05, T0) == pytest.approx(float(s["slices"][e0][1].vol(-0.05, T0)))
    mid = surface.vol(s, -0.05, 0.5 * (T0 + T1)) ** 2 * 0.5 * (T0 + T1)
    w0, w1 = float(s["slices"][e0][1].w(-0.05)), float(s["slices"][e1][1].w(-0.05))
    assert min(w0, w1) <= mid <= max(w0, w1)


@needs_snapshot
def test_report_runs(tmp_path):
    s, prices = run(out_dir=tmp_path, log=lambda *_: None)
    assert (tmp_path / "report.md").exists() and (tmp_path / "smiles.png").exists()
    eu = prices.iloc[0]
    assert abs(eu["monte carlo"] - eu["closed form"]) < 4 * eu["mc std error"]
    assert abs(eu["tree"] - eu["closed form"]) < 0.1
