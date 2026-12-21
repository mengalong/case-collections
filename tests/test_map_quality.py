import numpy as np
from case_core.map_updates import propose, KEEP
from case_core.map_quality import assess
from case_core.directional_metrics import evaluate


def test_quality_and_directional_counts():
    history = np.zeros((20, 20), dtype=bool)
    history[2:6, 2:6] = 1
    change = np.zeros(history.shape, dtype=bool)
    change[2:6, 2:6] = True
    change[10:15, 10:15] = True
    proposal = propose(history, change, 0, 0.04, "test")
    decisions = {p.code: KEEP for p in proposal.patches}
    q = assess(proposal, decisions)
    assert q["面积核算一致"]
    assert q["新增平方米"] == 1
    assert q["移除平方米"] == 0.64
    detail = evaluate(change, change, history)
    assert detail["新增"]["f1"] == detail["拆除"]["f1"] == 1
    assert detail["稳定区域"]["误报像素"] == 0
