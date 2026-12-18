import numpy as np
import pytest

from case_core import review_drafts as drafts
from case_core.map_updates import ADD, KEEP, propose
from case_core.review_inline import enclosed, revised_geometry


def test_single_hole_pixel_edit_preserves_other_rings_and_original():
    before = np.zeros((40, 40), bool)
    before[4:30, 4:30] = True
    before[7:11, 8:12] = False
    before[18:23, 18:25] = False
    origin = np.zeros_like(before)
    base = propose(origin, before, 0, .04, "test")
    patch = base.patches[0]
    holes = enclosed(before)
    target = holes == holes[7, 8]
    assert target.sum() == 16 and holes[18, 19] != holes[7, 8]
    runs = [[r, 8, 12, 1] for r in range(7, 11)]
    geometry = revised_geometry(base, patch, runs)
    blank = dict(edits={}, decisions={}, events=[])
    revised = drafts.update(base, blank, patch.code, "三图修正",
                            edit_geometry=geometry, operations=["填补选中孔洞"])
    current = drafts.materialize(base, revised)
    assert np.array_equal(base.regions == patch.number, before)
    assert np.array_equal(current.regions == patch.number, before | target)
    assert np.count_nonzero(enclosed(current.regions == patch.number)) == 35
    assert np.array_equal(current.apply({}) > 0, origin)
    assert np.array_equal(current.apply(revised["decisions"]) > 0, before | target)
    assert revised["decisions"][patch.code] == KEEP
    assert revised["events"][-1]["operations"] == ["填补选中孔洞"]
    assert np.array_equal(drafts.materialize(base, blank).regions, base.regions)


def test_pixel_edit_rejects_candidate_overlap_wrong_direction_and_bad_spans():
    old = np.zeros((20, 20), bool)
    old[8:11, 2:5] = True
    changes = np.zeros_like(old)
    changes[3:7, 3:7] = True
    changes[13:15, 13:15] = True
    base = propose(old, changes, 0, .04, "test")
    patch = base.patches[0]
    assert patch.kind == ADD
    with pytest.raises(ValueError, match="重叠"):
        revised_geometry(base, patch, [[13, 13, 14, 1]])
    with pytest.raises(ValueError, match="方向"):
        revised_geometry(base, patch, [[9, 3, 4, 1]])
    with pytest.raises(ValueError, match="重复"):
        revised_geometry(base, patch, [[4, 4, 6, 0], [4, 5, 6, 1]])
    with pytest.raises(ValueError, match="超出"):
        revised_geometry(base, patch, [[-1, 0, 1, 0]])
