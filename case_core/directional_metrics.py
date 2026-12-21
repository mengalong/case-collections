"""分别统计新增、拆除和稳定区域的变化识别表现。"""
import numpy as np
from .change_models import counts, scores


def evaluate(prediction, reference, history, valid=None):
    if not (prediction.shape == reference.shape == history.shape):
        raise ValueError("预测、参考和历史底图尺寸必须一致")
    valid = np.ones(history.shape, dtype=bool) if valid is None else valid.astype(bool)
    result = {}
    for name, mask in (("新增", ~history.astype(bool)), ("拆除", history.astype(bool))):
        scope = mask & valid
        result[name] = scores(counts(prediction[scope], reference[scope]))
    stable = valid & ~reference.astype(bool)
    result["稳定区域"] = dict(像素数=int(stable.sum()), 误报像素=int((prediction & stable).sum()))
    return result
