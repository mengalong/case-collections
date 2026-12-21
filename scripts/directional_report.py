"""对已有 WHU 样区汇总方向误差，输出可复核的逐区报告。"""
import json
from pathlib import Path

import numpy as np
from case_core.whu import SCENES, load_scene
from case_core.change_models import forests, predictions
from case_core.directional_metrics import evaluate


def run():
    forest = next(iter(forests().values()))
    scenes = {}
    for number in SCENES:
        scene = load_scene(number)
        masks = predictions(scene.old, scene.new, forest)
        scenes[str(number)] = {name: evaluate(mask, scene.change, scene.history,
                               scene.old.valid & scene.new.valid) for name, mask in masks.items()}
        print("完成", number, flush=True)
    result = dict(数据="WHU-CD 六个已使用的样区，供诊断，不能视为全新盲测", 森林=forest.label, 样区=scenes)
    Path("docs/whu-directional.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    run()
