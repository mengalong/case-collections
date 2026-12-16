"""界面与命令行共同使用的固定规模实验。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from dataclasses import replace

from . import forest_training as ft
from .auto_feedback import mine
from .scale_data import DATA, ROOT, external, training, verify
from .oem_data import MULTICITY_VALIDATION
from scripts.compare_shanghai import compare

CONFIG = ft.SCALE_CONFIG
PAIR = "V4.6 综合策略"
AUTO = "V4.7 自动反馈"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def execute(sizes, feedback=False, progress=lambda i, n, s: print(f"{i}/{n} {s}", flush=True)):
    sizes = sorted(set(sizes))
    if not sizes or (feedback and 50 not in sizes):
        raise ValueError("请选择规模，自动纠错要求包含 50 张组")
    for size in sizes:
        training(size)
    verify(external())
    ROOT.mkdir(parents=True, exist_ok=True)
    runs = []
    with TemporaryDirectory(dir=ROOT) as temp:
        scratch = Path(temp)

        def run(size, auto=False):
            label = "自动反馈" if auto else f"{size} 张"

            def notify(i, n, msg):
                progress(i, n, f"{label} · {msg}")

            path = ft.run_experiment(
                replace(CONFIG, feedback=auto),
                compare="v4-pair",
                objective="building_f1",
                training_tiles=training(size),
                validation_tiles=MULTICITY_VALIDATION,
                data_dir=DATA,
                holdout=True,
                benchmark="auto" if auto else "scale",
                scratch=scratch,
                feedback_dir=scratch / "feedback",
                progress=notify,
            )
            compare(path, progress=lambda msg: notify(1, 1, msg))
            verify(external())
            runs.append(path)
            notify(1, 1, f"评估完成 · {path.name}")
            return path

        for size in sizes:
            source = run(size)
            if feedback and size == 50:
                record = read(source / "report.json")["experiments"][PAIR]
                model = ft.load_experiment(source / record["model_file"])
                mine(model, CONFIG, DATA, scratch / "feedback", progress)
                run(50, True)
    return runs
