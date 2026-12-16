"""独立加载保存的 V4.6 模型，复测三组影像并逐项对照 Dot 记录。"""

import argparse
import json
from tempfile import TemporaryDirectory
from pathlib import Path
import math

from case_core.forest_training import _validate, load_experiment
from case_core.fasterseg import TEST_DIR, TEST_TILES
from case_core.scale_data import DATA, MANIFEST, digest, pairs, external, verify, training
from case_core.oem_data import MULTICITY_VALIDATION
from case_core.scale_experiment import PAIR, AUTO, read
from scripts.compare_shanghai import evaluate


def verify_run(run, tolerance, register=False):
    report = read(run / "report.json")
    size = len(report["training_tiles"])
    if (
        tuple(report["training_tiles"]) != training(size)
        or tuple(report["validation_tiles"]) != MULTICITY_VALIDATION
    ):
        raise ValueError("训练或验证集与固定清单不同")
    if any(
        report["data_sha256_image_then_label"][tile] != MANIFEST["sha256_image_then_label"][tile]
        for tile in training(size) + MULTICITY_VALIDATION
    ):
        raise ValueError("训练报告的数据摘要与固定清单不一致")
    verify(pairs(size))
    verify(external())
    reference = read(Path(__file__).resolve().parents[1] / "case_core" / "scale_reference.json")
    expected = reference["scale"][str(size)]
    if report["experiments"][PAIR]["config"] != expected["same_config"]:
        raise ValueError("模型配置与历史对照不同")
    if register and (
        report.get("benchmark")
        or report["feedback"]
        or report["experiments"][PAIR]["samples"] != expected["training_regions"]
    ):
        raise ValueError("仅对原始无反馈的规模实验补登，正式实验会自动入库")
    shanghai = evaluate(run)
    errors = []
    for name in [PAIR, AUTO] if AUTO in report["experiments"] else [PAIR]:
        model = load_experiment(run / report["experiments"][name]["model_file"])
        val, _ = _validate(model, DATA, MULTICITY_VALIDATION, print)
        test, _ = _validate(model, TEST_DIR, TEST_TILES, print)
        for key, actual in (("validation", val), ("holdout", test), ("shanghai", shanghai[name]["summary"])):
            target = expected[key]
            if name == AUTO:
                target = reference["feedback"][key][name]
                target = target.get("summary", target)
            print(f"{size} 张 · {name} · {key} · 建筑 F1 {actual['building_f1']:.4%}")
            for metric, ref in target.items():
                score = actual[metric]
                if score != ref and (
                    ref is None or score is None or not math.isclose(score, ref, abs_tol=tolerance, rel_tol=0)
                ):
                    errors.append(f"{name} {key} {metric} {score} vs {ref}")
    if errors:
        raise ValueError("指标超出允许误差\n" + "\n".join(errors))
    if register:
        snapshot = dict(
            validation=val,
            holdout=test,
            shanghai=shanghai[PAIR]["summary"],
            training_regions=report["experiments"][PAIR]["samples"],
            max_sampled_regions_per_tile=expected.get("max_sampled_regions_per_tile"),
            report_sha256=digest(run / "report.json"),
        )
        with TemporaryDirectory(dir=run) as tmp:
            stage = Path(tmp) / "scale-evaluation.json"
            stage.write_text(json.dumps(snapshot, ensure_ascii=False, allow_nan=False), encoding="utf-8")
            stage.replace(run / stage.name)
    print(f"{run.name} 全部汇总指标与历史记录一致（绝对误差上限 {tolerance}）")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--tolerance", type=float, default=1e-8)
    parser.add_argument("--register", action="store_true", help="为旧实验单独保存已复测的三组分数")
    args = parser.parse_args()
    for path in args.runs:
        verify_run(path, args.tolerance, args.register)
