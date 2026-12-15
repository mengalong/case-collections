"""训练随机森林并保存获选模型和验证报告。"""

import argparse
import json
import sys
from pathlib import Path

from case_core.forest_training import EXPERIMENTS, OBJECTIVES, SAMPLING_NAMES, ForestConfig, run_experiment
from case_core.oem_data import DATA_DIR, MULTICITY_TRAIN, MULTICITY_VALIDATION, TRAIN_TILES, VALIDATION_TILES
from case_core.segmentation import FEATURE_GROUPS


def main():
    defaults = ForestConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="OpenEarthMap 影像和标注的本地目录")
    parser.add_argument("--output-dir", type=Path, default=EXPERIMENTS, help="模型和报告的保存目录")
    parser.add_argument("--trees", type=int, default=defaults.trees, help="树的数量，默认 48")
    parser.add_argument("--depth", type=int, default=defaults.depth, help="最大树深，默认 15")
    parser.add_argument("--min-leaf", type=int, default=defaults.min_leaf, help="叶节点最少样本数，默认 3")
    parser.add_argument("--pixels-per-class", type=int, default=defaults.pixels_per_class, help="每张训练瓦片各类的采样上限，默认 600")
    parser.add_argument("--sampling", choices=SAMPLING_NAMES, default=defaults.sampling, help="采样策略，默认按瓦片给各类设上限")
    parser.add_argument("--class-weight", action="store_true", help="给样本数较少的类别更高权重")
    parser.add_argument("--seed", type=int, default=defaults.seed, help="采样和建树使用的随机种子，默认 42")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--compare", action="store_true", help="训练手动配置及三个单变量候选")
    modes.add_argument("--grid", action="store_true", help="自动比较所选特征的全部子集，默认尝试三组特征")
    parser.add_argument("--features", nargs="+", choices=FEATURE_GROUPS, help="在基础特征之上叠加特征组")
    parser.add_argument("--multicity", action="store_true", help="使用 50 张训练、14 张验证影像")
    parser.add_argument("--controls", action="store_true", help="对照原始巴黎随机森林与 FasterSeg")
    parser.add_argument("--holdout", action="store_true", help="完成选模后在休斯敦和帕卢复测")
    parser.add_argument("--objective", choices=OBJECTIVES, default="miou", help="按验证指标选模型")
    args = parser.parse_args()
    try:
        selected = args.features or (FEATURE_GROUPS if args.grid else ())
        config = ForestConfig(args.trees, args.depth, args.min_leaf, args.pixels_per_class,
                              args.sampling, args.class_weight, args.seed, tuple(g for g in FEATURE_GROUPS if g in selected))
        result = run_experiment(config, compare="features" if args.grid else args.compare, objective=args.objective,
                                training_tiles=MULTICITY_TRAIN if args.multicity else TRAIN_TILES,
                                validation_tiles=MULTICITY_VALIDATION if args.multicity else VALIDATION_TILES,
                                controls=args.controls, fasterseg=args.controls, holdout=args.holdout,
                                data_dir=args.data_dir, output_dir=args.output_dir,
                                progress=lambda step, total, message: print(f"[{step}/{total}] {message}", file=sys.stderr, flush=True))
    except (OSError, ValueError) as error:
        parser.exit(1, f"训练失败：{error}\n")
    report = json.loads((result / "report.json").read_text(encoding="utf-8"))
    print(json.dumps({"model": str(result / "forest.joblib"), "report": str(result / "report.json"),
                      "winner": report["winner"], "validation": report["experiments"][report["winner"]]["validation"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
