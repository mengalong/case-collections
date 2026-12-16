"""训练随机森林并保存获选模型和验证报告。"""

import argparse
import json
import sys
from pathlib import Path

from case_core.forest_training import EXPERIMENTS, OBJECTIVES, SAMPLING_NAMES, ForestConfig, run_experiment
from case_core.forest_v4 import DEFAULT_WEIGHTS, STRATEGIES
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
    modes.add_argument("--building-grid", action="store_true", help="对比像素基线、困难样本、OBIA 和两者组合，默认按建筑 F1 选模")
    modes.add_argument("--v4", action="store_true", help="比较 V4 区域基线、各单项和组合，默认使用全部策略")
    parser.add_argument("--strategies", nargs="+", choices=STRATEGIES, help="指定 V4 策略组合")
    parser.add_argument("--pair-only", action="store_true", help="V4 只对比基线与所选组合，可选反馈对照")
    parser.add_argument("--error-weights", nargs=5, type=float, default=DEFAULT_WEIGHTS, help="五类错分权重，顺序见训练文档")
    parser.add_argument("--feedback", action="store_true", help="额外训练使用本地人工纠错库的对照模型")
    parser.add_argument("--feedback-weight", type=float, default=4., help="人工纠错区域的权重")
    parser.add_argument("--hard-mining", action="store_true", help="按训练瓦片交叉预测，加权建筑漏检与误报")
    parser.add_argument("--obia", action="store_true", help="以 SLIC 超像素区域为单位训练与分类")
    parser.add_argument("--region-size", type=int, default=14, help="超像素目标边长，单位为像素，默认 14")
    parser.add_argument("--features", nargs="+", choices=FEATURE_GROUPS, help="在基础特征之上叠加特征组")
    parser.add_argument("--multicity", action="store_true", help="使用 50 张训练、14 张验证影像")
    parser.add_argument("--controls", action="store_true", help="对照原始巴黎随机森林与 FasterSeg")
    parser.add_argument("--holdout", action="store_true", help="完成选模后在休斯敦和帕卢复测")
    parser.add_argument("--objective", choices=OBJECTIVES, help="按验证指标选模型")
    args = parser.parse_args()
    if (args.feedback or args.strategies or args.pair_only) and not args.v4:
        parser.error("--strategies、--pair-only、--feedback 仅适用于 --v4")
    try:
        selected = args.features or (FEATURE_GROUPS if args.grid or args.building_grid or args.v4 else ())
        compare = "building" if args.building_grid else ("features" if args.grid else args.compare)
        strategies = ()
        if args.v4:
            compare = "v4-pair" if args.pair_only else "v4"
            strategies = tuple(k for k in STRATEGIES if k in (args.strategies or STRATEGIES))
        objective = args.objective or ("building_f1" if args.building_grid or args.v4 else "miou")
        if (args.obia or args.building_grid or args.v4) and not 6 <= args.region_size <= 48:
            parser.error("--region-size 必须在 6 到 48 之间")
        config = ForestConfig(args.trees, args.depth, args.min_leaf, args.pixels_per_class,
                              args.sampling, args.class_weight, args.seed, tuple(g for g in FEATURE_GROUPS if g in selected),
                              args.hard_mining or args.building_grid, args.region_size if args.obia or args.building_grid or args.v4 else 0,
                              strategies, tuple(args.error_weights), args.feedback, args.feedback_weight)
        result = run_experiment(config, compare=compare, objective=objective,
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
