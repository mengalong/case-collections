"""训练随机森林并保存获选模型和验证报告。"""

import argparse
import json
import sys
from pathlib import Path

from case_core.forest_training import EXPERIMENTS, OBJECTIVES, SAMPLING_NAMES, ForestConfig, run_experiment
from case_core.oem_data import DATA_DIR


def main():
    defaults = ForestConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="巴黎影像和标注的本地目录")
    parser.add_argument("--output-dir", type=Path, default=EXPERIMENTS, help="模型和报告的保存目录")
    parser.add_argument("--trees", type=int, default=defaults.trees, help="树的数量，默认 48")
    parser.add_argument("--depth", type=int, default=defaults.depth, help="最大树深，默认 15")
    parser.add_argument("--min-leaf", type=int, default=defaults.min_leaf, help="叶节点最少样本数，默认 3")
    parser.add_argument("--pixels-per-class", type=int, default=defaults.pixels_per_class, help="每张训练瓦片各类的采样上限，默认 600")
    parser.add_argument("--sampling", choices=SAMPLING_NAMES, default=defaults.sampling, help="采样策略，默认按瓦片给各类设上限")
    parser.add_argument("--class-weight", action="store_true", help="给样本数较少的类别更高权重")
    parser.add_argument("--seed", type=int, default=defaults.seed, help="采样和建树使用的随机种子，默认 42")
    parser.add_argument("--compare", action="store_true", help="训练手动配置及三个单变量候选")
    parser.add_argument("--objective", choices=OBJECTIVES, default="miou", help="按验证 mIoU 或建筑 F1 选模型")
    args = parser.parse_args()
    try:
        config = ForestConfig(args.trees, args.depth, args.min_leaf, args.pixels_per_class,
                              args.sampling, args.class_weight, args.seed)
        result = run_experiment(config, compare=args.compare, objective=args.objective,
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
