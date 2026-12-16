"""训练固定规模系列，并在同一验证集、留出集和上海应用集上评估。"""

import argparse
from case_core.scale_data import SIZES
from case_core.scale_experiment import execute

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, choices=SIZES, default=[50])
    parser.add_argument("--feedback", action="store_true", help="额外执行 50 张自动反馈对照")
    args = parser.parse_args()
    for path in execute(args.sizes, args.feedback):
        print(path)
