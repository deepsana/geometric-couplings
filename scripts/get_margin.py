import glob
import json
import math
import os
import sys
from datetime import date

# add the project folder to the import path so `import geocouple` works
project_folder = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_folder)

from geocouple.config import load_experiment, run_settings

# the only experiments this script may read. all are baselines (no encoding)
# do not add other names. the margin must be fixed before we see any score of a model with an encoding
ALLOWED = ["baseline", "jetnet_baseline", "jetset_baseline", "qm9_baseline"]

# which score to read from result["test"] for each experiment
SCORE_KEY = {
    "baseline": "accuracy",
    "jetnet_baseline": "accuracy",
    "jetset_baseline": "auroc_macro",
    "qm9_baseline": "mae",
}


def round_one_significant_figure(value):
    """
    Round a number so only its first nonzero digit is kept.

    Examples: 0.00347 -> 0.003,   0.0186 -> 0.02,   42.0 -> 40.0
    """
    if value == 0:
        return 0.0
    # position of the first nonzero digit. for 0.00347, log10 is about -2.46 and floor gives -3
    exponent = math.floor(math.log10(abs(value)))
    # round to that many decimal places. a negative count rounds to tens, hundreds and so on
    return round(value, -exponent)


def standard_deviation(values):
    """
    Mean and sample standard deviation of a list (divides by n - 1). Needs at least 2 values.
    """
    mean = sum(values) / len(values)
    variance = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return mean, math.sqrt(variance)


def main():
    # one experiment from the command line, or all of ALLOWED
    if len(sys.argv) > 1:
        requested = sys.argv[1]
        if requested not in ALLOWED:
            print(f"refused: {requested!r} is not a baseline experiment.")
            print(f"this script reads only {ALLOWED} so that no encoded")
            print("model's score is seen before the margin is fixed.")
            sys.exit(1)
        names = [requested]
    else:
        names = ALLOWED

    today = date.today().isoformat()

    for name in names:
        config = load_experiment(name)
        out_dir = run_settings(config)["out"]

        # each finished seed writes a file like seed0_result.json
        result_files = sorted(glob.glob(os.path.join(out_dir, "seed*_result.json")))

        # a standard deviation needs at least 2 seeds
        if len(result_files) < 2:
            print(f"{name}: {len(result_files)} finished seed(s) in {out_dir}, "
                  "need at least 2 for a standard deviation. skipped.")
            continue

        # list of (file name, test score)
        key = SCORE_KEY[name]
        scores = []
        for result_file in result_files:
            with open(result_file) as handle:
                result = json.load(handle)
            # a seed with no test score yet is left out
            if "test" not in result:
                print(f"{name}: {os.path.basename(result_file)} has no test entry -- skipped that seed.")
                continue
            scores.append((os.path.basename(result_file), float(result["test"][key])))

        # check again, since some seeds may have been left out
        if len(scores) < 2:
            print(f"{name}: fewer than 2 seeds with a test score. skipped.")
            continue

        values = [score for _, score in scores]
        mean, spread = standard_deviation(values)
        delta = round_one_significant_figure(2.0 * spread)

        print(f"\n{name}  ({key}, {len(values)} seeds)")
        for filename, score in scores:
            print(f"  {filename}: {score:.6f}")
        print(f"mean {mean:.6f} across seed SD {spread:.6f}")
        print(f"delta = 2 x SD rounded to one significant figure = {delta}")

        # text to paste into configs/base.yaml and the rules
        print("put into configs/base.yaml next to the margin:")
        print(f"pre-stated rule (2 * baseline seed SD = {2.0 * spread:.6f} -> {delta}),")
        print("# before any encoded model was scored.")
        print("in app:rules:")
        print(f" The margin equals twice the across-seed standard deviation"
              f" of the baseline's score, rounded to one significant figure"
              f" ({2.0 * spread:.6f} to {delta}, fixed {today}, before any"
              f" model with an encoding was scored).")


if __name__ == "__main__":
    main()
