import argparse
import json
import os
import subprocess
import sys

this_file = os.path.abspath(__file__)
scripts_folder = os.path.dirname(this_file)
project_folder = os.path.dirname(scripts_folder)
sys.path.insert(0, project_folder)
sys.path.insert(0, scripts_folder)

from geocouple import paths
from geocouple.config import load_experiment
from train_many import GROUPS, seeds_done


def state_of(name):
    """
    Figure out whether an experiment is ready to be ablated and if not why

    name: the experiment name
    returns: (reason, seeds)
        reason is a short string saying why it cant or doesnt need to run or None if it's ready to go
        seeds is the list of seeds config asks for
    """
    config = load_experiment(name)
    seeds = list(config["run"]["seeds"])

    if not config["model"].get("encodings"):
        return "no encodings", seeds

    asked, done = seeds_done(name)
    if len(done) < len(asked):
        return f"trained {len(done)}/{len(asked)} seeds", seeds

    # check whether a summary file already exists and already covers every seed
    summary_file = os.path.join(paths.run_dir(name), "zero_ablation_summary.json")
    if os.path.exists(summary_file):
        with open(summary_file) as handle:
            summary = json.load(handle)
        missing = [s for s in seeds if f"seed{s}" not in summary]
        if not missing:
            return "ablated", seeds
        return None, seeds

    return None, seeds


def main():
    parser = argparse.ArgumentParser(description="zero-ablate several experiments one after another")
    parser.add_argument("names", nargs="*", help="experiment names from configs/experiments.yaml")
    parser.add_argument("--group", action="append", default=[], help=f"a named group: {', '.join(GROUPS)}")
    parser.add_argument("--force", action="store_true", help="run even if the summary already holds every seed")
    parser.add_argument("--dry-run", action="store_true", help="print what would run and stop")
    parser.add_argument("--list", action="store_true", help="print every group with the state of each experiment")
    args = parser.parse_args()

    # --list: just print the state of everything and quit
    if args.list:
        for group, names in GROUPS.items():
            if group == "all":
                continue
            print(f"[{group}]")
            for name in names:
                try:
                    reason, seeds = state_of(name)
                except KeyError as error:
                    print(f"  {name:30s} NOT IN experiments.yaml ({error})")
                    continue
                print(f"  {name:30s} {reason or 'ready'}")
        return

    # build full list of names-- everything from the groups then explicit names
    names = []
    for group in args.group:
        if group not in GROUPS:
            sys.exit(f"unknown group {group}; have: {', '.join(GROUPS)}")
        names.extend(GROUPS[group])
    names.extend(args.names)
    if not names:
        sys.exit("nothing to run: give experiment names or --group <name> (see --list)")

    # which ones actually need to run
    to_run = []
    for name in names:
        reason, seeds = state_of(name)
        if reason == "ablated" and args.force:
            reason = None  # --force overrides "already done" but not the other reasons
        if reason:
            print(f"skip {name}: {reason}")
            continue
        print(f"queue {name}: seeds {seeds}")
        to_run.append(name)

    if args.dry_run or not to_run:
        print(f"{len(to_run)} experiments would run" if args.dry_run else "nothing to run")
        return

    # run one at a time --check=True means a failure raises and stops the chain
    for name in to_run:
        print(f"\n{name}", flush=True)
        subprocess.run([sys.executable, os.path.join(scripts_folder, "zero_ablation.py"), name], cwd=project_folder, check=True)
    print("\nall done", flush=True)


if __name__ == "__main__":
    main()
