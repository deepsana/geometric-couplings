import argparse
import os
import subprocess
import sys

this_file = os.path.abspath(__file__)
scripts_folder = os.path.dirname(this_file)
project_folder = os.path.dirname(scripts_folder)
sys.path.insert(0, project_folder)

from geocouple import paths
from geocouple.config import load_experiment

# groups of experiments, in the order the paper needs them
# finished experiments are left out when the script runs so a group can list everything, done or not
# the names in brackets are the matching families in results.py
GROUPS = {
    # JetClass main table (main, like_for_like)
    "jetclass_main":  ["baseline", "full","full_200k", "adjacency_only", "full_edge_mlp", "degree_only", "curv_12", "frc_only", "orc_only"],
    # JetClass kNN graphs, which the diagnostic scored low (knn)
    "jetclass_knn": ["full_knn8", "degree_only_knn8", "full_knn7", "degree_only_knn7"],
    # JetClass with less training data (budget_10pct, budget_1pct)
    "jetclass_budget": ["baseline_10pct", "full_10pct", "degree_only_10pct",
                        "baseline_1pct", "full_1pct", "degree_only_1pct"],
    # JetClass add-one and drop-one ablations
    "jetclass_ablations": ["add_inject", "add_edge_bias", "add_value", "add_heat_bias", "add_heat_reg",
                           "drop_inject", "drop_edge_bias", "drop_value", "drop_heat_bias", "drop_heat_reg"],
    # JetNet main family (jetnet)
    "jetnet_main":["jetnet_baseline", "jetnet", "jetnet_degree_only", "jetnet_adjacency_only",
                    "jetnet_curv_12", "jetnet_frc_only", "jetnet_orc_only"],
    # JetNet add-one and drop-one ablations (jetnet_add, jetnet_drop)
    "jetnet_ablations": ["jetnet_add_inject", "jetnet_add_edge_bias", "jetnet_add_value", "jetnet_add_heat_bias",
                         "jetnet_add_heat_reg", "jetnet_drop_inject", "jetnet_drop_edge_bias", "jetnet_drop_value",
                         "jetnet_drop_heat_bias", "jetnet_drop_heat_reg", "jetnet_detach_t"],
    # JetNet, ParT without its own pair bias (jetnet_noU)
    "jetnet_noU": ["jetnet_noU_baseline", "jetnet_noU"],
    # JetNet on other graphs, for construction_ranking (radius 0.15 is jetnet / jetnet_degree_only)
    # needs the construction_ranking caches (scripts/build_cache.py) and the diagnostic table
    # (scripts/select_radius.py with constructions set)
    "jetnet_other_constructions": ["jetnet_full_r0p1", "jetnet_degree_only_r0p1", "jetnet_full_r0p25", "jetnet_degree_only_r0p25",
                   "jetnet_full_knn8", "jetnet_degree_only_knn8", "jetnet_full_kt", "jetnet_degree_only_kt",
                   "jetnet_full_complete", "jetnet_degree_only_complete"],
    # QM9 (qm9, qm9_beyond_degree_r*, qm9_mu)
    "qm9": ["qm9_baseline",
            "qm9_inject_r1p5", "qm9_inject_r1p8", "qm9_inject_r2p5", "qm9_inject_r3", "qm9_inject_r4",
            "qm9_degree_r1p5", "qm9_degree_r1p8", "qm9_degree_r2p5", "qm9_degree_r3", "qm9_degree_r4",
            "qm9_full_r1p8", "qm9_mu_baseline", "qm9_mu_inject_r1p8", "qm9_mu_degree_r1p8"],
    # QM9 with E2 only (the attention encoding)
    "qm9_edge":["qm9_edge_curv_r1p5", "qm9_edge_curv_r1p8", "qm9_edge_curv_r2p5", "qm9_edge_curv_r3", "qm9_edge_curv_r4",
    "qm9_edge_degree_r1p5", "qm9_edge_degree_r1p8", "qm9_edge_degree_r3", "qm9_edge_degree_r4","qm9_edge_degree_r2p5"],
    # JetSet (jetset)
    "jetset": ["jetset_baseline", "jetset", "jetset_degree_only", "jetset_adjacency_only", "jetset_orc_only","jetset_curv_12"],
    # clustering coefficient controls on every dataset
    "clustering": ["clustering_only","jetnet_clustering_only", "qm9_clustering_r1p5", "qm9_clustering_r1p8", "qm9_clustering_r2p5",
                   "qm9_clustering_r3", "qm9_clustering_r4","qm9_edge_clustering_r1p5", "qm9_edge_clustering_r1p8",
                   "qm9_edge_clustering_r2p5", "qm9_edge_clustering_r3", "qm9_edge_clustering_r4", "jetset_clustering_only"],
    # synthetic clouds
    "synthetic": ["synth_curvature_baseline", "synth_curvature", "synth_curvature_degree_only", "synth_curvature_adjacency_only",
                  "synth_beyond_clustering_baseline", "synth_beyond_clustering", "synth_beyond_clustering_degree_only",
                  "synth_beyond_clustering_adjacency_only","synth_degree_baseline", "synth_degree", "synth_degree_degree_only",
                  "synth_degree_adjacency_only","synth_null_baseline", "synth_null", "synth_null_degree_only", "synth_null_adjacency_only",
                  "synth_shapes_baseline", "synth_shapes", "synth_shapes_curv_12", "synth_shapes_degree_only", "synth_shapes_adjacency_only"],
}
# every experiment of every group
GROUPS["all"] = [name for group in GROUPS.values() for name in group]


def seeds_done(name):
    """
    Which seeds of an experiment already have a result file.

    :param name: experiment name
    :return: (seeds the config asks for, seeds that are done)
    """
    config = load_experiment(name)
    seeds = list(config["run"]["seeds"])
    done = [s for s in seeds if os.path.exists(os.path.join(paths.run_dir(name), f"seed{s}_result.json"))]
    return seeds, done


def main():
    """
    Read the command line, then train every experiment that still has seeds left.
    """
    parser = argparse.ArgumentParser(description="train several experiments one after another")
    parser.add_argument("names", nargs="*", help="experiment names from configs/experiments.yaml")
    parser.add_argument("--group", action="append", default=[], help=f"a named group: {', '.join(GROUPS)}")
    parser.add_argument("--force", action="store_true", help="train even if every seed already has a result")
    parser.add_argument("--dry-run", action="store_true", help="print what would run and stop")
    parser.add_argument("--list", action="store_true", help="print every group with the state of each experiment")
    args = parser.parse_args()

    # --list: print each group and how many seeds are done, then stop
    if args.list:
        for group, names in GROUPS.items():
            if group == "all":
                continue
            print(f"[{group}]")
            for name in names:
                try:
                    seeds, done = seeds_done(name)
                except KeyError as error:
                    print(f"  {name:30s} NOT IN experiments.yaml ({error})")
                    continue
                state = "done" if len(done) == len(seeds) else f"{len(done)}/{len(seeds)} seeds"
                print(f"  {name:30s} {state}")
        return

    # names from --group first, then names typed on the command line
    names = []
    for group in args.group:
        if group not in GROUPS:
            sys.exit(f"unknown group {group}; have: {', '.join(GROUPS)}")
        names.extend(GROUPS[group])
    names.extend(args.names)
    if not names:
        sys.exit("nothing to run so give experiment names or --group <name> (see --list)")

    # leave out experiments whose seeds are all done, unless --force
    to_run = []
    for name in names:
        seeds, done = seeds_done(name)
        if len(done) == len(seeds) and not args.force:
            print(f"skip {name}: seeds {done} done")
            continue
        print(f"queue {name}: seeds {seeds}, done {done}")
        to_run.append(name)

    if args.dry_run or not to_run:
        print(f"{len(to_run)} experiments would run" if args.dry_run else "nothing to run")
        return

    # run train.py once per experiment. check=True stops everything if one run fails
    for name in to_run:
        print(f"\n {name}", flush=True)
        subprocess.run([sys.executable, os.path.join(scripts_folder, "train.py"), name], cwd=project_folder, check=True)
    print("\nall done", flush=True)


if __name__ == "__main__":
    main()