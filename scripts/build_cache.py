import os
import sys
import time

# add the project folder to the import path so `import geocouple` works
this_file = os.path.abspath(__file__)
scripts_folder = os.path.dirname(this_file)
project_folder = os.path.dirname(scripts_folder)
sys.path.insert(0, project_folder)

from geocouple import paths
from geocouple.config import load_config
from geocouple.data.cache import build_curvature_file
from geocouple.data.sources import list_source_files, short_name


def main():
    """
    Build the curvature files for every job (splits x graphs) in the config.
    """
    pipeline_config = load_config(paths.PIPELINE_CONFIG)
    settings = pipeline_config["build_cache"]

    # read the radius from base.yaml so the cache and the model use the same one
    base_config = load_config(paths.BASE_CONFIG)
    base_radius = float(base_config["model"]["radius"])
    print(f"JetClass radius {base_radius} (configs/base.yaml model.radius)")

    for job in settings["jobs"]:
        graph_type = job.get("graph", "radius")

        # one (radius, k, kt) per graph to build
        # every file saves the radius, but only the radius graph uses it
        settings_per_graph = []
        if graph_type == "knn":
            for k in job["ks"]:
                settings_per_graph.append((base_radius, int(k), None))
        elif graph_type == "complete":
            settings_per_graph.append((base_radius, None, None))
        elif graph_type == "kt":
            for kt in job["kt"]:
                settings_per_graph.append((base_radius, None, dict(kt)))
        else:
            # radius graph. radii: null means the radius from base.yaml
            radii = job.get("radii")
            if not radii:
                radii = [base_radius]
            for radius in radii:
                settings_per_graph.append((float(radius), None, None))

        for split in job["splits"]:
            # a split with no folder is left out
            try:
                root_dir, pattern, max_events = paths.split_location(split)
            except FileNotFoundError as error:
                print(f"skip {split}: {error}")
                continue
            files = list_source_files(root_dir, pattern)

            for radius, k, kt in settings_per_graph:
                out_dir = paths.cache_dir(split, radius, graph_type, k, kt)
                print(f"{split} {paths.graph_folder(radius, graph_type, k, kt)}: {len(files)} files from {root_dir}/{pattern}, max_events={max_events} -> {out_dir}")

                # one curvature file per source file
                for i, source_file in enumerate(files):
                    # same name as the source file, ending in .h5 (e.g. /data/train/HToBB_000.root -> HToBB_000.h5)
                    out_path = os.path.join(out_dir, short_name(source_file))

                    # build the file and time it
                    start_time = time.time()
                    build_curvature_file(source_file, out_path, radius, max_events=max_events, with_orc=settings["with_orc"],
                                         alpha=settings["alpha"], method=settings["orc_method"], workers=settings["workers"],
                                         overwrite=settings["overwrite"], graph_type=graph_type, k=k, kt=kt)
                    elapsed = time.time() - start_time

                    print(f"[{split} {paths.graph_folder(radius, graph_type, k, kt)} {i + 1}/{len(files)}] {out_path}  {elapsed:.0f}s", flush=True)


if __name__ == "__main__":
    main()