"""The nuPlan scene cache with 16 s after the scene's token instead of the shipped 8 s, for the rollouts of 18 decisions. AlpaSim environment, CPU, 12 minutes on
32 cores, after fetch_nuplan_logs.py, from the repository root:

  python scripts/data/build_after160.py [--workers 32] [--scenes FILE]

Writes scenes/nuplan_after160/nuplan_test/, built by the simulator's own trajdata provider from raw/nuplan/test. The city maps are the shipped cache's, linked.
--scenes FILE builds only the scene ids listed there (a test).
"""
import argparse
import os
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from laosiji import paths  # noqa: E402

AFTER, BEFORE = 160, 30                                   # steps of 0.1 s after and before the token
VECTOR_MAP = dict(collate=False, incl_road_areas=True, incl_road_edges=True, incl_road_lanes=True, incl_traffic_signs=True, incl_wait_lines=True, keep_in_memory=True)


def devkit_types():
    """The logs pickle the camera calibration as the nuPlan devkit's list subclasses; these names are all that reading them takes."""
    types_ = types.ModuleType("nuplan.database.common.data_types")
    for name in ("Translation", "Rotation", "CameraIntrinsic"):
        setattr(types_, name, type(name, (list,), {"__module__": types_.__name__}))
    sys.modules.update({n: types.ModuleType(n) for n in ("nuplan", "nuplan.database", "nuplan.database.common")} | {types_.__name__: types_})


def main():
    from alpasim_runtime.config import UserSimulatorConfig
    from alpasim_runtime.scene_loader import trajdata_provider_config_to_params
    from omegaconf import OmegaConf
    from trajdata.dataset import UnifiedDataset
    from trajdata.dataset_specific.nuplan import nuplan_utils

    devkit_types()
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--scenes", type=Path)
    a = ap.parse_args()
    shipped, out = paths.data("scenes/nuplan"), paths.data("scenes/nuplan_after160")
    configs = shipped / "navtest/configs"
    ids = {f.stem for f in configs.glob("*.yaml")}
    ids = ids & set(a.scenes.read_text().split()) if a.scenes else ids
    (out / "nuplan_test").mkdir(parents=True, exist_ok=True)
    if not (out / "nuplan_test/maps").exists():
        (out / "nuplan_test/maps").symlink_to(shipped / "nuplan_test/maps")
    nuplan_utils.create_splits_logs = lambda: {"test": sorted({s.rsplit("-", 1)[0] for s in ids})}       # the only thing it would need the nuPlan devkit for
    td = dict(cache_location=str(out), desired_dt=0.1, load_vector_map=True, num_workers=a.workers, rebuild_cache=True, rebuild_maps=False, vector_map_params=VECTOR_MAP,
              dataset=dict(name="nuplan_test", data_dir=str(paths.data("raw/nuplan")),
                           extra_params=dict(asset_base_path=str(shipped), config_dir=str(configs), num_timesteps_after=AFTER, num_timesteps_before=BEFORE)))
    user = OmegaConf.merge(OmegaConf.structured(UserSimulatorConfig), {"scene_provider": {"trajdata": td}})
    params = trajdata_provider_config_to_params(OmegaConf.to_object(user.scene_provider.trajdata))
    kw = params["dataset_kwargs"]["nuplan_test"]
    kw["central_tokens_config"] = [c for c in kw["central_tokens_config"] if f"{c['logfile']}-{c['central_token']}" in ids]   # a scene id names its central token
    detected = nuplan_utils.NuPlanObject.get_detected_agents                                                                  # the shipped cache holds vehicles only
    nuplan_utils.NuPlanObject.get_detected_agents = lambda self, t: (lambda d: d[d.category_name == "vehicle"].reset_index(drop=True))(detected(self, t))
    print(f"built {UnifiedDataset(**params, require_map_cache=False, verbose=True).num_scenes()} scenes", flush=True)


if __name__ == "__main__":
    main()
