"""Scene generator (plan_coupled_phase0.md §1): object instance + hidden properties + obstacles + placement slot.

One seed → one list of scenes. No scene is inspected, filtered or resampled after simulation; the only rejection is
geometric and happens here, before any simulation (a neighbour may not overlap the pick or the slot footprint).
Object instances are unique per scene (family × length scale × hidden properties); the train/test split is by instance.

Usage:
  python3 -m envs.coupled_carry.scene --n 6 --out data/coupled/pilot_scenes.json            # frozen seed (needs FROZEN)
  python3 -m envs.coupled_carry.scene --n 4 --seed 1 --dev --out data/coupled/dev_scenes.json
"""
import argparse, itertools, json, pathlib
import numpy as np
from . import config as C
from . import families


def _u(rng, r):
    return float(rng.uniform(r[0], r[1]))


def _overlap(c1, h1, c2, h2, margin):
    return all(abs(c1[i] - c2[i]) < h1[i] + h2[i] + margin for i in (0, 1))


def generate(n, seed, ranges=None, test_fraction=0.3, skip=0):
    """n scenes after the first `skip` scenes of the stream (owner 2026-11-13: the full run skips the 6 pilot scenes;
    scene ids keep their stream index; the train/test split is drawn over the returned scenes only)."""
    R = ranges or C.SCENE_RANGES
    rng = np.random.default_rng(seed)
    cells = list(itertools.product(families.FAMILIES, C.BANDS["mass"], C.BANDS["friction"], C.BANDS["com"]))   # 72
    order = rng.permutation(len(cells))
    scenes = []
    for i in range(skip + n):
        fam, mb, fb, cb = cells[order[i % len(cells)]]
        scale = _u(rng, R["scale"])
        geom = families.build(fam, scale)
        hidden = {"mass": round(_u(rng, C.BANDS["mass"][mb]), 4), "mu": round(_u(rng, C.BANDS["friction"][fb]), 4),
                  "com_frac": round(_u(rng, C.BANDS["com"][cb]), 4)}
        pick = [_u(rng, R["pick_xy"][0]), _u(rng, R["pick_xy"][1])]
        goal = [_u(rng, R["goal_xy"][0]), _u(rng, R["goal_xy"][1])]
        half = geom["half"]
        obstacles = []
        # placement slot: two end stops along the object's long axis
        cx = _u(rng, R["slot_clear_x"])
        bh = R["slot_block_height"]
        for sgn in (-1, 1):
            obstacles.append({"name": f"slot_{'m' if sgn < 0 else 'p'}", "kind": "slot",
                              "pos": [goal[0] + sgn * (half[0] + cx + 0.01), goal[1], bh / 2], "half": [0.01, 0.04, bh / 2]})
        # shelf edge: a board over the +x side of the carry corridor
        if rng.random() < R["p_shelf"]:
            ex, us, sz = _u(rng, R["shelf_edge_x"]), float(rng.random()), _u(rng, R["shelf_bottom_z"])
            # owner D7: every point of the board is ≥ shelf_min_dist from the pick and the goal along the path (y)
            hy = min(R["shelf_half_y"], 0.5 * (goal[1] - pick[1] - 2 * R["shelf_min_dist"]))
            assert hy >= 0.004, "pick and goal too close for a shelf"
            lo, hi = pick[1] + R["shelf_min_dist"] + hy, goal[1] - R["shelf_min_dist"] - hy
            sy = lo + us * (hi - lo)
            obstacles.append({"name": "shelf", "kind": "shelf", "pos": [ex + 0.15, sy, sz + 0.01], "half": [0.15, hy, 0.01]})
        # neighbour objects: static boxes on the table, kept clear of the pick and slot footprints
        keep_out = [((pick[0], pick[1]), (half[0] + 0.02, half[1] + 0.045)), ((goal[0], goal[1]), (half[0] + cx + 0.04, max(half[1], 0.04) + 0.045))]
        n_nb = int(rng.choice(R["n_neighbors"]))
        k = tries = 0
        while k < n_nb and tries < 200:
            tries += 1
            hx, hy = _u(rng, R["neighbor_half_xy"]), _u(rng, R["neighbor_half_xy"])
            h = _u(rng, R["neighbor_height"])
            c = (_u(rng, R["neighbor_x"]), _u(rng, R["neighbor_y"]))
            if any(_overlap(c, (hx, hy), kc, kh, 0.0) for kc, kh in keep_out):
                continue
            if any(o["kind"] == "neighbor" and _overlap(c, (hx, hy), o["pos"], o["half"], 0.005) for o in obstacles):
                continue
            obstacles.append({"name": f"nb{k}", "kind": "neighbor", "pos": [c[0], c[1], h / 2], "half": [hx, hy, h / 2]})
            k += 1
        scenes.append({"scene_id": f"s{i:03d}", "object_id": f"{fam}_{mb}_{fb}_{cb}_{i:03d}", "family": fam, "scale": round(scale, 4),
                       "bins": {"mass": mb, "friction": fb, "com": cb}, "hidden": hidden,
                       "f_frag": dict(C.F_FRAG[fam]), "pick_xy": pick, "goal_xy": goal, "obstacles": obstacles})
    scenes = scenes[skip:]
    # split by object instance (= by scene here), stratified by family
    for fam in families.FAMILIES:
        idx = [i for i, s in enumerate(scenes) if s["family"] == fam]
        test = set(rng.permutation(idx)[: int(round(test_fraction * len(idx)))].tolist())
        for i in idx:
            scenes[i]["split"] = "test" if i in test else "train"
    return scenes


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--skip", type=int, default=0, help="skip the first scenes of the stream (6 = the pilot scenes)")
    ap.add_argument("--dev", action="store_true", help="development scenes: any seed except the frozen generator seed")
    a = ap.parse_args(argv)
    if a.dev:
        assert a.seed is not None and a.seed != C.GENERATOR_SEED, "dev scenes must not use the frozen generator seed"
    else:
        assert C.FROZEN, "config.py is not frozen: only --dev scenes may be generated"
        assert a.seed in (None, C.GENERATOR_SEED), "pilot / full-run scenes use the frozen generator seed"
    seed = C.GENERATOR_SEED if a.seed is None else a.seed
    scenes = generate(a.n, seed, skip=a.skip)
    out = pathlib.Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"config_version": C.CONFIG_VERSION, "frozen": C.FROZEN, "seed": seed, "skip": a.skip, "dev": a.dev,
                               "ranges": C.SCENE_RANGES, "bands": C.BANDS, "scenes": scenes}, indent=1))
    print(f"wrote {len(scenes)} scenes to {out} (seed {seed}, {'dev' if a.dev else 'frozen'})")


if __name__ == "__main__":
    main()
