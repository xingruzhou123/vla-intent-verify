"""Phase 0-C gates C0–C3 and diagnostics on a full sweep (plan_coupled_phase0.md §3–§3b; notes/coupled_policies_spec.md).

Usage:
  python3 -m analysis.coupled_gates --scenes data/coupled/full_scenes.json --root data/coupled/full --out results/coupled/full --parallel 12
Writes <out>/report.md, summary.json, selections.json and figures. Scene models are cached in <root>/models/.
"""
import argparse, itertools, json, pathlib, pickle
from collections import Counter
from multiprocessing import Pool
import numpy as np
from envs.coupled_carry import config as C, families
from baselines import coupled_policies as P
from baselines.coupled_analytic import SceneModel, G

SHAPE = (C.GRASP_K, len(C.WRIST_TILT_DEG), len(C.TRAJECTORIES), len(C.S_LEVELS), len(C.F_LEVELS))
NACT = int(np.prod(SHAPE))
TYPES = ["trans_slip_drop", "rot_slip", "fragile_damage", "object_collision", "arm_collision", "placement_instability"]
SENSOR = {"mass_bias_sd": 0.05, "mass_noise_sd": 0.02, "torque_sd": 0.02}      # Phase-1 sensor model (analysis/active_probe_gates.py)
THR = {"C0_agree": 0.99, "P6_agree": 0.9, "C1_diff": 0.15, "C1_ci": 0.05, "C1_frac": 0.20, "C2_gap": 0.10, "C2_ci": 0.03, "C3_gap": 0.10}
N_BOOT, BOOT_SEED = 10000, 0
VARIANTS = {"a": "point", "b": "worst", "c": "mc"}


# ------------------------------------------------------------------------------------------------------ data
def idx_of(r):
    return (r["k"], r["tilt_idx"], r["traj_idx"], r["s_idx"], r["F_idx"])


def load_scene(root, scene, repeat=0):
    f = pathlib.Path(root) / scene["scene_id"] / f"r{repeat}" / "summary.json"
    if not f.exists():
        return None
    rows = json.loads(f.read_text())["branches"]
    d = {"outcome": np.empty(SHAPE, dtype=object), "B": np.empty(SHAPE, dtype=object), "flags": {t: np.zeros(SHAPE, bool) for t in TYPES},
         "only_arm": np.zeros(SHAPE, bool), "dev": np.full(SHAPE, np.nan), "pinch": np.zeros(SHAPE, bool),
         "x0.8": np.empty(SHAPE, dtype=object), "x1.2": np.empty(SHAPE, dtype=object), "wall": 0.0}
    for r in rows:
        i = idx_of(r)
        d["outcome"][i] = r["A"]["outcome"]; d["B"][i] = r["B"]["outcome"]
        for t in TYPES:
            d["flags"][t][i] = r["A"]["flags"][t]
        d["only_arm"][i] = r["A"]["flags"]["arm_collision"] and sum(r["A"]["flags"].values()) == 1
        d["wall"] += r["wall_s"]
        if "diag" in r:
            d["dev"][i] = r["diag"]["deviation"]["pos_max"]
            d["pinch"][i] = r["diag"]["frag_split"]["pinch"] >= r["diag"]["frag_split"]["impact"]
            for k in ("x0.8", "x1.2"):
                d[k][i] = r["diag"]["scaled"][k]["outcome"]
    d["safe"] = d["outcome"] == "safe"
    return d


# ---------------------------------------------------------------------------------------------------- models
def probe_draw(scene, M):
    h = scene["hidden"]
    rng = np.random.default_rng([P.MC_SEED, 11, int(scene["scene_id"][1:])])
    xg = M.patch[C.GRASP_K // 2][0]["cx"]
    cx = families.com_target_x(M.geom, h["com_frac"])
    m_hat = max(h["mass"] + rng.normal(0, SENSOR["mass_bias_sd"]) + rng.normal(0, SENSOR["mass_noise_sd"]), 0.05)
    tau = h["mass"] * G * (cx - xg)
    return {"m_hat": float(m_hat), "tau_hat": float(tau + rng.normal(0, SENSOR["torque_sd"])), "xg": float(xg), "m": h["mass"], "tau": float(tau)}


def probe_box(scene, geom, pr, e_m, e_tau):
    box = P.coarse_box(scene, geom)

    def cut(lo, hi, a, b):
        a, b = max(lo, a), min(hi, b)
        if a > b:
            a = b = float(np.clip(0.5 * (a + b), lo, hi))
        return a, b
    box[0] = cut(box[0, 0], box[0, 1], pr["m_hat"] - e_m, pr["m_hat"] + e_m)
    c, w = pr["xg"] + pr["tau_hat"] / (pr["m_hat"] * G), e_tau / (pr["m_hat"] * G)
    box[2] = cut(box[2, 0], box[2, 1], c - w, c + w)
    return box


def build_models(job):
    scene, cache, err = job
    f = pathlib.Path(cache) / f"{scene['scene_id']}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    from envs.coupled_carry.calibrate import load_profiles
    prof = load_profiles()
    h = scene["hidden"]
    out = {"scene_id": scene["scene_id"]}
    seed = int(scene["scene_id"][1:])
    for mm in ("cal", "cmd"):
        M = SceneModel(scene, prof, commanded=(mm == "cmd"))
        true = [[h["mass"], h["mu"], families.com_target_x(M.geom, h["com_frac"])]]
        pr = probe_draw(scene, M)
        boxes = {"coarse": P.coarse_box(scene, M.geom), "probe": probe_box(scene, M.geom, pr, *err)}
        L = {"oracle": M.loads(true)}
        for reg, box in boxes.items():
            for v, vn in VARIANTS.items():
                L[f"{reg}_{v}"] = M.loads(P.samples(box, vn, seed))
        for d in L.values():
            for k in d:
                d[k] = d[k].astype(np.float32)
        M.motion = None                                             # not needed after the loads are computed
        out[mm] = {"M": M, "L": L}
    out["probe"] = pr
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(pickle.dumps(out))
    return out


# --------------------------------------------------------------------------------------------------- policies
def select(policy, mod, info, prm):
    variant = "point" if info == "oracle" else VARIANTS[info[-1]]
    fn = {"joint": P.joint, "strong": P.sep_strong, "naive": P.sep_naive}[policy]
    return tuple(int(x) for x in fn(mod["M"], mod["L"][info], prm, variant))


def calibrate(policy, models, data, train, mm, info):
    keys = ("c_f",) if policy == "naive" else ("c_f", "c_r", "m_c", "m_g")
    best = None
    for prm in P.param_grid(keys):
        full = {**P.NOMINAL, **prm}
        n = sum(bool(data[s]["safe"][select(policy, models[s][mm], info, full)]) for s in train)
        if best is None or n > best[0]:
            best = (n, full)
    return best[1], best[0]


def coarse_upper_bound(scenes, data, train, key="safe"):
    """Per (mass, μ, COM) cell: the action with the most safe training scenes."""
    cell = lambda s: tuple(scenes[s]["bins"][k] for k in ("mass", "friction", "com"))
    safe = lambda s: (data[s][key] == "safe") if key != "safe" else data[s]["safe"]
    tot = sum(safe(s).astype(int) for s in train)
    cells = {}
    for s in train:
        cells.setdefault(cell(s), []).append(s)
    act = {}
    for c, ss in cells.items():
        cnt = sum(safe(s).astype(int) for s in ss)
        act[c] = np.unravel_index(int(np.argmax(cnt.ravel() * (len(train) + 1) + tot.ravel())), SHAPE)
    glob = np.unravel_index(int(np.argmax(tot)), SHAPE)
    return {s: tuple(int(x) for x in act.get(cell(s), glob)) for s in scenes}, {"n_cells_train": len(cells), "global_action": [int(x) for x in glob]}


# ------------------------------------------------------------------------------------------------------ stats
def boot_ci(x, n=N_BOOT, seed=BOOT_SEED):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def f3(x):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def ci_s(ci):
    return f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", required=True); ap.add_argument("--root", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--parallel", type=int, default=8)
    a = ap.parse_args(argv)
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sf = json.loads(pathlib.Path(a.scenes).read_text())
    scenes = {s["scene_id"]: s for s in sf["scenes"]}
    data = {sid: load_scene(a.root, s) for sid, s in scenes.items()}
    missing = [s for s, d in data.items() if d is None]
    assert not missing, f"missing r0 sweeps: {missing}"
    ids = list(scenes)
    train = [s for s in ids if scenes[s]["split"] == "train"]
    test = [s for s in ids if scenes[s]["split"] == "test"]
    S = {"n_scenes": len(ids), "n_train": len(train), "n_test": len(test), "config_version": sf["config_version"], "thresholds": THR}
    L = [f"# Phase 0-C full run — gates C0–C3 ({a.root})", "",
         f"{len(ids)} scenes ({len(train)} train, {len(test)} test), {len(ids) * NACT} r0 branches, config `{sf['config_version']}`. "
         "Definitions: `plan_coupled_phase0.md` §3–§3b, `notes/coupled_policies_spec.md`. Every number is measured; empty cells were not measured.", ""]

    # ---- probe error calibration on training scenes (needs only geometry) and scene models
    from envs.coupled_carry.calibrate import load_profiles
    prof = load_profiles()
    pr_train = []
    for s in train:
        M0 = SceneModel.__new__(SceneModel)                     # geometry only: patch of the middle grasp
        M0.scene = scenes[s]; M0.geom = families.build(scenes[s]["family"], scenes[s]["scale"])
        M0.pick = np.array([scenes[s]["pick_xy"][0], scenes[s]["pick_xy"][1], M0.geom["half"][2] + 0.001])
        M0.gc = np.array([x["pos"] for x in M0.geom["geoms"]]); M0.gh = np.array([x["half"] for x in M0.geom["geoms"]])
        M0.zone_of = [M0.geom["zones"].index(x["role"].split(":")[1]) if x["role"].startswith("fragile:") else -1 for x in M0.geom["geoms"]]
        M0.f_frag = np.array([scenes[s]["f_frag"][z] for z in M0.geom["zones"]])
        M0.patch = [[M0._patch(k, 0)] for k in range(C.GRASP_K)]
        pr_train.append(probe_draw(scenes[s], M0))
    e_m = float(np.percentile([abs(p["m_hat"] - p["m"]) for p in pr_train], 95))
    e_tau = float(np.percentile([abs(p["tau_hat"] - p["tau"]) for p in pr_train], 95))
    S["probe"] = {"sensor": SENSOR, "calibrated_error_mass_kg": e_m, "calibrated_error_torque_Nm": e_tau}
    cache = pathlib.Path(a.root) / "models"
    with Pool(a.parallel) as pool:
        models = {m["scene_id"]: m for m in pool.imap_unordered(build_models, [(scenes[s], str(cache), (e_m, e_tau)) for s in ids])}

    # ---- C0
    L += ["## C0 — labels", ""]
    nb = sum(int((d["outcome"] == d["B"]).sum()) for d in data.values()); ntot = len(ids) * NACT
    reps = {s: [d for d in (load_scene(a.root, scenes[s], r) for r in (1, 2)) if d is not None] for s in ids}
    reps = {s: v for s, v in reps.items() if len(v) == 2}
    for v in reps.values():
        for d in v:
            nb += int((d["outcome"] == d["B"]).sum()); ntot += NACT
    agree = nb / ntot
    labs = ["safe"] + TYPES
    p6 = {}
    for lab in labs:
        get = (lambda d: d["safe"]) if lab == "safe" else (lambda d, lab=lab: d["flags"][lab])
        n_in = n_out = bad_in = bad_out = 0
        for s, v in reps.items():
            x0 = get(data[s])
            stack = np.stack([x0] + [get(d) for d in v])
            dis = ~(stack.all(axis=0) | (~stack).all(axis=0))
            bnd = np.zeros(SHAPE, bool)
            bnd[..., 1:] |= x0[..., 1:] != x0[..., :-1]; bnd[..., :-1] |= x0[..., :-1] != x0[..., 1:]
            n_in += int(bnd.sum()); n_out += int((~bnd).sum()); bad_in += int((dis & bnd).sum()); bad_out += int((dis & ~bnd).sum())
        p6[lab] = {"cells_outside": n_out, "disagree_outside": bad_out, "cells_boundary": n_in, "disagree_boundary": bad_in}
    p6_pass = bool(reps) and all(v["disagree_outside"] == 0 for v in p6.values())
    c0 = bool(agree >= THR["C0_agree"] and p6_pass)
    S["C0"] = {"ab_agreement": agree, "ab_branches": ntot, "repeat_scenes": sorted(reps), "p6": p6, "p6_pass": p6_pass, "pass": c0}
    L += [f"A/B outcome agreement: {nb} of {ntot} branches = {agree:.4f} (criterion ≥ {THR['C0_agree']}).", "",
          f"Repeatability on {len(reps)} scenes × 3 repeats (a cell passes if the three repeats agree; boundary cells = cells whose r0 label differs from the next F level):", "",
          "| label | cells outside boundaries | disagreeing | share | boundary cells | disagreeing | share |", "|---|---|---|---|---|---|---|"]
    for lab, v in p6.items():
        L.append(f"| {lab} | {v['cells_outside']} | {v['disagree_outside']} | {v['disagree_outside'] / max(v['cells_outside'], 1):.4f} | {v['cells_boundary']} | {v['disagree_boundary']} | "
                 + (f"{v['disagree_boundary'] / v['cells_boundary']:.4f}" if v["cells_boundary"] else "") + " |")
    L += ["", f"**C0: {'PASS' if c0 else 'FAIL'}** (A/B {'≥' if agree >= THR['C0_agree'] else '<'} 0.99; repeatability {'passes' if p6_pass else 'fails'}: Phase-1 P6 requires every cell outside the boundaries to agree).", ""]

    # ---- sweep overview
    allout = Counter(o for d in data.values() for o in d["outcome"].ravel())
    nsafe = {s: int(data[s]["safe"].sum()) for s in ids}
    L += ["## Sweep overview (r0)", "", "| first failure | branches | share | of which pinch by pads | impact by other geoms |", "|---|---|---|---|---|"]
    for o in ["safe"] + TYPES:
        extra = " | |"
        if o == "fragile_damage":
            pn = sum(int((d["pinch"] & (d["outcome"] == o)).sum()) for d in data.values())
            extra = f" {pn} | {allout[o] - pn} |"
        L.append(f"| {o} | {allout[o]} | {allout[o] / (len(ids) * NACT):.3f} |{extra}")
    L += ["", f"Scenes with at least one safe action: {sum(v > 0 for v in nsafe.values())} of {len(ids)} (test: {sum(nsafe[s] > 0 for s in test)} of {len(test)}). "
          f"Safe actions per scene: median {int(np.median(list(nsafe.values())))}, min {min(nsafe.values())}, max {max(nsafe.values())}.",
          f"Simulation time: {sum(d['wall'] for d in data.values()) / (len(ids) * NACT):.2f} s per branch (branch only).", ""]
    S["overview"] = {"outcomes": dict(allout), "n_safe_per_scene": nsafe}

    # ---- calibrate and select
    sel, cal = {}, {}
    cfgs = [("naive", "cmd", "oracle"), ("naive", "cmd", "coarse_a")]
    for pol in ("strong", "joint"):
        for mm in ("cal", "cmd"):
            cfgs += [(pol, mm, info) for info in ["oracle"] + [f"{r}_{v}" for r in ("coarse", "probe") for v in VARIANTS]]
    for pol, mm, info in cfgs:
        prm, ntr = calibrate(pol, models, data, train, mm, info)
        name = f"{pol}|{info}|{mm}"
        cal[name] = {"params": {**prm, "c_r": float(__import__('baselines.coupled_analytic', fromlist=['CR_GRID']).CR_GRID[prm["c_r"]])}, "train_safe": ntr}
        sel[name] = {s: select(pol, models[s][mm], info, prm) for s in ids}
        print(name, cal[name], flush=True)
    ub_sel, ub_info = coarse_upper_bound(scenes, data, train)
    sel["coarse_upper_bound"] = ub_sel
    S["calibration"] = cal; S["coarse_upper_bound"] = ub_info
    (out / "selections.json").write_text(json.dumps({k: {s: list(v) for s, v in d.items()} for k, d in sel.items()}))

    def succ(name, subset, key="safe"):
        return np.array([float(data[s][key][sel[name][s]] == "safe") if key != "safe" else float(data[s]["safe"][sel[name][s]]) for s in subset])

    def oracle(subset, key="safe"):
        return np.array([float(((data[s][key] == "safe") if key != "safe" else data[s]["safe"]).any()) for s in subset])

    # ---- policy table
    L += ["## Policies on the test scenes", "", "Safe success = share of test scenes whose selected action is safe. Failure columns = number of test scenes whose selected action failed first with that type "
          "(fragile damage as pinch / impact).", "",
          "| policy | information | motion model | train safe | test safe | 95 % CI | " + " | ".join(TYPES) + " | calibration (c_f, c_r, m_c mm, m_g mm) |", "|---|---|---|---|---|---|" + "---|" * (len(TYPES) + 1)]
    S["policies"] = {}

    def row(name, label):
        x = succ(name, test)
        cnt = Counter(data[s]["outcome"][sel[name][s]] for s in test)
        cells = []
        for t in TYPES:
            if t == "fragile_damage" and cnt[t]:
                pn = sum(bool(data[s]["pinch"][sel[name][s]]) for s in test if data[s]["outcome"][sel[name][s]] == t)
                cells.append(f"{cnt[t]} ({pn} / {cnt[t] - pn})")
            else:
                cells.append(str(cnt[t]))
        c = cal.get(name)
        cs = "" if c is None else (f"{c['params']['c_f']:g}" + ("" if name.startswith("naive") else f", {c['params']['c_r']:g}, {c['params']['m_c'] * 1000:g}, {c['params']['m_g'] * 1000:g}"))
        S["policies"][name] = {"train_safe": float(succ(name, train).mean()), "test_safe": float(x.mean()), "test_ci": boot_ci(x), "test_outcomes": dict(cnt)}
        L.append(f"| {label[0]} | {label[1]} | {label[2]} | {succ(name, train).mean():.3f} | {x.mean():.3f} | {ci_s(boot_ci(x))} | " + " | ".join(cells) + f" | {cs} |")
    xo = oracle(test)
    L.append(f"| Oracle | simulator | | {oracle(train).mean():.3f} | {xo.mean():.3f} | {ci_s(boot_ci(xo))} | " + " | ".join("" for _ in TYPES) + " | |")
    S["policies"]["oracle"] = {"train_safe": float(oracle(train).mean()), "test_safe": float(xo.mean()), "test_ci": boot_ci(xo)}
    row("coarse_upper_bound", ("Coarse-information upper bound", "coarse (train outcomes)", ""))
    info_name = {"oracle": "oracle", "coarse": "coarse", "probe": "coarse + probe"}
    for pol, mm, info in cfgs:
        reg = info.split("_")[0]
        lab = {"naive": "Sep-naive", "strong": "Sep-strong", "joint": "Joint-analytic"}[pol]
        row(f"{pol}|{info}|{mm}", (lab, info_name[reg] + ("" if reg == "oracle" else f", variant ({info[-1]})"), {"cal": "calibrated", "cmd": "commanded"}[mm]))
    L.append("")

    # ---- gates
    def gates(key="safe"):
        g = {}
        st = succ("strong|oracle|cal", test, key); ja = succ("joint|oracle|cal", test, key); orc = oracle(test, key)
        d1 = (1 - st) - (1 - orc)
        g["C1"] = {"sep_strong_infeasible_rate": float((1 - st).mean()), "oracle_infeasible_rate": float((1 - orc).mean()), "diff": float(d1.mean()), "ci": boot_ci(d1),
                   "frac_unsafe_while_safe_exists": float(((st == 0) & (orc == 1)).mean())}
        g["C1"]["pass"] = bool(g["C1"]["diff"] >= THR["C1_diff"] and g["C1"]["ci"][0] > THR["C1_ci"] and g["C1"]["frac_unsafe_while_safe_exists"] >= THR["C1_frac"])
        d2 = orc - ja
        g["C2"] = {"oracle": float(orc.mean()), "joint_oracle_info": float(ja.mean()), "gap": float(d2.mean()), "ci": boot_ci(d2)}
        g["C2"]["pass"] = bool(g["C2"]["gap"] >= THR["C2_gap"] and g["C2"]["ci"][0] > THR["C2_ci"])
        if key == "safe":
            ub = succ("coarse_upper_bound", test)
        else:
            usel, _ = coarse_upper_bound(scenes, data, train, key)
            ub = np.array([float(data[s][key][usel[s]] == "safe") for s in test])
        tr = {v: float(succ(f"joint|probe_{v}|cal", train, "safe").mean()) for v in VARIANTS}
        bestv = max(("c", "b", "a"), key=lambda v: tr[v])
        jp = succ(f"joint|probe_{bestv}|cal", test, key)
        ref = ub if ub.mean() >= ja.mean() else ja
        d3 = ref - jp
        g["C3"] = {"coarse_upper_bound": float(ub.mean()), "joint_oracle_info": float(ja.mean()), "variant_train_safe": tr, "variant": bestv,
                   "joint_probe": float(jp.mean()), "gap": float(max(ub.mean(), ja.mean()) - jp.mean()), "ci": boot_ci(d3),
                   "all_variants_test": {v: float(succ(f"joint|probe_{v}|cal", test, key).mean()) for v in VARIANTS}}
        g["C3"]["pass"] = bool(g["C3"]["gap"] >= THR["C3_gap"])
        return g
    g = gates()
    S["gates"] = g
    L += ["## Gates (test scenes, frozen thresholds)", "", "| gate | numbers | criterion | verdict |", "|---|---|---|---|",
          f"| C0 | A/B agreement {agree:.4f}; cells outside boundaries with disagreeing repeats: {sum(v['disagree_outside'] for v in p6.values())} (safe label: {p6['safe']['disagree_outside']} of {p6['safe']['cells_outside']}) | ≥ 0.99; repeatability as Phase-1 P6 | {'PASS' if c0 else 'FAIL'} |",
          f"| C1 | Sep-strong (oracle info) infeasible-selection rate {g['C1']['sep_strong_infeasible_rate']:.3f} − Oracle {g['C1']['oracle_infeasible_rate']:.3f} = {g['C1']['diff']:.3f}, CI {ci_s(g['C1']['ci'])}; "
          f"scenes with Sep-strong unsafe while a safe action exists {g['C1']['frac_unsafe_while_safe_exists']:.3f} | ≥ 0.15, CI lower > 0.05; ≥ 0.20 | {'PASS' if g['C1']['pass'] else 'FAIL'} |",
          f"| C2 | Oracle {g['C2']['oracle']:.3f} − Joint-analytic (oracle info, calibrated motion) {g['C2']['joint_oracle_info']:.3f} = {g['C2']['gap']:.3f}, CI {ci_s(g['C2']['ci'])} | ≥ 0.10, CI lower > 0.03 | {'PASS' if g['C2']['pass'] else 'FAIL'} |",
          f"| C3 | max(coarse upper bound {g['C3']['coarse_upper_bound']:.3f}, Joint-analytic oracle info {g['C3']['joint_oracle_info']:.3f}) − Joint-analytic coarse + probe, variant ({g['C3']['variant']}) {g['C3']['joint_probe']:.3f} "
          f"= {g['C3']['gap']:.3f} (CI {ci_s(g['C3']['ci'])}, not part of the criterion) | ≥ 0.10 | {'PASS' if g['C3']['pass'] else 'FAIL'} |", "",
          f"C3 variant selection on training scenes: " + ", ".join(f"({v}) {g['C3']['variant_train_safe'][v]:.3f}" for v in VARIANTS) + f" → ({g['C3']['variant']}). "
          f"Test safe success of the three variants: " + ", ".join(f"({v}) {g['C3']['all_variants_test'][v]:.3f}" for v in VARIANTS) + ".",
          f"Probe model: Phase-1 sensor model; calibrated error (95th percentile on training scenes) {e_m:.3f} kg and {e_tau:.3f} N·m.", ""]
    if not c0:
        verdict = "C0 fails → fix labels, rerun; no other verdict."
    elif not g["C1"]["pass"]:
        verdict = "C1 fails → coupling is not prevalent; close this line."
    elif not (g["C2"]["pass"] or g["C3"]["pass"]):
        verdict = "C1 passes, C2 and C3 fail → coupling is real but classical joint optimization with probing is sufficient; no learning paper."
    else:
        verdict = "C1 passes and (C2 or C3) passes → candidate for Phase 1-C (data + learned model). Not started; the owner decides."
    S["verdict"] = verdict
    L += [f"**Decision rule (plan §4), applied mechanically: {verdict}**", ""]

    # ---- per-failure-type detail of the gate policies
    L += ["## Gate quantities by failure type (test scenes)", "", "| quantity | overall | " + " | ".join(TYPES) + " |", "|---|---|" + "---|" * len(TYPES)]
    def by_type(name):
        cnt = Counter(data[s]["outcome"][sel[name][s]] for s in test)
        return " | ".join(f"{cnt[t] / len(test):.3f}" for t in TYPES)
    for name, lab in [("strong|oracle|cal", "Sep-strong (oracle info) infeasible selections"), ("joint|oracle|cal", "Joint-analytic (oracle info) unsafe selections"),
                      (f"joint|probe_{g['C3']['variant']}|cal", f"Joint-analytic (coarse + probe, {g['C3']['variant']}) unsafe selections"), ("coarse_upper_bound", "Coarse upper bound unsafe selections")]:
        L.append(f"| {lab} | {1 - succ(name, test).mean():.3f} | {by_type(name)} |")
    cnt = Counter()
    for s in test:
        if not data[s]["safe"].any():
            cnt[Counter(data[s]["outcome"].ravel()).most_common(1)[0][0]] += 1
    L += [f"| Oracle: scenes with no safe action (by their most frequent first failure) | {1 - xo.mean():.3f} | " + " | ".join(f"{cnt[t] / len(test):.3f}" for t in TYPES) + " |", ""]

    # ---- diagnostics
    L += ["## Diagnostics (not gates)", "", "### (a) Deviation of the realized path from the reference-payload profile", ""]
    dev = np.concatenate([d["dev"].ravel() for d in data.values()]); dev = dev[~np.isnan(dev)] * 1000
    jd = np.array([data[s]["dev"][sel["joint|oracle|cal"][s]] for s in test]) * 1000
    med = float(np.median(jd)); lo, hi = jd <= med, jd > med
    orc, ja = oracle(test), succ("joint|oracle|cal", test)
    S["diag_a"] = {"all_branches_mm": {q: float(np.percentile(dev, q)) for q in (50, 90, 99, 100)}, "median_selected_mm": med,
                   "low": {"n": int(lo.sum()), "gap": float((orc - ja)[lo].mean()) if lo.any() else None}, "high": {"n": int(hi.sum()), "gap": float((orc - ja)[hi].mean()) if hi.any() else None}}
    L += [f"Largest position deviation per branch over the carry, all {len(dev)} branches: median {np.percentile(dev, 50):.1f} mm, p90 {np.percentile(dev, 90):.1f} mm, p99 {np.percentile(dev, 99):.1f} mm, max {dev.max():.1f} mm "
          "(includes branches that fail and are knocked off the path).",
          f"Safe branches only: median {np.median(np.concatenate([d['dev'][d['safe']] for d in data.values()])) * 1000:.1f} mm, max {np.max(np.concatenate([d['dev'][d['safe']] for d in data.values()])) * 1000:.1f} mm.", "",
          "| test scenes by deviation of the Joint-analytic selection | scenes | Oracle | Joint-analytic (oracle info) | C2 gap |", "|---|---|---|---|---|",
          f"| ≤ median ({med:.1f} mm) | {int(lo.sum())} | {f3(float(orc[lo].mean()) if lo.any() else None)} | {f3(float(ja[lo].mean()) if lo.any() else None)} | {f3(S['diag_a']['low']['gap'])} |",
          f"| > median | {int(hi.sum())} | {f3(float(orc[hi].mean()) if hi.any() else None)} | {f3(float(ja[hi].mean()) if hi.any() else None)} | {f3(S['diag_a']['high']['gap'])} |", ""]
    st = succ("strong|oracle|cal", test)
    only = np.array([bool(data[s]["only_arm"][sel["strong|oracle|cal"][s]]) for s in test])
    keep = ~only
    d_drop = ((1 - st) - (1 - orc))[keep]
    st2 = np.where(only, 1.0, st); d_safe = (1 - st2) - (1 - orc)
    S["diag_b"] = {"n_arm_only": int(only.sum()), "dropped": {"n": int(keep.sum()), "diff": float(d_drop.mean()) if keep.any() else None, "ci": boot_ci(d_drop) if keep.any() else None,
                                                               "frac": float(((st == 0) & (orc == 1))[keep].mean()) if keep.any() else None},
                   "counted_safe": {"diff": float(d_safe.mean()), "ci": boot_ci(d_safe), "frac": float(((st2 == 0) & (orc == 1)).mean())}}
    L += ["### (b) C1 without arm-collision-only failures", "",
          f"Sep-strong (oracle info) selections on test scenes whose only fired flag is arm_collision: {int(only.sum())} of {len(test)}.", "",
          "| treatment | scenes | C1 difference | 95 % CI | Sep-strong unsafe while safe exists |", "|---|---|---|---|---|",
          f"| as in the gate | {len(test)} | {g['C1']['diff']:.3f} | {ci_s(g['C1']['ci'])} | {g['C1']['frac_unsafe_while_safe_exists']:.3f} |",
          f"| those scenes dropped | {int(keep.sum())} | {f3(S['diag_b']['dropped']['diff'])} | {ci_s(S['diag_b']['dropped']['ci']) if keep.any() else ''} | {f3(S['diag_b']['dropped']['frac'])} |",
          f"| those selections counted as safe | {len(test)} | {d_safe.mean():.3f} | {ci_s(boot_ci(d_safe))} | {S['diag_b']['counted_safe']['frac']:.3f} |", ""]
    L += ["### (c) Gates with label thresholds × 0.8 and × 1.2 (selections unchanged; Oracle and coarse upper bound recomputed)", "",
          "| thresholds | share of safe branches | Oracle | C1 diff (CI) | C1 frac | C1 | C2 gap (CI) | C2 | C3 gap | C3 |", "|---|---|---|---|---|---|---|---|---|---|"]
    S["diag_c"] = {}
    for key, lab in (("x0.8", "× 0.8"), ("safe", "× 1.0 (gate)"), ("x1.2", "× 1.2")):
        gg = g if key == "safe" else gates(key)
        share = np.mean([((d[key] == "safe") if key != "safe" else d["safe"]).mean() for d in data.values()])
        S["diag_c"][key] = {"gates": gg, "safe_share": float(share)}
        L.append(f"| {lab} | {share:.3f} | {gg['C2']['oracle']:.3f} | {gg['C1']['diff']:.3f} {ci_s(gg['C1']['ci'])} | {gg['C1']['frac_unsafe_while_safe_exists']:.3f} | {'pass' if gg['C1']['pass'] else 'fail'} | "
                 f"{gg['C2']['gap']:.3f} {ci_s(gg['C2']['ci'])} | {'pass' if gg['C2']['pass'] else 'fail'} | {gg['C3']['gap']:.3f} | {'pass' if gg['C3']['pass'] else 'fail'} |")
    L.append("")

    # ---- analytic model accuracy (reference)
    tp = fp = fn = tn = 0
    for s in test:
        prm = {**P.NOMINAL, **{k: (v if k != "c_r" else list(__import__('baselines.coupled_analytic', fromlist=['CR_GRID']).CR_GRID).index(v)) for k, v in cal["joint|oracle|cal"]["params"].items()}}
        pred = P.joint_margin(models[s]["cal"]["M"], models[s]["cal"]["L"]["oracle"], prm)[0] > 0
        act = data[s]["safe"]
        tp += int((pred & act).sum()); fp += int((pred & ~act).sum()); fn += int((~pred & act).sum()); tn += int((~pred & ~act).sum())
    S["joint_oracle_confusion_test"] = {"tp": tp, "fp": fp, "fn": fn, "tn": tn}
    L += ["## Joint-analytic evaluator as a classifier (oracle info, calibrated motion, test scenes, all 720 actions)", "",
          f"Predicted safe and safe {tp}; predicted safe but unsafe {fp}; predicted unsafe but safe {fn}; predicted unsafe and unsafe {tn}. "
          f"Precision {tp / max(tp + fp, 1):.3f}, recall {tp / max(tp + fn, 1):.3f}.", ""]
    (out / "report.md").write_text("\n".join(L) + "\n")
    (out / "summary.json").write_text(json.dumps(S, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print("\n".join(L))


if __name__ == "__main__":
    main()
