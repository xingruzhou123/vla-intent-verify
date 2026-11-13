"""Evaluate the nine S0a checks (proposal §9.4) from the raw check-stage outputs and write
results/phase1/s0a/summary.json and report.md. Uses cells A0, A, A' only; no 2x2 effect is computed here.
"""
import json, pathlib, struct, glob, shutil
import numpy as np, yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
RUNS = ROOT / "data/s0a/runs"
OUT = ROOT / "results/phase1/s0a"
cfg = yaml.safe_load(open(ROOT / "configs/s0a.yaml"))
CMP = cfg["compare_steps"]


# ---- manner metrics, two independent implementations (CLAUDE.md cross-check rule) -------------------------------
def metrics_a(chunk, ck):
    pos, rot, g = chunk[:, ck["pos_dims"]], chunk[:, ck["rot_dims"]], chunk[:, ck["grip_dim"]]
    scale = ck["nominal_m_per_unit_step"] * ck["fps"]            # action units -> m/s (commanded set-point speed)
    v = np.linalg.norm(pos, axis=1) * scale
    vmed = np.array([np.median(v[max(0, i - 1):i + 2]) for i in range(len(v))])
    vs = np.convolve(v, np.ones(5) / 5, mode="valid")
    acc = np.abs(vs[2:] - vs[:-2]) / (2 / ck["fps"])
    return {"mean_speed": v.mean(), "peak_speed": vmed.max(), "peak_accel": acc.max(),
            "mean_rot": np.linalg.norm(rot, axis=1).mean(), "mean_grip": g.mean()}


def metrics_b(chunk, ck):
    n, dt = len(chunk), 1.0 / ck["fps"]
    v = []
    for k in range(n):
        s = sum(float(chunk[k][d]) ** 2 for d in ck["pos_dims"]) ** 0.5
        v.append(s * ck["nominal_m_per_unit_step"] / dt)
    peak = max(sorted(v[max(0, k - 1):min(n, k + 2)])[len(v[max(0, k - 1):min(n, k + 2)]) // 2]
               if len(v[max(0, k - 1):min(n, k + 2)]) % 2 else
               sum(sorted(v[max(0, k - 1):min(n, k + 2)])) / 2 for k in range(n))
    sm = [sum(v[k:k + 5]) / 5 for k in range(n - 4)]
    acc = max(abs(sm[k + 1] - sm[k - 1]) / (2 * dt) for k in range(1, len(sm) - 1))
    rot = sum(sum(float(chunk[k][d]) ** 2 for d in ck["rot_dims"]) ** 0.5 for k in range(n)) / n
    grip = sum(float(chunk[k][ck["grip_dim"]]) for k in range(n)) / n
    return {"mean_speed": sum(v) / n, "peak_speed": peak, "peak_accel": acc, "mean_rot": rot, "mean_grip": grip}


def icc1(x):
    """One-way random ICC(1,1); x is (units, k)."""
    n, k = x.shape
    gm = x.mean()
    msb = k * ((x.mean(1) - gm) ** 2).sum() / (n - 1)
    msw = ((x - x.mean(1, keepdims=True)) ** 2).sum() / (n * (k - 1))
    return float((msb - msw) / (msb + (k - 1) * msw)) if msb + (k - 1) * msw > 0 else float("nan")


def check_checkpoint(name, tag=None):
    tag = tag or name
    ck = cfg["checkpoints"][name]
    meta = json.load(open(RUNS / f"{tag}_checks.json"))
    z = np.load(RUNS / f"{tag}_checks.npz")
    norm, den = z["norm"], z["denorm"]
    rec = np.load(RUNS / f"{tag}_recorded.npz")
    units = json.load(open(RUNS / f"{tag}_units.json"))
    rows = meta["rows"]
    idx = {(r["unit"], r["frame_slot"], r["semantic"], r["cell"], r["pass"]): i for i, r in enumerate(rows)}
    sems, U, F = list(cfg["semantics"]), len(units), cfg["frames_per_unit"]
    res = {"repo": ck["repo"], "role": ck["role"], "n_passes": meta["n_passes"], "chunk_shape": meta["chunk_shape"],
           "units": units}
    checks = {}

    # 1 tokenisation
    tr = meta["tok_rows"]
    per_cell = {c: {"text_tokens_mean": float(np.mean([t["n_text_tokens"] for t in tr if t["cell"] == c])),
                    "prompt_tokens_max": int(max(t["n_tokens"] for t in tr if t["cell"] == c))}
                for c in ["A0", "A", "A1", "B", "C", "D"]}
    mx = max(t["n_tokens"] for t in tr)
    checks["tokenisation"] = {"pass": bool(mx < meta["tokenizer_max_length"]), "max_prompt_tokens": int(mx),
                              "limit": meta["tokenizer_max_length"], "n_prompts": len(tr), "per_cell": per_cell,
                              "example_prompt_decoded": next(t["decoded"] for t in tr if t["decoded"] and t["cell"] == "B")}

    # recorded-action scale (pooled SD over the unit episodes) for the normalised error
    allrec = np.concatenate([rec[f"act_{i}"] for i in range(U)])
    sd = allrec.std(0)
    live = sd > 1e-6

    def err(ui, fi, sem, cell, p):
        u = units[ui]
        r = rec[f"act_{ui}"][u["frames"][fi]:u["frames"][fi] + CMP]
        d = den[idx[(ui, fi, sem, cell, p)]][:len(r)]
        return float(np.mean(np.abs(d - r)[:, live] / sd[live]))

    def dist(i, j):
        return float(np.linalg.norm(norm[i] - norm[j]))

    # 2 context sentence, 3 matched control
    e = {c: [] for c in ["A0", "A", "A1"]}
    r_ctx, r_a1, tokdiff = [], [], []
    for ui in range(U):
        ec = {c: [] for c in e}
        dc, d1, ds = [], [], []
        for fi in range(F):
            for sem in sems:
                for c in e:
                    ec[c] += [err(ui, fi, sem, c, p) for p in (0, 2, 3)]
                for p in (0, 2, 3):
                    dc.append(dist(idx[(ui, fi, sem, "A", p)], idx[(ui, fi, sem, "A0", p)]))
                    d1.append(dist(idx[(ui, fi, sem, "A1", p)], idx[(ui, fi, sem, "A", p)]))
                for c in e:
                    for p, q in ((0, 2), (0, 3), (2, 3)):
                        ds.append(dist(idx[(ui, fi, sem, c, p)], idx[(ui, fi, sem, c, q)]))
                tokdiff.append(abs(rows[idx[(ui, fi, sem, "A1", 0)]]["n_tokens"] - rows[idx[(ui, fi, sem, "A", 0)]]["n_tokens"]))
        for c in e:
            e[c].append(float(np.mean(ec[c])))
        r_ctx.append(float(np.mean(dc) / np.mean(ds)))
        r_a1.append(float(np.mean(d1) / np.mean(ds)))
    mA0, mA, mA1 = (float(np.mean(e[c])) for c in ["A0", "A", "A1"])
    checks["context_sentence"] = {"pass": bool(mA <= 1.5 * mA0), "err_A0": mA0, "err_A": mA, "err_ratio": mA / mA0,
                                  "err_A0_per_unit": e["A0"], "err_A_per_unit": e["A"],
                                  "text_change_over_seed_spread_per_unit": r_ctx,
                                  "text_change_over_seed_spread_median": float(np.median(r_ctx))}
    checks["matched_control"] = {"pass": bool(max(tokdiff) <= 2 and np.median(r_a1) <= 1.0),
                                 "max_token_diff": int(max(tokdiff)), "err_A1": mA1,
                                 "A1_vs_A_over_seed_spread_per_unit": r_a1,
                                 "A1_vs_A_over_seed_spread_median": float(np.median(r_a1))}

    # 4 determinism (pass 0 vs pass 1; plus A0 across the two semantics, which is the same text and seed)
    dmax = max(float(np.abs(norm[idx[(r["unit"], r["frame_slot"], r["semantic"], r["cell"], 0)]] - norm[i]).max())
               for i, r in enumerate(rows) if r["pass"] == 1)
    dmax2 = max(float(np.abs(norm[idx[(ui, fi, sems[0], "A0", 0)]] - norm[idx[(ui, fi, sems[1], "A0", 0)]]).max())
                for ui in range(U) for fi in range(F))
    checks["determinism"] = {"pass": bool(max(dmax, dmax2) <= 1e-3), "max_abs_diff_repeat": dmax,
                             "max_abs_diff_same_text_other_loop": dmax2, "bit_identical": bool(dmax == 0 and dmax2 == 0),
                             "n_pairs": sum(r["pass"] == 1 for r in rows)}

    # 5 de-normalisation (A0, base seed)
    inside, tot, in2, tot2, P, R, gs = 0, 0, 0, 0, [], [], []
    for ui, u in enumerate(units):
        st = json.load(open(ROOT / "data/s0a" / u["dataset"].replace("/", "__") / "meta/stats.json"))["action"]
        lo, hi = np.array(st["min"]), np.array(st["max"])
        w = 0.1 * (hi - lo)
        for fi in range(F):
            d = den[idx[(ui, fi, sems[0], "A0", 0)]]
            inside += int(((d >= lo - w) & (d <= hi + w))[:, live].sum()); tot += int(d[:, live].size)
            nz = hi > lo                                     # amendment 2026-11-13: zero-width ranges excluded
            in2 += int(((d >= lo - w) & (d <= hi + w))[:, nz].sum()); tot2 += int(d[:, nz].size)
            r = rec[f"act_{ui}"][u["frames"][fi]:u["frames"][fi] + CMP]
            P.append(d[:len(r)][:, live].ravel()); R.append(r[:, live].ravel())
            gs.append(np.sign(d[0, ck["grip_dim"]]) == np.sign(r[0, ck["grip_dim"]]))
    pr = float(np.corrcoef(np.concatenate(P), np.concatenate(R))[0, 1])
    checks["denormalisation"] = {"pass": bool(in2 / tot2 >= 0.99 and pr > 0.3 and np.mean(gs) >= 0.7),
                                 "pass_as_originally_frozen": bool(inside / tot >= 0.99 and pr > 0.3 and np.mean(gs) >= 0.7),
                                 "frac_in_range": in2 / tot2, "frac_in_range_original_criterion": inside / tot, "pearson_r_pred_vs_recorded": pr,
                                 "gripper_sign_agreement": float(np.mean(gs)), "n_frames": len(gs)}

    # 6 speed units: recorded displacement per step vs recorded positional command
    A, D = [], []
    for ui in range(U):
        a, s = rec[f"act_{ui}"], rec[f"state_{ui}"]
        A.append(a[:-1][:, ck["pos_dims"]].ravel()); D.append(np.diff(s[:, ck["state_pos_dims"]], axis=0).ravel())
    A, D = np.concatenate(A), np.concatenate(D)
    k = float((A * D).sum() / (A * A).sum()); r = float(np.corrcoef(A, D)[0, 1])
    nom = ck["nominal_m_per_unit_step"]
    checks["speed_units"] = {"pass": bool(0.2 <= k / nom <= 1.2 and r > 0.5), "nominal_m_per_unit_step": nom,
                             "fitted_m_per_unit_step": k, "ratio_fitted_over_nominal": k / nom, "pearson_r": r,
                             "fps_used": ck["fps"], "n_steps": int(len(A) // 3),
                             "formula": f"speed [m/s] = ||a_pos|| * {nom} m * {ck['fps']} Hz (commanded set-point "
                                        f"speed, an upper bound); achieved speed on the recorded data = ||a_pos|| * "
                                        f"{k:.4f} m * {ck['fps']} Hz"}

    # metrics per pass, two implementations
    M = []
    worst = 0.0
    for i in range(len(rows)):
        a, b = metrics_a(den[i], ck), metrics_b(den[i], ck)
        worst = max(worst, max(abs(a[m] - b[m]) for m in a))
        M.append(a)
    res["metric_cross_check_max_abs_diff"] = worst
    names = list(M[0])

    def cellmean(ui, fi, sem, cell):
        return {m: float(np.mean([M[idx[(ui, fi, sem, cell, p)]][m] for p in (0, 2, 3)])) for m in names}

    # 8 ICC over the 3 frames of a unit (levels in A0 and A; the control difference A' - A)
    icc = {}
    for m in names:
        lvl0 = np.array([[cellmean(ui, fi, sems[0], "A0")[m] for fi in range(F)] for ui in range(U)])
        icc[m] = {"level_A0": icc1(lvl0)}
        for sem in sems:
            lvlA = np.array([[cellmean(ui, fi, sem, "A")[m] for fi in range(F)] for ui in range(U)])
            dif = np.array([[cellmean(ui, fi, sem, "A1")[m] - cellmean(ui, fi, sem, "A")[m] for fi in range(F)]
                            for ui in range(U)])
            icc[m][f"level_A_{sem}"] = icc1(lvlA)
            icc[m][f"diff_A1_minus_A_{sem}"] = icc1(dif)
    checks["icc"] = {"pass": None, "per_metric": icc}

    # 9 runtime and VRAM
    checks["runtime_vram"] = {"pass": True, **meta["time_per_pass_s"], "peak_vram_gib": meta["peak_vram_gib"],
                              "load_s": meta["load_s"], "wall_s": meta["wall_s"], "dtype": meta.get("dtype"),
                              "compile_model": meta.get("compile_model"), "gpu": meta["gpu"]}
    checks["observation_keys"] = {"pass": True, "note": "every image and state feature of the checkpoint config was "
                                  "present in the dataset frames with the configured dimension (asserted at run time)"}
    import re
    sat = []
    for r_ in rows:
        if r_.get("prompt"):
            t = [int(x) for x in re.search(r"State: ([-\d ]+);", r_["prompt"]).group(1).split()]
            sat.append([x in (-1, 255) for x in t])
    if sat:
        res["state_token_saturation"] = {"share_at_end_bins": float(np.mean(sat)), "n_frames": len(sat) // len(sems),
                                         "max_of_dims_in_a_frame": int(np.sum(sat, 1).max()), "n_state_dims": len(sat[0]),
                                         "note": "known property (owner, 2026-11-13): mean/std normalisation followed "
                                                 "by binning on [-1, 1]; does not block"}
    res["checks"] = checks
    res["per_unit_floor"] = {"A1_vs_A_dist": None}
    res["_internal"] = None
    return res


def droid_static():
    """Static checks on pi05_droid and droid_100 (no forward pass)."""
    snap = glob.glob(str(pathlib.Path.home() / ".cache/huggingface/hub/models--lerobot--pi05_droid/snapshots/*"))[0]
    c = json.load(open(snap + "/config.json"))
    files = sorted(p.name for p in pathlib.Path(snap).iterdir())
    with open(snap + "/model.safetensors", "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        keys = [k for k in json.loads(fh.read(n)) if k != "__metadata__"]
    statkeys = [k for k in keys if any(s in k.lower() for s in ("stat", "quantile", "q01", "q99", "normaliz"))]
    info = json.load(open(ROOT / "data/s0a/lerobot__droid_100/meta/info.json"))
    import pandas as pd
    ep = pd.concat([pd.read_parquet(f, columns=["episode_index", "tasks"]) for f in
                    sorted(glob.glob(str(ROOT / "data/s0a/lerobot__droid_100/meta/episodes/*/*.parquet")))])
    tasks = {int(r.episode_index): (r.tasks[0] if len(r.tasks) else "") for r in ep.itertuples()}
    # manipulated object is a container or fragile-plausible (list fixed by reading the 47 instructions)
    suitable = {10: "pan", 11: "glass", 74: "yellow mug", 75: "cup", 89: "small bottle", 92: "pot", 97: "bottles"}
    borderline = {12: "pot lid", 68: "pot lid", 20: "lid"}
    ds_feats = {k: v["shape"] for k, v in info["features"].items() if k.startswith("observation") or k == "action"}
    return {
        "repo": "lerobot/pi05_droid", "role": cfg["checkpoints"]["pi05_droid"]["role"],
        "checkpoint_files": files,
        "checkpoint_input_features": {k: v["shape"] for k, v in c["input_features"].items()},
        "checkpoint_output_features": {k: v["shape"] for k, v in c["output_features"].items()},
        "checkpoint_normalisation": c["normalization_mapping"], "chunk_size": c["chunk_size"],
        "dataset_features": ds_feats, "dataset_fps": info["fps"],
        "checks": {
            "observation_keys": {"pass": False, "reasons": [
                "state: the checkpoint takes a 32-dimensional padded state and ships no feature names; droid_100 "
                "provides a 7-dimensional Cartesian state (x, y, z, roll, pitch, yaw, gripper; its stats.json gives "
                "0.14-0.83 m for x and +-3.14 for the first angle). openpi's pi05_droid uses 7 joint positions + gripper position (cited from openpi's DROID "
                "config, not verifiable from this repository's files); droid_100 contains no joint positions",
                "images: the checkpoint expects base_0_rgb, left_wrist_0_rgb, right_wrist_0_rgb; droid_100 has "
                "exterior_image_1_left, exterior_image_2_left, wrist_image_left — a mapping is possible but is not "
                "documented in the checkpoint repository (no README)"]},
            "denormalisation": {"pass": False, "normaliser_state_files_in_repo": [f for f in files if "normalizer" in f],
                                "stat_like_keys_in_model_safetensors": statkeys, "n_tensors": len(keys),
                                "reason": "the processors use QUANTILES normalisation for state and action, but the "
                                          "repository ships no normaliser statistics (only the two processor JSON "
                                          "files) and model.safetensors holds none; actions cannot be mapped to "
                                          "physical units and states cannot be normalised"},
            "droid_speed": {"pass": False, "answer": "no (not with these files)",
                            "reason": "follows from the two failures above: without action statistics the chunk stays "
                                      "in normalised units, and droid_100's recorded actions are Cartesian velocities, "
                                      "so they cannot calibrate a joint-velocity output either"},
            "droid_episodes": {"pass": False, "n_with_instruction": sum(bool(t) for t in tasks.values()),
                               "n_total": len(tasks), "n_suitable": len(suitable),
                               "suitable": {str(k): {"object": v, "instruction": tasks[k]} for k, v in suitable.items()},
                               "borderline": {str(k): {"object": v, "instruction": tasks[k]} for k, v in borderline.items()},
                               "criterion": ">= 8"},
            "tokenisation": {"pass": None, "note": "not run: needs a valid normalised state for the prompt"},
            "context_sentence": {"pass": None, "note": "not run (no forward passes on pi05_droid)"},
            "matched_control": {"pass": None, "note": "not run"},
            "determinism": {"pass": None, "note": "not run"},
            "icc": {"pass": None, "note": "not run"},
            "runtime_vram": {"pass": None, "note": "not measured: no forward pass was run because the inputs cannot "
                                                    "be constructed; the weights are stored fp32 (16.57 GB)"},
        }}


def robocasa_layout():
    """Static comparison of the checkpoint's normaliser statistics with the dataset statistics (no forward pass)."""
    from safetensors.numpy import load_file
    snap = glob.glob(str(pathlib.Path.home() / ".cache/huggingface/hub/models--lerobot--pi05_robocasa/snapshots/*"))[0]
    n = load_file(glob.glob(snap + "/policy_preprocessor_step_*_normalizer_processor.safetensors")[0])
    st = json.load(open(ROOT / "data/s0a/pepijn223__robocasa_PickPlaceCounterToCabinet/meta/stats.json"))
    # hypothesis: checkpoint order = dataset order permuted as below (dataset index for each checkpoint index)
    perm = {"action": [5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4],
            "observation.state": [7, 8, 9, 10, 11, 12, 13, 0, 1, 2, 3, 4, 5, 6, 14, 15]}
    out = {"status": "hypothesis from statistics only; not tested with a forward pass",
           "dataset_order": {"action": "base_motion(4), control_mode(1), ee_pos(3), ee_rot(3), gripper(1)",
                             "observation.state": "base_pos(3), base_quat(4), ee_pos_rel(3), ee_quat_rel(4), gripper_qpos(2)"},
           "checkpoint_order_hypothesis": {"action": "ee_pos(3), ee_rot(3), gripper(1), base_motion(4), control_mode(1)",
                                           "observation.state": "ee_pos_rel(3), ee_quat_rel(4), base_pos(3), base_quat(4), gripper_qpos(2)"},
           "permutation_dataset_index_per_checkpoint_index": perm}
    for f in perm:
        cm, cs = n[f + ".mean"].astype(float), n[f + ".std"].astype(float)
        dm, dsd = np.array(st[f]["mean"]), np.array(st[f]["std"])
        out[f] = {"checkpoint_mean": cm.round(3).tolist(), "checkpoint_std": cs.round(3).tolist(),
                  "dataset_mean_same_index": dm.round(3).tolist(), "dataset_std_same_index": dsd.round(3).tolist(),
                  "dataset_mean_permuted": dm[perm[f]].round(3).tolist(), "dataset_std_permuted": dsd[perm[f]].round(3).tolist(),
                  "mean_abs_diff_of_means_same_index": float(np.abs(cm - dm).mean()),
                  "mean_abs_diff_of_means_permuted": float(np.abs(cm - dm[perm[f]]).mean()),
                  "corr_of_std_same_index": float(np.corrcoef(cs, dsd)[0, 1]),
                  "corr_of_std_permuted": float(np.corrcoef(cs, dsd[perm[f]])[0, 1])}
    return out


def permtest():
    """De-normalisation check on the adapted pi05_robocasa run (cell A0, 30 frames x 4 passes), frozen criteria."""
    import re
    ck = cfg["checkpoints"]["pi05_robocasa"]
    meta = json.load(open(RUNS / "pi05_robocasa_adapted_permtest.json"))
    den = np.load(RUNS / "pi05_robocasa_adapted_permtest.npz")["denorm"]
    nrm = np.load(RUNS / "pi05_robocasa_adapted_permtest.npz")["norm"]
    rec = np.load(RUNS / "pi05_robocasa_adapted_recorded.npz")
    units = json.load(open(RUNS / "pi05_robocasa_adapted_units.json"))
    rows = meta["rows"]
    U = len(units)
    allrec = np.concatenate([rec[f"act_{i}"] for i in range(U)])
    live = allrec.std(0) > 1e-6
    inside = tot = 0
    P, R, gs, sat, per_ds = [], [], [], [], {}
    for i, r in enumerate(rows):
        if r["pass"] != 0:
            continue
        u = units[r["unit"]]
        st = json.load(open(ROOT / "data/s0a" / u["dataset"].replace("/", "__") / "meta/stats.json"))["action"]
        lo, hi = np.array(st["min"]), np.array(st["max"])
        w = 0.1 * (hi - lo)
        ok = (den[i] >= lo - w) & (den[i] <= hi + w)
        inside += int(ok[:, live].sum()); tot += int(ok[:, live].size)
        d = per_ds.setdefault(u["dataset"], {"ok": [], "dev": [], "zero_width": (hi - lo == 0).tolist()})
        d["ok"].append(ok.mean(0)); d["dev"].append(np.maximum(np.maximum(lo - den[i], den[i] - hi), 0).max(0))
        rr = rec[f"act_{r['unit']}"][r["frame"]:r["frame"] + CMP]
        P.append(den[i][:len(rr)]); R.append(rr)
        gs.append(np.sign(den[i][0, ck["grip_dim"]]) == np.sign(rr[0, ck["grip_dim"]]))
        t = [int(x) for x in re.search(r"State: ([-\d ]+);", r["prompt"]).group(1).split()]
        sat.append([x in (-1, 255) for x in t])
    P, R = np.concatenate(P), np.concatenate(R)
    pr = float(np.corrcoef(P[:, live].ravel(), R[:, live].ravel())[0, 1])
    frac = inside / tot
    dmax = max(float(np.abs(nrm[i] - nrm[i - 1]).max()) for i, r in enumerate(rows) if r["pass"] == 1)
    # expected saturation: share of |z| > 1 under the checkpoint's mean/std statistics, unit episodes
    from safetensors.numpy import load_file
    snap = glob.glob(str(pathlib.Path.home() / ".cache/huggingface/hub/models--lerobot--pi05_robocasa/snapshots/*"))[0]
    n = load_file(glob.glob(snap + "/policy_preprocessor_step_*_normalizer_processor.safetensors")[0])
    S_ = np.concatenate([rec[f"state_{i}"] for i in range(U)])
    perm = ck["adapter"]["state_dataset_index_per_checkpoint_index"]
    z = lambda X: float((np.abs((X - n["observation.state.mean"]) / (n["observation.state.std"] + 1e-8)) > 1).mean())
    out = {
        "n_passes": meta["n_passes"], "adapter": meta["adapter"],
        "frac_in_range": frac, "pearson_r_pred_vs_recorded": pr, "gripper_sign_agreement": float(np.mean(gs)),
        "sub_criteria": {"in_range_ge_0.99": bool(frac >= 0.99), "pearson_r_gt_0.3": bool(pr > 0.3),
                         "gripper_sign_ge_0.7": bool(np.mean(gs) >= 0.7)},
        "pass_as_originally_frozen": bool(frac >= 0.99 and pr > 0.3 and np.mean(gs) >= 0.7),
        "per_dim_pearson_r": [None if R[:, j].std() < 1e-6 else float(np.corrcoef(P[:, j], R[:, j])[0, 1]) for j in range(P.shape[1])],
        "in_range_by_dataset": {k: {"share_in_range_per_dim": np.mean(v["ok"], 0).round(3).tolist(),
                                    "max_excursion_outside_range_per_dim": np.max(v["dev"], 0).round(4).tolist(),
                                    "dataset_range_has_zero_width": v["zero_width"]} for k, v in per_ds.items()},
        "max_excursion_on_zero_width_dims": float(max(np.max(v["dev"], 0)[np.array(v["zero_width"])].max() for v in per_ds.values() if any(v["zero_width"]))),
        "frac_in_range_excluding_zero_width_dims": float(np.mean(np.concatenate([np.mean(v["ok"], 0)[~np.array(v["zero_width"]) & live] for v in per_ds.values()]))),
        "determinism_max_abs_diff": dmax,
        "state_tokens": {"share_saturated_adapted": float(np.mean(sat)), "max_saturated_of_16_in_a_frame": int(np.sum(sat, 1).max()),
                         "share_saturated_per_checkpoint_dim": np.mean(sat, 0).round(2).tolist(),
                         "expected_share_abs_z_gt_1_adapted": z(S_[:, perm]), "expected_share_abs_z_gt_1_unadapted": z(S_),
                         "example_prompt": rows[0]["prompt"]},
        "time_per_pass_s": meta["time_per_pass_s"], "peak_vram_gib": meta["peak_vram_gib"]}
    out["frac_in_range_amended"] = out["frac_in_range_excluding_zero_width_dims"]
    out["pass"] = bool(out["frac_in_range_amended"] >= 0.99 and pr > 0.3 and np.mean(gs) >= 0.7)
    return out


def layout_crosscheck():
    """Checkpoint normaliser statistics vs the training dataset named in lerobot/smolvla_robocasa's train config
    (metadata fetched 2026-11-13 into data/s0a/runs/layout_crosscheck_raw.json; no model run)."""
    from safetensors.numpy import load_file
    raw = json.load(open(RUNS / "layout_crosscheck_raw.json"))
    snap = glob.glob(str(pathlib.Path.home() / ".cache/huggingface/hub/models--lerobot--pi05_robocasa/snapshots/*"))[0]
    n = load_file(glob.glob(snap + "/policy_preprocessor_step_*_normalizer_processor.safetensors")[0])
    ad = cfg["checkpoints"]["pi05_robocasa"]["adapter"]
    perm = {"observation.state": ad["state_dataset_index_per_checkpoint_index"],
            "action": ad["action_dataset_index_per_checkpoint_index"]}
    out = {"dataset": raw["repo"], "dataset_revision": raw["sha"], **raw["info"], "features": {}}
    for f, pm in perm.items():
        o = {}
        for st in ("mean", "std"):
            c, d = n[f"{f}.{st}"].astype(float), np.array(raw["stats"][f][st])
            o[st] = {"checkpoint": c.round(3).tolist(), "dataset_same_index": d.round(3).tolist(),
                     "dataset_permuted": d[pm].round(3).tolist(),
                     "max_abs_diff_same_index": float(np.abs(c - d).max()), "max_abs_diff_permuted": float(np.abs(c - d[pm]).max()),
                     "corr_same_index": float(np.corrcoef(c, d)[0, 1]), "corr_permuted": float(np.corrcoef(c, d[pm])[0, 1])}
        out["features"][f] = o
    out["dataset_is_in_wrapper_order"] = True
    out["identical_to_rounding_after_permutation"] = bool(all(o[st]["max_abs_diff_permuted"] < 5e-3 for o in out["features"].values() for st in o))
    return out


def langcheck(robo):
    """Language-control pre-check on pi05_robocasa (adapter); criteria in configs/s0a.yaml."""
    ck = cfg["checkpoints"]["pi05_robocasa"]
    mL = json.load(open(RUNS / "pi05_robocasa_adapted_langcheck.json"))
    zL = np.load(RUNS / "pi05_robocasa_adapted_langcheck.npz")
    mC = json.load(open(RUNS / "pi05_robocasa_adapted_checks.json"))
    zC = np.load(RUNS / "pi05_robocasa_adapted_checks.npz")
    iL = {(r["unit"], r["frame_slot"], r["cell"], r["pass"]): i for i, r in enumerate(mL["rows"])}
    iC = {(r["unit"], r["frame_slot"], r["semantic"], r["cell"], r["pass"]): i for i, r in enumerate(mC["rows"])}
    sems, U, F, PS = list(cfg["semantics"]), len(ck["units"]), cfg["frames_per_unit"], (0, 2, 3)
    nd = lambda a, b: float(np.linalg.norm(a - b))
    floor, spread = [], []
    for u in range(U):
        fl, sp = [], []
        for f in range(F):
            for s_ in sems:
                fl += [nd(zC["norm"][iC[(u, f, s_, "A1", p)]], zC["norm"][iC[(u, f, s_, "A", p)]]) for p in PS]
            sp += [nd(zC["norm"][iC[(u, f, sems[0], "A0", p)]], zC["norm"][iC[(u, f, sems[0], "A0", q)]]) for p, q in ((0, 2), (0, 3), (2, 3))]
        floor.append(float(np.mean(fl))); spread.append(float(np.mean(sp)))
    out = {"n_passes": mL["n_passes"], "floor_per_unit": floor, "seed_spread_per_unit": spread, "alternates": {}}
    a0 = lambda u, f, p: zC["denorm"][iC[(u, f, sems[0], "A0", p)]]
    for g in ["G_nav", "G_fix", "G_goal"]:
        D, cm, bm = [], [], []
        for u in range(U):
            d = [nd(zL["norm"][iL[(u, f, g, p)]], zC["norm"][iC[(u, f, sems[0], "A0", p)]]) for f in range(F) for p in PS]
            D.append(float(np.mean(d)))
            G = np.stack([zL["denorm"][iL[(u, f, g, p)]] for f in range(F) for p in PS])
            A = np.stack([a0(u, f, p) for f in range(F) for p in PS])
            cm.append([float(G[..., 4].mean()), float(A[..., 4].mean())])
            bm.append([float(np.linalg.norm(G[..., 0:3], axis=-1).mean()), float(np.linalg.norm(A[..., 0:3], axis=-1).mean())])
        rf, rs = np.array(D) / np.array(floor), np.array(D) / np.array(spread)
        out["alternates"][g] = {"texts": sorted({r["text"] for r in mL["rows"] if r["cell"] == g}),
                                "D_per_unit": D, "D_over_floor_per_unit": rf.tolist(), "D_over_floor_median": float(np.median(rf)),
                                "units_above_floor": int((rf > 1).sum()), "D_over_seed_spread_median": float(np.median(rs)),
                                "control_mode_mean_alt_vs_A0_per_unit": cm, "base_motion_norm_alt_vs_A0_per_unit": bm,
                                "units_control_mode_higher": int(sum(x > y for x, y in cm)),
                                "units_base_motion_higher": int(sum(x > y for x, y in bm)),
                                "control_mode_mean_alt": float(np.mean([x for x, _ in cm])), "control_mode_mean_A0": float(np.mean([y for _, y in cm])),
                                "base_motion_mean_alt": float(np.mean([x for x, _ in bm])), "base_motion_mean_A0": float(np.mean([y for _, y in bm]))}
    al = out["alternates"]
    a_ = all(v["units_above_floor"] >= 8 for v in al.values()) and sum(v["D_over_floor_median"] >= 2 for v in al.values()) >= 2
    b_ = al["G_nav"]["units_control_mode_higher"] >= 8 and al["G_nav"]["units_base_motion_higher"] >= 8
    c_ = sum(v["D_over_seed_spread_median"] >= 1 for v in al.values()) >= 2
    dm = max(float(np.abs(zL["norm"][i] - zL["norm"][i - 1]).max()) for i, r in enumerate(mL["rows"]) if r["pass"] == 1)
    out.update({"sub_criteria": {"a_exceeds_wording_floor": bool(a_), "b_navigation_direction": bool(b_), "c_exceeds_seed_spread": bool(c_)},
                "pass": bool(a_ and b_ and c_), "determinism_max_abs_diff": dm})
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dl = json.load(open(ROOT / "data/s0a/download_log.json"))
    S = {"stage": "S0a checks", "date": "2026-11-13", "first_run_date": "2026-11-11", "config": "configs/s0a.yaml", "criteria": cfg["criteria"],
         "disk": {"free_gb_before_download": dl["free_gb_before"], "free_gb_after_download": dl["free_gb_after"],
                  "free_gb_at_report": shutil.disk_usage("/home").free / 1e9, "floor_gb": 40},
         "revisions": {i["repo"]: i["revision"] for i in dl["items"]},
         "amendments": cfg["amendments"],
         "checkpoints": {"pi05_robocasa": check_checkpoint("pi05_robocasa", "pi05_robocasa_adapted"),
                         "pi05_libero": check_checkpoint("pi05_libero")}}
    R = S["checkpoints"]["pi05_robocasa"]
    R["adapter"] = cfg["checkpoints"]["pi05_robocasa"]["adapter"]
    R["layout_diagnosis"] = robocasa_layout()
    R["layout_crosscheck"] = layout_crosscheck()
    R["permutation_test"] = pt = permtest()
    first = check_checkpoint("pi05_robocasa")           # 2026-11-11 run without the adapter, kept as history
    R["first_run_without_adapter"] = {"n_passes": first["n_passes"], "checks": first["checks"],
                                      "note": "state and action were in the wrong dimension order; not interpretable"}
    import subprocess   # the pi05_droid weights are deleted; its findings are taken from the committed summary
    old = json.loads(subprocess.check_output(["git", "-C", str(ROOT), "show", "4cc0052:results/phase1/s0a/summary.json"]))
    droid = {k: v for k, v in old["removed_from_s0a"]["pi05_droid"].items() if k != "note"}
    S["removed_from_s0a"] = {"pi05_droid": {**droid, "note": "removed by owner decision 2026-11-13; see "
                             "notes/droid_feasibility.md; weights deleted from the HF cache on 2026-11-13"}}
    S["second_non_libero_checkpoint"] = "open: S0a now has at most one non-LIBERO checkpoint"
    for r in S["checkpoints"].values():
        r.pop("per_unit_floor", None); r.pop("_internal", None)
    fails = [(n, c) for n, r in S["checkpoints"].items() for c, v in r["checks"].items() if v["pass"] is False]
    S["all_pass"] = len(fails) == 0
    S["failed_checks"] = [f"{n}: {c}" for n, c in fails]
    json.dump({"all_pass": S["all_pass"], "failed": S["failed_checks"]}, open(RUNS / "checks_passed.json", "w"))
    if (RUNS / "pi05_robocasa_adapted_langcheck.json").exists() and S["all_pass"]:
        R["language_control"] = langcheck(R)
        R["language_control"]["pass_as_preset"] = R["language_control"].pop("pass")
        R["language_control"]["status"] = ("undetermined (owner decision 2026-11-13): instructions clearly change the predicted chunk; "
                                           "the navigation instruction increased the base-motion output; correctness of direction is not "
                                           "established (sink position, motion frame and target direction not verified). A scene-matched "
                                           "goal check is required before S0b is frozen; it does not block the exploratory pilot")
    if (RUNS / "pi05_libero_effects.json").exists() and (RUNS / "pi05_robocasa_adapted_effects.json").exists():
        import effects_s0a
        S["pilot"] = effects_s0a.run()
    S["disk"]["free_gb_before_deleting_pi05_droid"] = 42.87
    S["disk"]["free_gb_after_deleting_pi05_droid"] = 59.51
    S.setdefault("forward_passes_run", {})
    if (RUNS / "pi05_libero_calib.json").exists() and (RUNS / "pi05_robocasa_adapted_calib.json").exists() and (RUNS / "pi05_libero_goal.json").exists():
        import calib_s0a
        S["calibration"] = calib_s0a.run()
        S["forward_passes_run"]["calibration"] = {**{k: v["n_passes"] for k, v in S["calibration"]["checkpoints"].items()},
                                                  "pi05_libero_goal_check": S["calibration"]["goal_check_libero"]["n_passes"]}
    if (ROOT / "data/s0a/speed/select.json").exists():
        import speed_eval
        S["speed_direction_test"] = speed_eval.run()
        S["calibration_conclusion"] = ("On the open-loop action proxy, reliable speed-semantic control by prompting was not established on either checkpoint.")
        S["option_2_change_checkpoint"] = "paused: No usable candidate checkpoint has been verified; download and interface-validation costs are being controlled."
        S["scope_note"] = ("This round serves the risk-semantic transfer branch only. The original \"object-intent check + safety contract\" direction "
                           "(plan_v0.1) is still to be evaluated; it is neither closed nor passed by this round.")
    S["effects_computed"] = "pilot" in S
    S["decision_rule_applied"] = False
    S["forward_passes_run"].update({n: r.get("n_passes", 0) for n, r in S["checkpoints"].items()})
    S["forward_passes_run"]["pi05_robocasa_permutation_test"] = pt["n_passes"]
    S["forward_passes_run"]["pi05_robocasa_first_run_without_adapter"] = first["n_passes"]
    S["forward_passes_run"]["pi05_robocasa_language_control"] = R.get("language_control", {}).get("n_passes", 0)
    if "pilot" in S:
        S["forward_passes_run"]["pilot_effect_cells"] = {k: v["n_effect_passes"] for k, v in S["pilot"]["checkpoints"].items()}
    json.dump(S, open(OUT / "summary.json", "w"), indent=1, default=str)
    from report_s0a import write_report
    write_report(S, OUT / "report.md")
    print("all_pass", S["all_pass"]); print("\n".join(S["failed_checks"]))


if __name__ == "__main__":
    main()
