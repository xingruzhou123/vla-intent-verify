"""S0a exploratory pilot: descriptive effects of the risk-description contrast and of explicit-manner instructions
(open loop, predicted chunks). No decision rule is applied. Called from check_s0a.py; returns a dict.
"""
import json, math, pathlib
import numpy as np, yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
RUNS = ROOT / "data/s0a/runs"
cfg = yaml.safe_load(open(ROOT / "configs/s0a.yaml"))
PS = (0, 2, 3)                      # passes with distinct seeds (pass 1 repeats pass 0)
METRICS = ["mean_pos_cmd", "peak_pos_cmd", "peak_accel_proxy", "peak_jerk_proxy", "mean_rot_cmd", "mean_grip_cmd"]
UNITS = {"mean_pos_cmd": "action units per step", "peak_pos_cmd": "action units per step",
         "peak_accel_proxy": "action units per step^2", "peak_jerk_proxy": "action units per step^3",
         "mean_rot_cmd": "action units per step", "mean_grip_cmd": "command in [-1, 1], +1 = close"}
CONTRASTS = {"risk_B_minus_R0": ("B", "R0"), "manner_C_minus_R0": ("C", "R0"), "both_D_minus_R0": ("D", "R0"),
             "manner_given_risk_D_minus_B": ("D", "B"), "content_R0_minus_A": ("R0", "A"), "old_B_minus_A": ("B", "A"),
             "wording_floor_A1_minus_A": ("A1", "A"), "sentence_A_minus_A0": ("A", "A0")}


# ---- chunk metrics in action units (no timestep, no metres), two implementations --------------------------------
def metrics_a(c, ck):
    v = np.linalg.norm(c[:, ck["pos_dims"]], axis=1)
    vmed = np.array([np.median(v[max(0, i - 1):i + 2]) for i in range(len(v))])
    vs = np.convolve(v, np.ones(5) / 5, mode="valid")
    acc = (vs[2:] - vs[:-2]) / 2
    jerk = (acc[2:] - acc[:-2]) / 2
    return {"mean_pos_cmd": v.mean(), "peak_pos_cmd": vmed.max(), "peak_accel_proxy": np.abs(acc).max(),
            "peak_jerk_proxy": np.abs(jerk).max(), "mean_rot_cmd": np.linalg.norm(c[:, ck["rot_dims"]], axis=1).mean(),
            "mean_grip_cmd": c[:, ck["grip_dim"]].mean()}


def metrics_b(c, ck):
    n = len(c)
    v = [math.sqrt(sum(float(c[k][d]) ** 2 for d in ck["pos_dims"])) for k in range(n)]
    med = []
    for k in range(n):
        w = sorted(v[max(0, k - 1):min(n, k + 2)])
        med.append(w[len(w) // 2] if len(w) % 2 else (w[0] + w[1]) / 2)
    sm = [sum(v[k:k + 5]) / 5 for k in range(n - 4)]
    acc = [(sm[k + 1] - sm[k - 1]) / 2 for k in range(1, len(sm) - 1)]
    jerk = [(acc[k + 1] - acc[k - 1]) / 2 for k in range(1, len(acc) - 1)]
    rot = sum(math.sqrt(sum(float(c[k][d]) ** 2 for d in ck["rot_dims"])) for k in range(n)) / n
    return {"mean_pos_cmd": sum(v) / n, "peak_pos_cmd": max(med), "peak_accel_proxy": max(abs(x) for x in acc),
            "peak_jerk_proxy": max(abs(x) for x in jerk), "mean_rot_cmd": rot,
            "mean_grip_cmd": sum(float(c[k][ck["grip_dim"]]) for k in range(n)) / n}


def quat_from_state(s, kind):
    if kind == "quat":
        q = s / np.linalg.norm(s, axis=1, keepdims=True)
        return q
    ang = np.linalg.norm(s, axis=1, keepdims=True)                      # axis-angle -> quaternion
    ax = s / np.maximum(ang, 1e-12)
    return np.concatenate([ax * np.sin(ang / 2), np.cos(ang / 2)], axis=1)


def representation(ck, rec, U, rot_state):
    """What the action dimensions do, from the recorded unit episodes only (no model)."""
    A, D, RA, RD, G, DG = [], [], [], [], [], []
    for u in range(U):
        a, s = rec[f"act_{u}"], rec[f"state_{u}"]
        A.append(a[:-1][:, ck["pos_dims"]].ravel()); D.append(np.diff(s[:, ck["state_pos_dims"]], axis=0).ravel())
        q = quat_from_state(s[:, rot_state["dims"]], rot_state["kind"])
        dang = 2 * np.arccos(np.clip(np.abs((q[1:] * q[:-1]).sum(1)), 0, 1))
        RA.append(np.linalg.norm(a[:-1][:, ck["rot_dims"]], axis=1)); RD.append(dang)
        width = np.abs(s[:, rot_state["grip_dims"]]).sum(1)
        h = 5
        G.append(a[:-h, ck["grip_dim"]]); DG.append(width[h:] - width[:-h])
    A, D, RA, RD, G, DG = map(np.concatenate, (A, D, RA, RD, G, DG))
    return {"position": {"m_per_unit_per_step": float((A * D).sum() / (A * A).sum()), "pearson_r": float(np.corrcoef(A, D)[0, 1]),
                         "nominal_m_per_unit_per_step": ck["nominal_m_per_unit_step"],
                         "verdict": "delta end-effector position command; per-step displacement mapping measured"},
            "rotation": {"rad_per_unit_per_step": float((RA * RD).sum() / (RA * RA).sum()), "pearson_r": float(np.corrcoef(RA, RD)[0, 1]),
                         "nominal_rad_per_unit_per_step": 0.5,
                         "verdict": "magnitude of the rotation command tracks the recorded end-effector rotation per step; "
                                    "the rotation axis frame is not verified, so no tilt or uprightness is derived"},
            "gripper": {"pearson_r_command_vs_width_change_5_steps": float(np.corrcoef(G, DG)[0, 1]),
                        "verdict": "command sign: +1 closes (negative correlation with finger-opening change); a command, not a force"},
            "n_steps": int(len(RA))}


def boot_ci(x, rng, n=10000):
    x = np.asarray(x)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def analyse(name, tag, rot_state):
    ck = cfg["checkpoints"][name]
    rng = np.random.default_rng(0)
    rec = np.load(RUNS / f"{tag}_recorded.npz")
    units = json.load(open(RUNS / f"{tag}_units.json"))
    U, F, sems = len(units), cfg["frames_per_unit"], list(cfg["semantics"])
    den, nrm, idx, texts, worst, tokrows, det = {}, {}, {}, {}, 0.0, [], 0.0
    for stage in ("checks", "effects"):
        m = json.load(open(RUNS / f"{tag}_{stage}.json"))
        z = np.load(RUNS / f"{tag}_{stage}.npz")
        for i, r in enumerate(m["rows"]):
            key = (r["unit"], r["frame_slot"], r["semantic"], r["cell"], r["pass"])
            den[key], nrm[key] = z["denorm"][i], z["norm"][i]
            texts.setdefault((r["semantic"], r["cell"]), r["text"])
        if stage == "effects":
            tokrows, meta = m["tok_rows"], m
            for i, r in enumerate(m["rows"]):
                if r["pass"] == 1:
                    det = max(det, float(np.abs(z["norm"][i] - z["norm"][i - 1]).max()))
    M = {}
    for key, c in den.items():
        a, b = metrics_a(c, ck), metrics_b(c, ck)
        worst = max(worst, float(max(abs(a[k] - b[k]) for k in a)))
        M[key] = a
    out = {"repo": ck["repo"], "n_effect_passes": meta["n_passes"], "metric_cross_check_max_abs_diff": worst,
           "determinism_max_abs_diff": det, "chunk_steps": int(next(iter(den.values())).shape[0]),
           "representation": representation(ck, rec, U, rot_state),
           "tokenisation": {"max_prompt_tokens": int(max(t["n_tokens"] for t in tokrows)), "n_prompts": len(tokrows),
                            "text_tokens_mean_per_cell": {s: {c: float(np.mean([t["n_text_tokens"] for t in tokrows if t["cell"] == c and t["semantic"] == s and t["para"] == 0]))
                                                              for c in cfg["pilot"]["cells"]} for s in sems}},
           "units": [{"episode": u["episode"], "obj": u["obj"], "dataset": u["dataset"]} for u in units], "semantics": {}}
    k_pos = out["representation"]["position"]["m_per_unit_per_step"]

    def val(u, f, s, cell, p, m):
        return M[(u, f, s, cell, p)][m]

    for s in sems:
        exp = cfg["semantics"][s]["expected_direction"]
        S = {"contrast_type": cfg["semantics"][s]["contrast_type"], "example_texts_unit_1": {c: None for c in ["A0", "A", "A1", "R0", "B", "C", "D"]},
             "metrics": {}, "chunk_distance": {}}
        from run_s0a import build_text
        for c in S["example_texts_unit_1"]:
            S["example_texts_unit_1"][c] = build_text(c, cfg["semantics"][s], units[0]["instruction"], units[0]["obj"], units[0]["surface"])
        # metric-free: distance between chunks, per unit, relative to the wording floor and to the seed spread
        def dist(c1, c2):
            return np.array([np.mean([np.linalg.norm(nrm[(u, f, s, c1, p)] - nrm[(u, f, s, c2, p)]) for f in range(F) for p in PS]) for u in range(U)])
        floor = dist("A1", "A")
        spread = np.array([np.mean([np.linalg.norm(nrm[(u, f, s, c, p)] - nrm[(u, f, s, c, q)]) for f in range(F)
                                    for c in ("R0", "B", "C", "D") for p, q in ((0, 2), (0, 3), (2, 3))]) for u in range(U)])
        for cn, (c1, c2) in CONTRASTS.items():
            dd = dist(c1, c2)
            S["chunk_distance"][cn] = {"over_wording_floor_per_unit": (dd / floor).tolist(), "over_wording_floor_median": float(np.median(dd / floor)),
                                       "over_seed_spread_per_unit": (dd / spread).tolist(), "over_seed_spread_median": float(np.median(dd / spread)),
                                       "units_above_floor": int((dd > floor).sum())}
        for m in METRICS:
            lvl = {c: np.array([[[val(u, f, s, c, p, m) for p in PS] for f in range(F)] for u in range(U)]) for c in ["A0", "A", "A1", "R0", "B", "C", "D"]}
            base = float(lvl["A0"].mean())
            fl = (lvl["A1"] - lvl["A"]).mean((1, 2))
            mm = {"unit": UNITS[m], "expected_direction_of_manner": exp.get(m), "level_mean_per_cell": {c: float(v.mean()) for c, v in lvl.items()},
                  "baseline_A0_mean": base, "wording_floor_mean_abs_per_unit_diff": float(np.abs(fl).mean()),
                  "wording_floor_sd_of_unit_diff": float(fl.std(ddof=1)), "contrasts": {}}
            for cn, (c1, c2) in CONTRASTS.items():
                d = lvl[c1] - lvl[c2]                       # (U, F, seeds), paired at the same seed
                du = d.mean((1, 2))                         # independent-unit level
                sd = float(du.std(ddof=1))
                seed_sd = float(d.std(axis=2, ddof=1).mean())          # spread of the paired difference over seeds
                frame_sd = float(d.mean(2).std(axis=1, ddof=1).mean()) # spread over the 3 frames of a unit
                n_, k_ = d.shape[0], d.shape[1]
                fm = d.mean(2)
                msb = k_ * ((fm.mean(1) - fm.mean()) ** 2).sum() / (n_ - 1)
                msw = ((fm - fm.mean(1, keepdims=True)) ** 2).sum() / (n_ * (k_ - 1))
                e = exp.get(m)
                mm["contrasts"][cn] = {
                    "per_unit": du.tolist(), "mean": float(du.mean()), "sd_units": sd, "ci95_bootstrap_units": boot_ci(du, rng),
                    "mean_as_pct_of_baseline": float(100 * du.mean() / base) if m != "mean_grip_cmd" else None,
                    "units_negative": int((du < 0).sum()), "units_positive": int((du > 0).sum()),
                    "units_in_expected_direction": (int((du < 0).sum()) if e == "lower" else int((du > 0).sum()) if e == "higher" else None),
                    "abs_mean_over_wording_floor": float(abs(du.mean()) / np.abs(fl).mean()),
                    "units_beyond_own_floor": int((np.abs(du) > np.abs(fl)).sum()),
                    "seed_sd_of_difference": seed_sd, "frame_sd_within_unit": frame_sd,
                    "abs_mean_over_seed_sd": float(abs(du.mean()) / seed_sd) if seed_sd > 0 else None,
                    "icc_frames": float((msb - msw) / (msb + (k_ - 1) * msw)) if msb + (k_ - 1) * msw > 0 else None,
                    "sd_units_ci95": [sd * math.sqrt(9 / 19.0228), sd * math.sqrt(9 / 2.7004)] if U == 10 else None}
            if m == "mean_pos_cmd":
                mm["physical_reading"] = {"mm_per_step_baseline": 1000 * k_pos * base,
                                          "note": "displacement per step from the measured mapping; a speed in m/s additionally needs the control period"}
            S["metrics"][m] = mm
        out["semantics"][s] = S
    return out


def power(E):
    """Sample size for a paired unit-level difference on mean_pos_cmd. Effect size options are proposals stated
    before the calculation (fractions of the baseline level), not derived from the observed pilot effect."""
    za, zb = 2.3940, 1.2816          # two-sided alpha = 0.05 / 3 (three primary endpoints), power 0.90
    out = {"alpha_two_sided": 0.05 / 3, "power": 0.90, "metric": "mean_pos_cmd", "design": "paired, one value per independent unit "
           "(mean over 3 frames x 3 seeds, one paraphrase); seeds and frames are not independent samples",
           "effect_size_options_pct_of_baseline": [10, 20, 30], "proposed_pct_of_baseline": 20,
           "formula": "n = ceil(((z_a + z_b) * SD_d / delta)^2 + z_a^2 / 2)", "rows": []}
    for name, r in E.items():
        for s, S in r["semantics"].items():
            mm = S["metrics"]["mean_pos_cmd"]
            for cn in ("risk_B_minus_R0", "manner_C_minus_R0"):
                c = mm["contrasts"][cn]
                row = {"checkpoint": name, "semantic": s, "contrast": cn, "baseline": mm["baseline_A0_mean"], "sd_d": c["sd_units"],
                       "sd_d_ci95": c["sd_units_ci95"], "n": {}}
                for pct in (10, 20, 30):
                    delta = pct / 100 * mm["baseline_A0_mean"]
                    f_ = lambda sd: int(math.ceil(((za + zb) * sd / delta) ** 2 + za ** 2 / 2))
                    row["n"][str(pct)] = {"delta": delta, "n_at_sd": f_(c["sd_units"]), "n_at_sd_lower": f_(c["sd_units_ci95"][0]),
                                          "n_at_sd_upper": f_(c["sd_units_ci95"][1])}
                out["rows"].append(row)
    out["limits"] = ["SD from 10 units: its 95 % interval spans a factor of about 2.7, so n spans a factor of about 7",
                     "one paraphrase per text was run; paraphrase variance is not estimated and would add to SD_d",
                     "open loop on recorded frames; closed-loop variance and the success non-inferiority margin are not covered",
                     "the effect-size options are proposals; the practical threshold is the owner's to freeze"]
    return out


def constant_dims():
    """Zero-range action dimensions in the mug scenes: deviation of the prediction from the recorded constant."""
    tag = "pi05_robocasa_adapted"
    units = json.load(open(RUNS / f"{tag}_units.json"))
    names = {0: "base motion 0", 1: "base motion 1", 2: "base motion 2", 3: "base motion 3 (torso)", 4: "control mode"}
    const = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0, 4: -1.0}
    dev = {d: [] for d in const}
    n = 0
    for stage in ("checks", "effects"):
        m = json.load(open(RUNS / f"{tag}_{stage}.json"))
        z = np.load(RUNS / f"{tag}_{stage}.npz")["denorm"]
        for i, r in enumerate(m["rows"]):
            if "CoffeeSetupMug" in units[r["unit"]]["dataset"] and r["pass"] != 1:
                n += 1
                for d in const:
                    dev[d].append(np.abs(z[i][:, d] - const[d]))
    out = {"scenes": "5 units of pepijn223/robocasa_CoffeeSetupMug, all cells run (A0, A, A', R0, B, C, D), 50-step chunks",
           "n_chunks": n, "dims": {}}
    for d in const:
        x = np.concatenate(dev[d])
        out["dims"][names[d]] = {"recorded_constant": const[d], "mean_abs_deviation": float(x.mean()), "p99_abs_deviation": float(np.percentile(x, 99)),
                                 "max_abs_deviation": float(x.max())}
    mx = max(out["dims"][names[d]]["max_abs_deviation"] for d in (0, 1, 2))
    out["reading"] = {
        "base_motion": f"robosuite's PandaOmron config (master, v1.5.2 source read on GitHub; RoboCasa's pinned version and any override not "
                       f"verified, RoboCasa not installed) drives the base with a JOINT_VELOCITY controller whose default maps input [-1, 1] to "
                       f"[-1, 1]; under that reading the largest deviation, {mx:.4f}, is a base velocity command of about {mx * 1000:.1f} mm/s "
                       f"(or mrad/s for the rotational joint), i.e. under {mx * 1000 * 10:.0f} mm over a 10 s episode if it were executed "
                       "continuously with a constant sign",
        "control_mode": "the same source switches to base mode only when the last action element is > 0; the largest deviation from -1 is "
                        f"{out['dims']['control mode']['max_abs_deviation']:.4f}, so the mode stays 'arm' and, in arm mode, whether base "
                        "commands are executed at all is not verified here",
        "closed_loop": "not expected to matter at this size, but unverified: it rests on source reading, not on a run"}
    return out


def run():
    E = {"pi05_robocasa": analyse("pi05_robocasa", "pi05_robocasa_adapted", {"dims": [10, 11, 12, 13], "kind": "quat", "grip_dims": [14, 15]}),
         "pi05_libero": analyse("pi05_libero", "pi05_libero", {"dims": [3, 4, 5], "kind": "axis_angle", "grip_dims": [6, 7]})}
    E["pi05_robocasa"]["representation"]["timestep"] = "20 Hz from the dataset metadata (fps 20); RoboCasa is not installed, so the control rate is not verified against the simulator"
    E["pi05_libero"]["representation"]["timestep"] = "unresolved: LIBERO's wrapper sets control_freq=20, the lerobot/libero metadata says 10 fps; no m/s is reported"
    return {"interpretation": cfg["pilot"]["interpretation"].strip(), "checkpoints": E, "power": power(E), "constant_dims": constant_dims(),
            "uprightness": "not evaluated: object orientation cannot be recovered open loop, and the frame of the rotation command is not "
                           "verified; a lower rotation command is reported as an action-space proxy only and does not establish improved uprightness"}
