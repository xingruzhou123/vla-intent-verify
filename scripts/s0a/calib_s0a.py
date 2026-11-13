"""S0a calibration round: analysis per configs/s0a_calibration.yaml (revision 2). Returns a dict; called from
check_s0a.py. The exit rule is applied to pi05_robocasa only; the Phase-1 decision rule is not applied."""
import json, math, pathlib
import numpy as np, yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
RUNS = ROOT / "data/s0a/runs"
cfg = yaml.safe_load(open(ROOT / "configs/s0a.yaml"))
C = yaml.safe_load(open(ROOT / "configs/s0a_calibration.yaml"))
PHASES = ["approach", "carry", "place"]
N = 10


def pos10_a(c, ck):
    return float(np.linalg.norm(c[:N][:, ck["pos_dims"]], axis=1).mean())


def pos10_b(c, ck):                                   # independent second implementation
    return sum(math.sqrt(sum(float(c[k][d]) ** 2 for d in ck["pos_dims"])) for k in range(N)) / N


def boot(x, rng, n=10000):
    x = np.asarray(x, float)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def summ(x, rng):
    x = np.asarray(x, float)
    return {"per_unit": x.tolist(), "mean": float(x.mean()), "median": float(np.median(x)), "sd_units": float(x.std(ddof=1)),
            "ci95_bootstrap_units": boot(x, rng), "units_negative": int((x < 0).sum()), "units_positive": int((x > 0).sum()), "n_units": len(x)}


def analyse(name, tag):
    ck = cfg["checkpoints"][name]
    rng = np.random.default_rng(0)
    m = json.load(open(RUNS / f"{tag}_calib.json"))
    z = np.load(RUNS / f"{tag}_calib.npz")["denorm"]
    units = json.load(open(RUNS / f"{tag}_units.json"))
    U = len(units)
    worst, acc, texts, maxtok = 0.0, {}, {}, 0
    for i, r in enumerate(m["rows"]):
        a, b = pos10_a(z[i], ck), pos10_b(z[i], ck)
        worst = max(worst, abs(a - b))
        acc.setdefault((r["unit"], r["frame_slot"], r["part"], r["family"], r["k"]), []).append(a)
        texts.setdefault((r["part"], r["family"], r["k"]), r["text"]) if r["unit"] == 0 else None
        maxtok = max(maxtok, r["n_tokens"])
    V = {k: float(np.mean(v)) for k, v in acc.items()}          # mean over the 3 seeds

    def val(u, slots, part, fam, k):
        return float(np.mean([V[(u, f, part, fam, k)] for f in slots]))

    excl = {(e["dataset"], e["episode"]) for e in C["exclusions"]["fragile"].get(name, [])}
    out = {"repo": ck["repo"], "n_passes": m["n_passes"], "max_prompt_tokens": maxtok, "proxy_cross_check_max_abs_diff": worst,
           "example_texts_unit_1": {f"{p}:{f}:{k}": t for (p, f, k), t in sorted(texts.items())}, "views": {}}
    views = {"all_frames": [0, 1, 2], "approach": [0], "carry": [1], "place": [2], "carry_and_place": [1, 2]}
    for vname, slots in views.items():
        base = np.array([val(u, slots, "M", "base", 0) for u in range(U)])
        neut = np.array([[val(u, slots, "M", "neutral", k) for k in range(6)] for u in range(U)])
        scale = neut.std(axis=1, ddof=1)
        nmean = neut.mean(1)
        R = {"base_level": summ(base, rng), "neutral_mean_minus_base": summ(nmean - base, rng), "wording_scale_per_unit": scale.tolist(),
             "wording_scale_mean": float(scale.mean()), "wording_scale_as_pct_of_base_mean": float(100 * scale.mean() / base.mean()),
             "neutral_minus_base_per_sentence_mean": (neut - base[:, None]).mean(0).tolist(), "instructions": {}}
        fam_vals = {}
        for fam in ("slow", "quick", "gentle", "upright"):
            X = np.array([[val(u, slots, "M", fam, k) for k in range(3)] for u in range(U)])
            fam_vals[fam] = X
            D = X - base[:, None]
            Dn = X - nmean[:, None]
            passes = (D < 0).all(1) & (D.mean(1) < -2 * scale)
            R["instructions"][fam] = {
                "delta_vs_base": summ(D.mean(1), rng), "delta_vs_base_pct_of_base": float(100 * D.mean() / base.mean()),
                "delta_vs_base_per_paraphrase": [summ(D[:, k], rng) for k in range(3)],
                "delta_vs_neutral_mean": summ(Dn.mean(1), rng),
                "delta_over_wording_scale_per_unit": (D.mean(1) / scale).tolist(),
                "units_all_paraphrases_negative": int((D < 0).all(1).sum()), "units_all_paraphrases_positive": int((D > 0).all(1).sum()),
                "units_mean_below_minus_2_scale": int((D.mean(1) < -2 * scale).sum()), "units_mean_above_plus_2_scale": int((D.mean(1) > 2 * scale).sum()),
                "units_passing_decrease_rule": int(passes.sum()), "unit_pass_flags": passes.tolist()}
        SQ = fam_vals["slow"] - fam_vals["quick"]
        pq = (SQ < 0).all(1) & (SQ.mean(1) < -2 * math.sqrt(2) * scale)
        R["slow_minus_quick"] = {**summ(SQ.mean(1), rng), "pct_of_base": float(100 * SQ.mean() / base.mean()),
                                 "per_paraphrase_pair": [summ(SQ[:, k], rng) for k in range(3)],
                                 "units_all_pairs_negative": int((SQ < 0).all(1).sum()),
                                 "units_mean_below_threshold": int((SQ.mean(1) < -2 * math.sqrt(2) * scale).sum()),
                                 "units_passing": int(pq.sum()), "unit_pass_flags": pq.tolist(),
                                 "over_wording_scale_per_unit": (SQ.mean(1) / scale).tolist()}
        # risk-description contrasts (descriptive), wording scale from the 6 prefix neutrals
        pn = np.array([[val(u, slots, "R", "neutral", k) for k in range(6)] for u in range(U)])
        pscale = pn.std(axis=1, ddof=1)
        R["prefix_wording_scale_per_unit"] = pscale.tolist()
        R["prefix_neutral_mean_minus_base"] = summ(pn.mean(1) - base, rng)
        R["risk"] = {}
        for sem in ("hot_full", "fragile"):
            keep = [u for u in range(U) if not (sem == "fragile" and (units[u]["dataset"], units[u]["episode"]) in excl)]
            hi = np.array([[val(u, slots, "R", f"{sem}:high_risk", k) for k in range(3)] for u in keep])
            lo = np.array([[val(u, slots, "R", f"{sem}:low_risk", k) for k in range(3)] for u in keep])
            D = hi - lo
            sc = pscale[keep]
            R["risk"][sem] = {"units_used": [u + 1 for u in keep], "high_minus_low": summ(D.mean(1), rng),
                              "pct_of_base": float(100 * D.mean() / base[keep].mean()),
                              "per_paraphrase": [summ(D[:, k], rng) for k in range(3)],
                              "over_wording_scale_per_unit": (D.mean(1) / sc).tolist(),
                              "units_all_paraphrases_negative": int((D < 0).all(1).sum()), "units_all_paraphrases_positive": int((D > 0).all(1).sum()),
                              "units_mean_below_minus_2_scale": int((D.mean(1) < -2 * sc).sum()), "units_mean_above_plus_2_scale": int((D.mean(1) > 2 * sc).sum()),
                              "low_risk_minus_neutral_mean": summ(lo.mean(1) - pn[keep].mean(1), rng)}
        out["views"][vname] = R
    return out


def goal_check():
    name = tag = "pi05_libero"
    ck = cfg["checkpoints"][name]
    G = C["goal_check"][name]
    T = {k: np.array(v) for k, v in G["targets_m"].items()}
    m = json.load(open(RUNS / f"{tag}_goal.json"))
    z = np.load(RUNS / f"{tag}_goal.npz")["denorm"]
    units = json.load(open(RUNS / f"{tag}_units.json"))
    dist = {(d["unit"], d["slot"], d["alt"]): d for d in json.load(open(RUNS / "libero_goal_distinguishability.json"))}
    disp = {(r["unit"], r["frame_slot"], r["text"], r["seed"]): z[i][:N][:, ck["pos_dims"]].sum(0) for i, r in enumerate(m["rows"])}
    rows = []
    for (u, slot, text, seed), d in disp.items():
        orig = units[u]["instruction"]
        if text == orig:
            continue
        info = dist[(u, slot, text)]
        delta = d - disp[(u, slot, orig, seed)]
        e = T[text] - T[orig]
        rows.append({"unit": u + 1, "phase": PHASES[slot], "orig": orig, "alt": text, "seed": seed,
                     "cos": float(delta @ e / (np.linalg.norm(delta) * np.linalg.norm(e))), "delta_norm": float(np.linalg.norm(delta)),
                     "orig_disp_norm": float(np.linalg.norm(disp[(u, slot, orig, seed)])),
                     "angle_deg": info["angle_between_target_directions_deg"], "excluded": info["angle_between_target_directions_deg"] < 30})
    use = [r for r in rows if not r["excluded"]]
    cs = np.array([r["cos"] for r in use])
    um = {u: float(np.mean([r["cos"] for r in use if r["unit"] == u])) for u in sorted({r["unit"] for r in use})}
    # sanity: under the original instruction the displacement points towards the original target
    rec = np.load(RUNS / f"{tag}_recorded.npz")
    san = []
    for (u, slot, text, seed), d in disp.items():
        if text == units[u]["instruction"]:
            p = rec[f"state_{u}"][units[u]["frames"][slot], :3]
            v = T[text] - p
            san.append(float(d @ v / (np.linalg.norm(d) * np.linalg.norm(v))))
    crit = {"share_cos_positive_ge_0.8": bool((cs > 0).mean() >= 0.8), "units_mean_cos_positive_ge_4_of_5": bool(sum(v > 0 for v in um.values()) >= 4),
            "median_cos_ge_0.3": bool(np.median(cs) >= 0.3)}
    by_phase = {ph: {"n": int(sum(r["phase"] == ph for r in use)), "share_cos_positive": float(np.mean([r["cos"] > 0 for r in use if r["phase"] == ph])),
                     "median_cos": float(np.median([r["cos"] for r in use if r["phase"] == ph])),
                     "median_delta_over_orig_disp": float(np.median([r["delta_norm"] / r["orig_disp_norm"] for r in use if r["phase"] == ph]))}
                for ph in ("carry", "place")}
    pairs = {}
    for r in use:
        pairs.setdefault((r["unit"], r["phase"], r["alt"]), []).append(r["cos"])
    return {"n_passes": m["n_passes"], "n_comparisons": len(use), "n_excluded": len(rows) - len(use), "share_cos_positive": float((cs > 0).mean()),
            "median_cos": float(np.median(cs)), "mean_cos": float(cs.mean()), "unit_mean_cos": um, "by_phase": by_phase,
            "per_comparison_mean_cos": [{"unit": k[0], "phase": k[1], "alternate": k[2], "mean_cos": float(np.mean(v))} for k, v in sorted(pairs.items())],
            "sanity_cos_original_instruction_towards_original_target": {"median": float(np.median(san)), "share_positive": float(np.mean(np.array(san) > 0))},
            "sub_criteria": crit, "pass": bool(all(crit.values()))}


def run():
    E = {"pi05_robocasa": analyse("pi05_robocasa", "pi05_robocasa_adapted"), "pi05_libero": analyse("pi05_libero", "pi05_libero")}
    A = E["pi05_robocasa"]["views"]["all_frames"]
    slow_ok = A["instructions"]["slow"]["units_passing_decrease_rule"] >= 8
    inv_ok = A["slow_minus_quick"]["units_passing"] >= 8
    G = goal_check()
    ex = {"applies_to": "pi05_robocasa, mean over the unit's three frames",
          "slowly_units_passing": A["instructions"]["slow"]["units_passing_decrease_rule"], "slowly_criterion_met": bool(slow_ok),
          "inverted_units_passing": A["slow_minus_quick"]["units_passing"], "inverted_criterion_met": bool(inv_ok),
          "reliable_speed_control": bool(slow_ok and inv_ok),
          "branch": C["exit_rule"]["branches"]["reliable" if (slow_ok and inv_ok) else "not_reliable"],
          "attribution": " ".join(C["exit_rule"]["attribution"].split())}
    st = {"goal instruction changes the target correctly": {"pi05_robocasa": "not verified", "pi05_libero": "checked this round: " + ("pass" if G["pass"] else "not passed as pre-set")},
          "speed instruction changes the action proxy as expected": {
              "pi05_robocasa": f"checked this round: slowly {A['instructions']['slow']['units_passing_decrease_rule']}/10 units pass, slowly < quickly {A['slow_minus_quick']['units_passing']}/10",
              "pi05_libero": (lambda L: f"checked this round: slowly {L['instructions']['slow']['units_passing_decrease_rule']}/10 units pass, slowly < quickly {L['slow_minus_quick']['units_passing']}/10")(E["pi05_libero"]["views"]["all_frames"])}}
    return {"config": "configs/s0a_calibration.yaml (revision 2, commit 85dfe0d)", "primary_proxy": " ".join(C["primary_proxy"].split()),
            "checkpoints": E, "goal_check_libero": G, "goal_check_robocasa": " ".join(C["goal_check"]["pi05_robocasa"].split()),
            "exit_rule": ex, "status_table": st, "decision_rule_applied": False}
