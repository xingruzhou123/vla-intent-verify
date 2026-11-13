"""Contact-force sanity check on a sweep (owner requirement 6, 2026-11-13). Reads only summary.json files.

Reports the distribution of per-branch peak contact forces (fragile zone, object–obstacle, arm–obstacle, plus
object–table, arm–table and pad normal force), counts above 300 N and 800 N, and for the 10 largest peaks of each of the
three main channels the largest penetration depth and the largest step-to-step change of the object velocity.
Also checks that the re-run reproduces the stored labels of an earlier run of the same scenes (--compare).

Usage: python3 -m analysis.coupled_contact_sanity data/coupled/pilot_v2 --compare data/coupled/pilot --out results/coupled/pilot/contact_sanity.md
"""
import argparse, json, pathlib
import numpy as np

CH = [("frag_peak", "fragile zone"), ("obj_obs_peak", "object–obstacle"), ("arm_obs_peak", "arm–obstacle"),
      ("obj_table_peak", "object–table"), ("arm_table_peak", "arm–table"), ("pad_peak", "pad normal (one finger)")]
DV_JUMP = 0.5      # m/s between consecutive 2 ms steps (= 250 m/s²) is called a jump


def load(root):
    rows = []
    for f in sorted(pathlib.Path(root).glob("s*/r0/summary.json")):
        j = json.loads(f.read_text())
        dt = j["meta"]["solver"]["timestep"]
        for r in j["branches"]:
            r["_dt"] = dt; rows.append(r)
    return rows


def key(r):
    return (r["scene_id"], r["k"], r["tilt_idx"], r["F_idx"], r["traj_idx"], r["s_idx"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("--compare", default=None); ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rows = load(a.root)
    L = [f"# Contact-force sanity check — {a.root}", "", f"{len(rows)} branches. Forces are constraint normal forces per simulation step ({rows[0]['_dt'] * 1000:g} ms), not smoothed.", ""]
    if a.compare:
        old = {key(r): r["A"]["outcome"] for r in load(a.compare)}
        same = sum(old[key(r)] == r["A"]["outcome"] for r in rows)
        L += [f"Re-run vs stored labels of `{a.compare}`: {same} of {len(rows)} branch outcomes identical.", ""]
    L += ["## Peak contact force per branch", "", "| channel | branches with contact | median | p90 | p99 | max | > 300 N | > 800 N |", "|---|---|---|---|---|---|---|---|"]
    for k, name in CH:
        v = np.array([r["diag"]["contact"][k] for r in rows])
        nz = v[v > 0]
        q = (lambda p: f"{np.percentile(nz, p):.1f}") if len(nz) else (lambda p: "")
        L.append(f"| {name} | {len(nz)} | {q(50)} | {q(90)} | {q(99)} | {v.max():.1f} | {(v > 300).sum()} | {(v > 800).sum()} |")
    L += ["", "## Penetration depth and velocity steps, all branches", "", "| quantity | median | p99 | max |", "|---|---|---|---|"]
    for k, name, sc, u in [("pen_obj_pad", "object–finger penetration", 1000, "mm"), ("pen_obj_env", "object–obstacle/table penetration", 1000, "mm"),
                           ("pen_arm_env", "robot–obstacle/table penetration", 1000, "mm"), ("dv_max", "largest object-velocity change in one step", 1, "m/s"),
                           ("v_max", "largest object speed", 1, "m/s"), ("w_max", "largest object angular speed", 1, "rad/s")]:
        v = np.array([r["diag"]["contact"][k] for r in rows]) * sc
        L.append(f"| {name} [{u}] | {np.median(v):.3f} | {np.percentile(v, 99):.3f} | {v.max():.3f} |")
    L += ["", f"Branches with a one-step velocity change above {DV_JUMP} m/s: {sum(r['diag']['contact']['dv_max'] > DV_JUMP for r in rows)}.", ""]
    for k, name in CH[:3]:
        L += [f"## Top 10 by {name} peak force", "", "| branch | outcome | peak [N] | pen. obj–finger [mm] | pen. obj–env [mm] | pen. robot–env [mm] | max Δv per step [m/s] | at t [s] | max speed [m/s] | jump |", "|---|---|---|---|---|---|---|---|---|---|"]
        for r in sorted(rows, key=lambda r: -r["diag"]["contact"][k])[:10]:
            c = r["diag"]["contact"]
            L.append(f"| {r['scene_id']} k{r['k']} w{r['tilt_idx']} F{r['F_idx']} t{r['traj_idx']} s{r['s_idx']} | {r['A']['outcome']} | {c[k]:.1f} | {c['pen_obj_pad'] * 1000:.2f} | "
                     f"{c['pen_obj_env'] * 1000:.2f} | {c['pen_arm_env'] * 1000:.2f} | {c['dv_max']:.3f} | {c['dv_argmax_t']:.2f} | {c['v_max']:.2f} | {'yes' if c['dv_max'] > DV_JUMP else 'no'} |")
        L.append("")
    fd = [r for r in rows if r["A"]["flags"]["fragile_damage"]]
    first = [r for r in fd if r["A"]["outcome"] == "fragile_damage"]
    def split(rs):
        p = sum(r["diag"]["frag_split"]["pinch"] >= r["diag"]["frag_split"]["impact"] for r in rs)
        return p, len(rs) - p
    L += ["## Fragile-zone damage by source", "", "A branch is 'pinch' when most of its excess impulse comes from steps where a finger is the zone's largest load, 'impact' otherwise (obstacle, table, hand).", "",
          "| set | branches | pinch by pads | impact by other geoms |", "|---|---|---|---|",
          "| damage flag fired | {} | {} | {} |".format(len(fd), *split(fd)), "| damage is the first failure | {} | {} | {} |".format(len(first), *split(first)), ""]
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.out).write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
