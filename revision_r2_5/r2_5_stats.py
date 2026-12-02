#!/usr/bin/env python3
"""
r2_5_stats.py <results_dir> [<results_dir> ...] -- Round 2, Reviewer 1, Comment 5.

Pools the per-seed JSON files of R1.6 (revision_r16/results_lab_20261016_115445, seeds 0-9)
and of this round (seeds 10-19 of S1-S3; seeds 0-19 of S4-S5), plus E2 from R1.3, and tests,
within every configuration, egalitarian Nash Q-learning against each other method:

  fairness  : one-sided Mann-Whitney U on the per-seed Gini (H1: Nash lower), Holm-corrected
              over the value-decomposition baselines of that configuration (as in Table 1); the
              selection ablation (utilitarian Nash) is a single comparison, not adjusted;
              Cliff's delta (negative = Nash lower); Fisher's exact test
              (two-sided) on the number of fair seeds (Gini < 0.15)
  efficiency: two-sided Mann-Whitney U on the per-seed total reward per episode (Holm), and the
              difference of medians in percent

Duplicate (scenario, algo, seed) entries across directories are an error.
Output: table on stdout and stats.json next to the first directory given (or --out).
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu

ROOT = Path(__file__).resolve().parents[1]
R13 = ROOT / "revision_r13" / "results_r13_20261015_150008" / "per_seed.json"
ORDER = ["E2", "S1", "S2", "S3", "S4", "S5"]
OTHERS = {"E2": ["utilitarian", "qmix", "vdn", "qplex"], "default": ["nash_util", "qmix", "vdn"]}


def cliff(a, b):
    a, b = np.asarray(a), np.asarray(b)
    # sign convention of the manuscript: negative when Nash values (a) tend to be lower
    return float(((a[:, None] > b[None, :]).sum() - (a[:, None] < b[None, :]).sum()) / (a.size * b.size))


def holm(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p); adj = np.empty(m); run = 0.0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (m - k) * p[i])); adj[i] = run
    return adj.tolist()


def load(dirs):
    rows = {}
    for d in dirs:
        for f in sorted(Path(d).glob("*/*/seed_*.json")):
            r = json.loads(f.read_text()); key = (r["scenario"], r["algo"], r["seed"])
            if key in rows:
                sys.exit(f"duplicate {key}: {f}")
            rows[key] = {"gini": r["frozen"]["gini"], "reward": r["frozen"]["total_reward_per_ep"],
                         "tasks": r["frozen"]["tasks_per_ep"], "coll": r["frozen"]["collisions_per_ep"],
                         "ho": r["frozen"]["handovers_per_ep"]}
    if R13.exists():                                     # E2: frozen-policy metrics of R1.3 (20 seeds)
        e2 = json.loads(R13.read_text())
        for name, lst in e2.items():
            algo = "nash" if name == "egalitarian" else name
            for m in lst:
                rows[("E2", algo, m["seed"])] = {"gini": m["gini"], "reward": m["total_reward_per_ep"],
                                                 "tasks": float(sum(m["tasks_per_ep"])), "coll": m["collisions_per_ep"],
                                                 "ho": m["handovers_per_ep"]}
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("dirs", nargs="+"); ap.add_argument("--out")
    a = ap.parse_args(); rows = load(a.dirs); med = lambda v: float(np.median(v)); out = {}
    print("config algo         n  Gini   fair   reward  coll  ho/ep | vs Nash: p_Gini(Holm) delta  p_fair  p_reward(Holm) dReward%")
    for scn in ORDER:
        algos = sorted({k[1] for k in rows if k[0] == scn})
        if "nash" not in algos:
            continue
        get = lambda al, f: [v[f] for (s, al2, _), v in sorted(rows.items(), key=lambda kv: kv[0][2]) if s == scn and al2 == al]
        gn, rn = get("nash", "gini"), get("nash", "reward")
        others = [o for o in OTHERS.get(scn, OTHERS["default"]) if o in algos]
        pg = [mannwhitneyu(gn, get(o, "gini"), alternative="less").pvalue for o in others]
        pr = [mannwhitneyu(rn, get(o, "reward"), alternative="two-sided").pvalue for o in others]
        fam = [j for j, o in enumerate(others) if o in ("qmix", "vdn", "qplex")]
        pg_h, pr_h = list(pg), list(pr)                  # ablation: unadjusted
        for src, dst in ((pg, pg_h), (pr, pr_h)):
            for j, v in zip(fam, holm([src[j] for j in fam])):
                dst[j] = v
        out[scn] = {}
        for al in ["nash"] + others:
            g, r = get(al, "gini"), get(al, "reward"); fair = sum(x < 0.15 for x in g)
            rec = {"n": len(g), "gini_median": med(g), "fair": fair, "reward_median": med(r),
                   "coll_median": med(get(al, "coll")), "ho_median": med(get(al, "ho"))}
            line = f"{scn:6s} {al:11s} {len(g):2d} {med(g):.3f} {fair:2d}/{len(g):2d} {med(r):7.0f} {rec['coll_median']:5.2f} {rec['ho_median']:5.2f} |"
            if al != "nash":
                j = others.index(al); fn = sum(x < 0.15 for x in gn)
                pf = fisher_exact([[fn, len(gn) - fn], [fair, len(g) - fair]]).pvalue
                rec.update(p_gini_holm=pg_h[j], cliff_delta=cliff(gn, g), p_fair=pf, p_reward_holm=pr_h[j],
                           d_reward_pct=100 * (med(rn) - med(r)) / med(r))
                line += (f" {pg_h[j]:.1e}   {rec['cliff_delta']:+.2f}  {pf:.1e}  {pr_h[j]:.1e}   {rec['d_reward_pct']:+.1f}")
            print(line); out[scn][al] = rec
    dest = Path(a.out) if a.out else Path(a.dirs[-1]) / "stats.json"
    dest.write_text(json.dumps(out, indent=1)); print(f"\n-> {dest}")


if __name__ == "__main__":
    main()
