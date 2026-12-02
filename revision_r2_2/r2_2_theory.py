#!/usr/bin/env python3
"""
r2_2_theory.py -- Round 2, Reviewer 1, Comment 2 (convergence and stability). Paper 1, Access-2026-41887.

Exact analyses of the 20 final egalitarian Nash Q-tables (R1.2, results_lab_20261014_201553) using
the E2 environment's own step() as transition/reward oracle (600 reachable states, 25 joint actions,
gamma = 0.95). No training of the published agents and no change to any existing file.

  --part conditions : do the stage games satisfy the conditions of the Nash-Q convergence theorem?
        per stage game (A, B) = (Q0[s], Q1[s]): number of Nash equilibria (support enumeration),
        pure global optimal point, pure saddle point (Hu & Wellman 2003, Defs. 13-14), and the
        relative exploitability of the selected profile; split into on-path (discounted occupancy
        from the E2 start under the deployed policy > 1e-6) and off-path states.
  --part certificate : a posteriori equilibrium certificate of the stationary profile sigma
        selected from the learned Q (Algorithm 1):
          delta   = max |Q_i - T^sigma Q_i|      (Nash-Bellman residual, exact model)
          eps_s   = max stage-game exploitability of sigma(s) in (Q0[s], Q1[s])
          bound   = (2 delta + eps_s) / (1 - gamma)   (Proposition 3)
          exact   = max_i [V_i^{BR}(s0) - V_i^sigma(s0)]  (exact best response vs sigma_{-i})
        plus the error of the learned equilibrium values against the exact V^sigma on- and
        off-path, the fraction of Q entries never updated, and the residual restricted to
        updated entries / weighted by the on-policy distribution.
        Also for the deployed policy pi_eps = (1-eps) sigma + eps uniform.
  --part stability : (C1) exact Nash value iteration with the same egalitarian selection started
        at the learned Q (up to 1000 synchronous sweeps): convergence or cycling, and the allocation
        class at the end (Gini of the start-state values under pi_eps);
        --part endpoint repeats C1 and evaluates the end-point policy with the frozen protocol
        of Table 1 (100 episodes, eps = 0.05, R1.3 rollout);
        (C2) perturbation: Q + eta * range * N(0,1), eta in {0, 0.01, 0.05}, then 200 more
        episodes of the published Nash-Q learner (eps = 0.05) and the frozen evaluation of R1.3;
        is the allocation class (fair: Gini < 0.15) preserved?

Run from the root of nash-depin-e2-v2 on the lab PC:
  python3 revision_r2_2/r2_2_theory.py --part conditions  --jobs 12
  python3 revision_r2_2/r2_2_theory.py --part certificate --jobs 12
  python3 revision_r2_2/r2_2_theory.py --part stability   --jobs 12
  (--quick: seeds 0 and 5 only)
"""
import argparse, hashlib, itertools, json, platform, sys, time, warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "revision_r13"))
from nash_depin.environment_mixed import MixedMotiveGridWorld   # noqa: E402
from nash_depin.nash_solver import joint_nash                   # noqa: E402
import r13_metrics as r13                                       # noqa: E402

G, GAMMA, EPS = 5, 0.95, 0.05
QDIR = r13.NASH_DIR / "egalitarian" / "qtables"

# ------------------------------------------------------------------ exact model (env's own step)
_env = MixedMotiveGridWorld(grid_size=G, n_agents=2, n_tasks=1, max_steps=10 ** 9, seed=0); _env.reset()
CELLS = [(r, c) for r in range(G) for c in range(G)]
S = [(p, q) for p in CELLS for q in CELLS if p != q]                       # 600 reachable states
ENC = np.array([(p[0] * G + p[1]) * G * G + (q[0] * G + q[1]) for p, q in S])   # index in the Q-tables
SIDX = {s: k for k, s in enumerate(S)}
nS = len(S)
NXT = np.zeros((nS, 5, 5), dtype=int); R = np.zeros((2, nS, 5, 5))
for k, s in enumerate(S):
    for a0, a1 in itertools.product(range(5), range(5)):
        _env.agent_positions = [s[0], s[1]]; _env.step_count = 0
        _env.tasks[0].completed = False; _env.tasks[0].position = (0, 0)
        _, _, rew, _, _ = _env.step((a0, a1))
        NXT[k, a0, a1] = SIDX[tuple(_env.agent_positions)]; R[:, k, a0, a1] = rew
START = SIDX[((0, 0), (G - 1, G - 1))]
for k in range(3):                                                         # encoding control
    _env.agent_positions = list(S[k]); assert _env._encode_state() == ENC[k]


def load_q(seed):
    q = [np.load(QDIR / f"seed_{seed}_agent_{i}.npz")["q_table"] for i in (0, 1)]
    return np.stack([q[0][ENC], q[1][ENC]])                                # (2, nS, 5, 5)


def select_all(Q):
    sig = np.zeros((2, nS, 5)); V = np.zeros((2, nS))
    for k in range(nS):
        s0, s1, v0, v1 = joint_nash(Q[0, k], Q[1, k], fast=True, equity=True)
        sig[0, k], sig[1, k], V[0, k], V[1, k] = s0, s1, v0, v1
    return sig, V


def mix(sig, eps):
    return (1 - eps) * sig + eps / 5.0


def stage_exploit(Q, sig):
    """Per state: max_i [best deviation payoff - equilibrium payoff] in the stage game, abs and relative."""
    ab, rel = np.zeros(nS), np.zeros(nS)
    for k in range(nS):
        A, B = Q[0, k], Q[1, k]; x, y = sig[0, k], sig[1, k]
        g = max(float((A @ y).max() - x @ A @ y), float((B.T @ x).max() - x @ B @ y), 0.0)
        rng = max(A.max() - A.min(), B.max() - B.min(), 1e-12)
        ab[k], rel[k] = g, g / rng
    return ab, rel


def joint_probs(pol):                                                      # (nS,5,5)
    return pol[0][:, :, None] * pol[1][:, None, :]


def evaluate(pol, tol=1e-11):
    """Exact V_i^pi and Q_i^pi for a stationary profile pol = (pi0, pi1)."""
    P = joint_probs(pol); V = np.zeros((2, nS))
    for _ in range(20000):
        Qp = R + GAMMA * V[:, NXT]                                         # (2,nS,5,5)
        Vn = (Qp * P[None]).sum((2, 3))
        if np.abs(Vn - V).max() < tol: V = Vn; break
        V = Vn
    return V, R + GAMMA * V[:, NXT]


def best_response(pol, i, tol=1e-11, exec_eps=0.0):
    """Exact best-response value of robot i against the stationary policy of the other robot.
    exec_eps > 0: the deviator's chosen action is also replaced by a uniform one w.p. exec_eps
    (same execution noise as the deployed policy), so that the gain is strategic only."""
    other = pol[1 - i]; W = np.zeros(nS)
    for _ in range(20000):
        Qw = R[i] + GAMMA * W[NXT]                                         # (nS, a0, a1)
        U = (Qw * other[:, None, :]).sum(2) if i == 0 else (Qw * other[:, :, None]).sum(1)
        Wn = ((1 - exec_eps) * U + exec_eps * U.mean(1, keepdims=True)).max(1)
        if np.abs(Wn - W).max() < tol: W = Wn; break
        W = Wn
    return W


def occupancy(pol, s0=START, horizon=2000):
    """Discounted state occupancy from s0 (normalized)."""
    P = joint_probs(pol); d = np.zeros(nS); x = np.zeros(nS); x[s0] = 1.0; w = 1.0
    T = np.zeros((nS, nS))
    for k in range(nS):
        np.add.at(T[k], NXT[k].ravel(), P[k].ravel())
    for _ in range(horizon):
        d += w * x; x = x @ T; w *= GAMMA
        if w < 1e-12: break
    return d / d.sum()


def gini_v(v):
    v = np.asarray(v, float); return float(abs(v[0] - v[1]) / (2 * v.sum())) if v.sum() > 0 else float("nan")


# ------------------------------------------------------------------ part: conditions
def _conditions(seed):
    import nashpy as nash
    Q = load_q(seed); sig, _ = select_all(Q); occ = occupancy(mix(sig, EPS)); on = occ > 1e-6
    _, rel = stage_exploit(Q, sig)
    neq, glob, sadd = np.zeros(nS, int), np.zeros(nS, bool), np.zeros(nS, bool)
    for k in range(nS):
        A, B = Q[0, k], Q[1, k]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); neq[k] = len(list(nash.Game(A, B).support_enumeration()))
        glob[k] = bool(((A >= A.max() - 1e-9) & (B >= B.max() - 1e-9)).any())
        for a, b in itertools.product(range(5), range(5)):
            if (A[a, b] >= A[:, b].max() - 1e-9 and B[a, b] >= B[a, :].max() - 1e-9            # pure NE
                    and A[a, b] <= A[a, :].min() + 1e-9 and B[a, b] <= B[:, b].min() + 1e-9):   # saddle
                sadd[k] = True; break
    f = lambda m: {"states": int(m.sum()), "unique_eq": int((neq[m] == 1).sum()), "neq_median": float(np.median(neq[m])),
                   "neq_max": int(neq[m].max()), "global_opt": int(glob[m].sum()), "saddle": int(sadd[m].sum()),
                   "exploit_rel_median": float(np.median(rel[m])), "exploit_rel_p99": float(np.percentile(rel[m], 99)),
                   "exploit_rel_max": float(rel[m].max()), "exploit_rel_gt_1pct": int((rel[m] > 0.01).sum())}
    return {"seed": seed, "all": f(np.ones(nS, bool)), "on_path": f(on), "off_path": f(~on) if (~on).any() else None,
            "hu_wellman_all_global_opt": bool(glob.all()), "hu_wellman_all_saddle": bool(sadd.all())}


# ------------------------------------------------------------------ part: certificate
def _certificate(seed):
    Q = load_q(seed); sig, Vsel = select_all(Q)
    out = {"seed": seed}
    ab, _ = stage_exploit(Q, sig); eps_s = float(ab.max())
    Tq = R + GAMMA * Vsel[:, NXT]                                          # T^sigma Q (Nash-Bellman target)
    delta = float(np.abs(Q - Tq).max())
    out["delta"], out["eps_stage"] = delta, eps_s
    occ_e = occupancy(mix(sig, EPS)); on_e = occ_e > 1e-6
    visited = (Q != 0).any(0)                                              # entries updated at least once
    res_ = np.abs(Q - Tq).max(0)
    out["entries_never_updated_on_path_frac"] = float(1 - visited[on_e].mean())
    out["entries_never_updated_all_frac"] = float(1 - visited.mean())
    out["delta_updated_on_path"] = float(res_[on_e][visited[on_e]].max())
    w = occ_e[:, None, None] * joint_probs(mix(sig, EPS))                  # on-policy weights
    out["delta_onpolicy_wmean"] = float((res_ * w).sum() / w.sum())
    out["bound"] = (2 * delta + eps_s) / (1 - GAMMA)
    for name, pol, xe in (("sigma", sig, 0.0), ("pi_eps", mix(sig, EPS), EPS)):
        V, Qpi = evaluate(pol); occ = occupancy(pol); on = occ > 1e-6
        br = [best_response(pol, i, exec_eps=xe) for i in (0, 1)]
        gain0 = [float(br[i][START] - V[i, START]) for i in (0, 1)]
        gmax = [float((br[i] - V[i]).max()) for i in (0, 1)]
        err = np.abs(Vsel - V).max(0)                                      # equilibrium value vs exact value, per state
        out[name] = {"V_start": V[:, START].tolist(), "value_gini_start": gini_v(V[:, START]),
                     "exploit_start": gain0, "exploit_start_rel": [g / max(V[i, START], 1e-9) for i, g in enumerate(gain0)],
                     "exploit_any_state": gmax,
                     "v_err_on_path_max": float(err[on].max()), "v_err_on_path_wmean": float((err * occ).sum()),
                     "v_err_off_path_max": float(err[~on].max()) if (~on).any() else None,
                     "on_path_states": int(on.sum())}
    return out


# ------------------------------------------------------------------ part: stability
def _nash_vi(seed, sweeps=1000):
    Q = load_q(seed).copy(); sig0, _ = select_all(Q)
    V0, _ = evaluate(mix(sig0, EPS)); g0 = gini_v(V0[:, START])
    hist = []; prev_arg = sig0.argmax(2)
    for it in range(sweeps):
        sig, Vsel = select_all(Q); Qn = R + GAMMA * Vsel[:, NXT]
        d = float(np.abs(Qn - Q).max()); arg = sig.argmax(2)
        hist.append((d, int((arg != prev_arg).any(0).sum()))); prev_arg = arg; Q = Qn
        if d < 1e-8:
            break
    sig, Vsel = select_all(Q); V, _ = evaluate(mix(sig, EPS)); g1 = gini_v(V[:, START])
    last = hist[-20:]
    # certificate at the end point (Proposition 3): residual, stage exploitability, exact exploitability
    delta = float(np.abs(Q - (R + GAMMA * Vsel[:, NXT])).max()); eps_s = float(stage_exploit(Q, sig)[0].max())
    Vs, _ = evaluate(sig)
    ex_sig = [float(best_response(sig, i)[START] - Vs[i, START]) for i in (0, 1)]
    ex_eps = [float(best_response(mix(sig, EPS), i, exec_eps=EPS)[START] - V[i, START]) for i in (0, 1)]
    cert = {"delta": delta, "eps_stage": eps_s, "bound": (2 * delta + eps_s) / (1 - GAMMA),
            "exploit_start_sigma": ex_sig, "exploit_start_pi_eps": ex_eps, "V_start_sigma": Vs[:, START].tolist()}
    P = [np.zeros((625, 5)), np.zeros((625, 5))]                       # frozen evaluation of the end point (R1.3 rules)
    for k in range(nS):
        P[0][ENC[k]], P[1][ENC[k]] = sig[0, k], sig[1, k]
    m = r13.summarize(r13.rollout("nash", P, seed))
    cert["frozen_eval"] = {key: m[key] for key in ("gini", "total_reward_per_ep", "handovers_per_ep", "collisions_per_ep", "tasks_per_ep")}
    return {"seed": seed, "sweeps": len(hist), "converged": hist[-1][0] < 1e-8, "certificate_final": cert,
            "final_dQ": hist[-1][0], "policy_changes_last20_max": max(h[1] for h in last),
            "dQ_trace": [round(h[0], 6) for h in hist[:: max(1, len(hist) // 30)]],
            "value_gini_start_init": g0, "value_gini_start_final": g1,
            "V_start_final": V[:, START].tolist()}


def _perturb(args):
    seed, eta, rep = args
    import yaml
    from nash_depin.nash_agent_e2 import NashTeamE2
    cfg = yaml.safe_load(open(ROOT / "config" / "e2_config.yaml"))
    team = NashTeamE2(625, 5, cfg, seed=10_000 + 100 * seed + 10 * rep + int(eta * 1000))
    q = [np.load(QDIR / f"seed_{seed}_agent_{i}.npz")["q_table"].copy() for i in (0, 1)]
    rng = np.random.default_rng([seed, rep, int(eta * 1000)])
    rngq = max(q[0].max() - q[0].min(), q[1].max() - q[1].min())
    for i in (0, 1):
        team.agents[i].q_table = q[i] + eta * rngq * rng.standard_normal(q[i].shape) * (eta > 0)
        team.agents[i].epsilon = EPS
    for s in range(625):
        s0, s1, _, _ = joint_nash(team.agents[0].q_table[s], team.agents[1].q_table[s], fast=True, equity=True)
        team.agents[0].policy[s], team.agents[1].policy[s] = s0, s1
    env = MixedMotiveGridWorld(grid_size=5, n_agents=2, n_tasks=1, max_steps=200, seed=seed)
    for _ in range(200):                                                   # continued learning, eps = 0.05
        env.reset(); env.agent_positions = list(r13.START); s = env._encode_state(); done = False
        while not done:
            a = team.act(s); ns, _, r, done, _ = env.step(a); team.learn(s, a, r, ns); s = ns
    P = [team.agents[0].policy.copy(), team.agents[1].policy.copy()]
    m = r13.summarize(r13.rollout("nash", P, seed))
    return {"seed": seed, "eta": eta, "rep": rep, "gini": m["gini"], "fair": m["gini"] < 0.15,
            "reward": m["total_reward_per_ep"], "ho": m["handovers_per_ep"]}


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["conditions", "certificate", "stability", "endpoint"], required=True)
    ap.add_argument("--jobs", type=int, default=4); ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    seeds = [0, 5] if a.quick else list(range(20))
    out_dir = ROOT / "revision_r2_2" / f"results_{a.part}{'_quick' if a.quick else ''}_{datetime.now():%Y%m%d_%H%M%S}"
    out_dir.mkdir(parents=True)
    import numpy
    env_lines = [f"host: {platform.node()}  date: {datetime.now().isoformat(timespec='seconds')}",
                 f"python {platform.python_version()} numpy {numpy.__version__}"]
    for pth in ["revision_r2_2/r2_2_theory.py", "revision_r13/r13_metrics.py", "nash_depin/environment_mixed.py",
                "nash_depin/nash_solver.py", "nash_depin/nash_agent_e2.py"]:
        env_lines.append(f"{hashlib.sha256((ROOT / pth).read_bytes()).hexdigest()}  {pth}")
    (out_dir / "env.txt").write_text("\n".join(env_lines) + "\n"); print("\n".join(env_lines), flush=True)
    t0 = time.time(); fair = {m["seed"]: m["gini"] < 0.15 for m in
                              json.loads((ROOT / "revision_r13/results_r13_20261015_150008/per_seed.json").read_text())["egalitarian"]}
    L = []
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        if a.part == "conditions":
            res = list(ex.map(_conditions, seeds))
            L.append("seed fair | on-path: states unique  neqMed neqMax glob sadd  exRelMed  exRelMax >1% | off-path: states unique glob sadd exRelMax")
            for r in res:
                o, f = r["on_path"], r["off_path"] or {}
                L.append(f"{r['seed']:4d} {str(fair[r['seed']])[0]:>4s} | {o['states']:6d} {o['unique_eq']:6d} {o['neq_median']:6.0f} {o['neq_max']:6d} "
                         f"{o['global_opt']:4d} {o['saddle']:4d}  {o['exploit_rel_median']:.5f}  {o['exploit_rel_max']:.4f} {o['exploit_rel_gt_1pct']:3d} | "
                         f"{f.get('states', 0):6d} {f.get('unique_eq', 0):6d} {f.get('global_opt', 0):4d} {f.get('saddle', 0):4d} {f.get('exploit_rel_max', 0):.4f}")
            L.append(f"Hu-Wellman (all stage games with global optimum / all with saddle point): "
                     f"{sum(r['hu_wellman_all_global_opt'] for r in res)}/{len(res)} seeds, {sum(r['hu_wellman_all_saddle'] for r in res)}/{len(res)} seeds")
        elif a.part == "certificate":
            res = list(ex.map(_certificate, seeds))
            L.append("seed fair  delta   bound  eps_s  never_upd(on)  delta_upd_on  delta_w | sigma: Vstart(R0,R1)  exploit@start(R0,R1) rel%  Verr on(max/wmean) | pi_eps: Vstart  exploit@start rel%")
            for r in res:
                s_, p_ = r["sigma"], r["pi_eps"]
                L.append(f"{r['seed']:4d} {str(fair[r['seed']])[0]:>4s} {r['delta']:6.1f} {r['bound']:7.0f} {r['eps_stage']:5.2f}  "
                         f"{r['entries_never_updated_on_path_frac']:8.2f}  {r['delta_updated_on_path']:9.2f}  {r['delta_onpolicy_wmean']:7.3f} | "
                         f"({s_['V_start'][0]:5.1f},{s_['V_start'][1]:5.1f}) ({s_['exploit_start'][0]:5.2f},{s_['exploit_start'][1]:5.2f}) "
                         f"{100 * max(s_['exploit_start_rel']):5.1f}  {s_['v_err_on_path_max']:5.2f}/{s_['v_err_on_path_wmean']:5.2f} | "
                         f"({p_['V_start'][0]:5.1f},{p_['V_start'][1]:5.1f}) ({p_['exploit_start'][0]:5.2f},{p_['exploit_start'][1]:5.2f}) {100 * max(p_['exploit_start_rel']):5.1f}")
        elif a.part == "endpoint":
            res = {"nash_vi": list(ex.map(_nash_vi, seeds))}
            L.append("Exact Nash-VI end point, frozen evaluation as in Table 1: seed fair(learned) sweeps final_dQ | Gini reward ho/ep coll/ep | delta eps_s bound exact(sigma) exact(pi_eps)")
            for r in res["nash_vi"]:
                c = r["certificate_final"]; f = c["frozen_eval"]
                L.append(f"  {r['seed']:4d} {str(fair[r['seed']])[0]:>4s} {r['sweeps']:5d} {r['final_dQ']:.1e} | {f['gini']:.3f} {f['total_reward_per_ep']:7.1f} "
                         f"{f['handovers_per_ep']:5.2f} {f['collisions_per_ep']:5.2f} | {c['delta']:.1e} {c['eps_stage']:.3f} {c['bound']:6.2f} "
                         f"{max(c['exploit_start_sigma']):.3f} {max(c['exploit_start_pi_eps']):.3f}")
            g_ = [r["certificate_final"]["frozen_eval"]["gini"] for r in res["nash_vi"]]
            L.append(f"  end points fair: {sum(x < 0.15 for x in g_)}/{len(g_)}; median Gini {np.median(g_):.3f}")
        else:
            res = {"nash_vi": list(ex.map(_nash_vi, seeds))}
            L.append("C1 exact Nash-VI from the learned Q: seed fair sweeps converged final_dQ  polchg(last20)  valueGini init -> final")
            for r in res["nash_vi"]:
                L.append(f"  {r['seed']:4d} {str(fair[r['seed']])[0]:>4s} {r['sweeps']:6d} {str(r['converged']):>9s} {r['final_dQ']:.2e} "
                         f"{r['policy_changes_last20_max']:6d}   {r['value_gini_start_init']:.3f} -> {r['value_gini_start_final']:.3f}"
                         f"   end: delta {r['certificate_final']['delta']:.1e} eps_s {r['certificate_final']['eps_stage']:.3f} "
                         f"bound {r['certificate_final']['bound']:.2f} exact(sigma) {max(r['certificate_final']['exploit_start_sigma']):.3f} "
                         f"exact(pi_eps) {max(r['certificate_final']['exploit_start_pi_eps']):.3f} Vsigma {np.round(r['certificate_final']['V_start_sigma'], 1).tolist()}")
            jobs = [(s, eta, rep) for s in seeds for eta in (0.0, 0.01, 0.05) for rep in (0, 1)]
            res["perturb"] = list(ex.map(_perturb, jobs))
            L.append("C2 perturbation + 200 episodes of continued learning (eps=0.05): class preserved (fair stays fair, monopoly stays monopoly)")
            for eta in (0.0, 0.01, 0.05):
                rows = [r for r in res["perturb"] if r["eta"] == eta]
                kept = sum(r["fair"] == fair[r["seed"]] for r in rows)
                flips = [(r["seed"], r["rep"], round(r["gini"], 3)) for r in rows if r["fair"] != fair[r["seed"]]]
                L.append(f"  eta={eta:.2f}: {kept}/{len(rows)} runs keep their class; flips {flips}")
    L.append(f"elapsed {time.time() - t0:.0f} s")
    (out_dir / "results.json").write_text(json.dumps(res, indent=1))
    (out_dir / "summary.txt").write_text("\n".join(L) + "\n"); print("\n".join(L))
    with open(out_dir / "SHA256SUMS", "w") as fh:
        for pth in sorted(out_dir.iterdir()):
            if pth.name != "SHA256SUMS": fh.write(f"{hashlib.sha256(pth.read_bytes()).hexdigest()}  {pth.name}\n")
    print(f"\nDONE -> {out_dir}")
