#!/usr/bin/env python3
"""
r2_6_deploy.py -- Round 2, Reviewer 1, Comment 6 (practical deployment). Paper 1, Access-2026-41887.

Two parts, no training and no change to any existing file:

  --part timing : cost of the stage-game solver.
     (a) E2 solver on the 625 stage games of each final egalitarian Q-table (20 seeds):
         fast path used in training/deployment (joint_nash fast=True, equity=True, 4 starts)
         and exact support enumeration (nashpy, used only for the E1 Nash-Gap metric).
         Reported per solve, per training step (2 solves), per training run (1000 x 200 x 2).
     (b) Scaling with team size n = 2..5: the same smoothed best-response dynamics (60 iterations,
         uniform start + one asymmetric start per robot) on random payoff tensors with 5^n joint
         actions. Timing only (random tensors, not equilibrium quality). Table size per robot
         (|S| x 5^n, |S| = 25^n on the 5x5 grid) is reported analytically.
     (c) Reference: one forward pass of a QMIX/VDN agent network (decentralized execution).

  --part robust : frozen policies (trained without delays or losses) executed with an imperfect
     view of the partner. Each robot always knows its own cell; the partner's cell arrives as a
     message that is d steps old (delay) and is lost with probability p (the robot then keeps
     the last received cell). Robot i acts on its perceived state:
        Nash-Q : sigma_i of the stage game at the perceived state (each robot solves its own copy)
        QMIX/VDN/QPLEX : argmax of its agent network on the perceived observation
     with eps = 0.05 exploration, E2 start, 100 episodes x 200 steps, 20 seeds.
     Conditions: d in {0,1,2,5} with p = 0, and p in {0.1,0.2,0.3} with d = 0.
     Control: (d,p) = (0,0) must reproduce the R1.3 values for every seed (same RNG stream).

Run from the root of nash-depin-e2-v2 on the lab PC:
    python3 revision_r2_6/r2_6_deploy.py --part timing
    python3 revision_r2_6/r2_6_deploy.py --part robust --jobs 12
    python3 revision_r2_6/r2_6_deploy.py --part robust --quick       # seed 0, all conditions
Outputs: revision_r2_6/results_<part>_<timestamp>/ (results.json, summary.txt, env.txt, SHA256SUMS)
"""
import argparse, hashlib, json, platform, sys, time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "revision_r13"))
from nash_depin.environment_mixed import MixedMotiveGridWorld   # noqa: E402
from nash_depin.nash_solver import joint_nash                   # noqa: E402
import r13_metrics as r13                                       # noqa: E402  (policies, metrics, control)

START, TASK, EPS, EPISODES, STEPS = r13.START, r13.TASK, r13.EPS, r13.EPISODES, r13.STEPS
CONDITIONS = [(0, 0.0), (1, 0.0), (2, 0.0), (5, 0.0), (0, 0.1), (0, 0.2), (0, 0.3)]
METHODS = ["egalitarian", "qmix", "vdn", "qplex"]


# =============================================================== part (a)-(c): timing
def _timeit(fn, reps):
    t = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); t.append(time.perf_counter() - t0)
    return t


def br_dynamics_n(payoffs, starts, iters=60):
    """Smoothed best response for n players; payoffs[i] has shape (5,)*n."""
    n = len(payoffs); out = []
    for st in starts:
        x = [s.copy() for s in st]
        for _ in range(iters):
            new = []
            for i in range(n):
                u = payoffs[i]
                for j in reversed(range(n)):          # contract every other player's strategy
                    if j != i:
                        u = np.tensordot(u, x[j], axes=([j], [0])) if j > i else np.tensordot(u, x[j], axes=([j], [0]))
                br = np.zeros(5); br[int(np.argmax(u))] = 1.0
                new.append(br)
            x = [0.9 * x[i] + 0.1 * new[i] for i in range(n)]
        out.append(x)
    return out


def part_timing(out_dir, quick):
    res = {}
    seeds = [0] if quick else list(range(20))
    fast, exact = [], []
    n_exact_eq = []
    for seed in seeds:
        q = [np.load(r13.NASH_DIR / "egalitarian" / "qtables" / f"seed_{seed}_agent_{i}.npz")["q_table"] for i in (0, 1)]
        states = range(625) if not quick else range(0, 625, 5)
        for s in states:
            A, B = q[0][s], q[1][s]
            fast += _timeit(lambda: joint_nash(A, B, fast=True, equity=True), 3)
            if seed < (1 if quick else 3):                       # exact enumeration: 3 seeds suffice for timing
                t0 = time.perf_counter()
                import nashpy as nash, warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    eqs = list(nash.Game(A, B).support_enumeration())
                exact.append(time.perf_counter() - t0); n_exact_eq.append(len(eqs))
    f = np.array(fast) * 1e3; e = np.array(exact) * 1e3
    res["e2_solver_ms"] = {
        "fast_egalitarian": {"n": int(f.size), "median": float(np.median(f)), "p95": float(np.percentile(f, 95)), "max": float(f.max())},
        "support_enumeration": {"n": int(e.size), "median": float(np.median(e)), "p95": float(np.percentile(e, 95)), "max": float(e.max()),
                                "equilibria_per_game_median": float(np.median(n_exact_eq)), "equilibria_per_game_max": int(max(n_exact_eq))}}
    med = float(np.median(f))
    res["e2_training_cost_fast"] = {"solves_per_step": 2, "ms_per_step": 2 * med,
                                    "s_per_episode": 2 * med * STEPS / 1e3, "min_per_run_1000_eps": 2 * med * STEPS * 1000 / 6e4}
    res["e2_execution_fast"] = {"ms_per_decision": med, "decision_rate_hz_upper_bound": 1e3 / med}

    rng = np.random.default_rng(0); scal = {}
    for n in range(2, 6):
        u = np.ones(5) / 5
        starts = [[u] * n] + [[(np.eye(5)[0] if k == i else u) for k in range(n)] for i in range(n)]
        ts = []
        for _ in range(3 if quick else 20):
            P = [rng.normal(size=(5,) * n) for _ in range(n)]
            t0 = time.perf_counter(); br_dynamics_n(P, starts); ts.append(time.perf_counter() - t0)
        scal[n] = {"joint_actions": 5 ** n, "starts": len(starts), "ms_median": float(np.median(ts) * 1e3),
                   "q_entries_per_robot": int(25 ** n * 5 ** n), "q_MB_per_robot_float64": 25 ** n * 5 ** n * 8 / 2 ** 20}
    res["scaling_br_dynamics"] = scal

    try:
        import torch
        net = r13.marl_nets("qmix", 0)[0]; x = torch.zeros(4)
        with torch.no_grad():
            tf = np.array(_timeit(lambda: net(x), 2000)) * 1e3
        res["marl_forward_ms"] = {"median": float(np.median(tf)), "p95": float(np.percentile(tf, 95))}
    except Exception as ex:                                       # torch optional for timing
        res["marl_forward_ms"] = f"not measured: {ex}"

    (out_dir / "results.json").write_text(json.dumps(res, indent=1))
    L = ["E2 stage-game solver (ms per solve):",
         f"  fast egalitarian (4 starts): median {res['e2_solver_ms']['fast_egalitarian']['median']:.3f}  p95 {res['e2_solver_ms']['fast_egalitarian']['p95']:.3f}",
         f"  support enumeration (exact): median {res['e2_solver_ms']['support_enumeration']['median']:.3f}  p95 {res['e2_solver_ms']['support_enumeration']['p95']:.3f}"
         f"  equilibria/game median {res['e2_solver_ms']['support_enumeration']['equilibria_per_game_median']:.0f} max {res['e2_solver_ms']['support_enumeration']['equilibria_per_game_max']}",
         f"  training: {res['e2_training_cost_fast']['ms_per_step']:.2f} ms/step, {res['e2_training_cost_fast']['s_per_episode']:.2f} s/episode, "
         f"{res['e2_training_cost_fast']['min_per_run_1000_eps']:.1f} min per 1000-episode run (solver only)",
         f"  execution: {med:.3f} ms/decision", "Scaling (smoothed best response, random payoffs):",
         "  n  joint_actions  starts  ms/solve   Q entries/robot   MB/robot"]
    for n, v in scal.items():
        L.append(f"  {n}  {v['joint_actions']:13d}  {v['starts']:6d}  {v['ms_median']:8.2f}  {v['q_entries_per_robot']:16d}  {v['q_MB_per_robot_float64']:9.1f}")
    L.append(f"MARL agent-network forward (ms): {res['marl_forward_ms']}")
    return L


# =============================================================== part robust
def perceived_obs(env, view):
    """Observation built by env._get_obs from each robot's perceived positions (exact format)."""
    true = env.agent_positions; obs = np.zeros((2, env.OBS_DIM), dtype=np.float32)
    for i in (0, 1):
        env.agent_positions = list(view[i]); obs[i] = env._get_obs()[i]
    env.agent_positions = true
    return obs


def rollout_imperfect(kind, pol, seed, d, p):
    """Same loop and RNG stream as r13.rollout; partner view delayed by d steps, lost w.p. p."""
    rng = np.random.default_rng(seed)
    loss_rng = np.random.default_rng([seed, 2026, 1124])      # separate stream: keeps exploration draws aligned
    env = MixedMotiveGridWorld(grid_size=5, n_agents=2, n_tasks=1, max_steps=STEPS, seed=seed)
    if kind == "marl":
        import torch
    ep = []; stale = 0; steps_total = 0
    for _ in range(EPISODES):
        env.reset(); env.agent_positions = list(START)
        hist = [list(START)]                                  # true positions, hist[-1] = now
        known = [START[1], START[0]]                          # known[i] = partner cell as seen by robot i
        er = np.zeros(2); tasks = np.zeros(2); coll = 0; moves = 0; ho = 0; last = None
        for _ in range(STEPS):
            for i in (0, 1):                                  # message from partner, d steps old
                j = 1 - i
                if p == 0.0 or loss_rng.random() >= p:
                    known[i] = hist[max(0, len(hist) - 1 - d)][j]
            view = [[env.agent_positions[0], known[0]], [known[1], env.agent_positions[1]]]
            stale += sum(tuple(known[i]) != tuple(env.agent_positions[1 - i]) for i in (0, 1)); steps_total += 2
            acts = []
            for i in (0, 1):
                if rng.random() < EPS:
                    acts.append(int(rng.integers(5)))
                elif kind == "nash":
                    (r0, c0), (r1, c1) = view[i]
                    s_i = (r0 * 5 + c0) * 25 + (r1 * 5 + c1)
                    pr = np.clip(pol[i][s_i], 0, None); acts.append(int(rng.choice(5, p=pr / pr.sum())))
                else:
                    obs_i = perceived_obs(env, view)[i]
                    with torch.no_grad():
                        acts.append(int(pol[i](torch.tensor(obs_i, dtype=torch.float32)).argmax().item()))
            before = list(env.agent_positions)
            _, _, r, _, info = env.step(tuple(acts))
            hist.append(list(env.agent_positions))
            er += r; coll += info["collisions"]
            moves += sum(before[i] != env.agent_positions[i] for i in (0, 1))
            for i in (0, 1):
                if env.agent_positions[i] == TASK:
                    tasks[i] += 1
                    if last is not None and last != i: ho += 1
                    last = i
        ep.append(dict(r=er.tolist(), tasks=tasks.tolist(), coll=coll, moves=moves, ho=ho))
    return ep, stale / steps_total


def _job(args):
    name, seed, d, p = args
    kind = "nash" if name == "egalitarian" else "marl"
    pol = r13.nash_policy(name, seed) if kind == "nash" else r13.marl_nets(name, seed)
    ep, stale = rollout_imperfect(kind, pol, seed, d, p)
    m = r13.summarize(ep); m.update(seed=seed, delay=d, loss=p, stale_view_fraction=round(stale, 4))
    if d == 0 and p == 0.0:
        m["control_vs_r12"] = r13.control(m, r13.stored(kind, name, seed))
    return name, m


def _state_check():
    """The Nash state index used here must equal env._encode_state()."""
    env = MixedMotiveGridWorld(grid_size=5, n_agents=2, n_tasks=1, max_steps=STEPS, seed=0)
    env.reset()
    for (a, b) in [((0, 0), (4, 4)), ((2, 3), (1, 0)), ((4, 0), (0, 4))]:
        env.agent_positions = [a, b]
        assert env._encode_state() == (a[0] * 5 + a[1]) * 25 + (b[0] * 5 + b[1]), "state encoding mismatch"


def part_robust(out_dir, quick, jobs, methods):
    _state_check()
    seeds = [0] if quick else list(range(20))
    tasks = [(m, s, d, p) for m in methods for (d, p) in CONDITIONS for s in seeds]
    res = {m: {f"d{d}_p{p}": [] for (d, p) in CONDITIONS} for m in methods}
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        for name, m in ex.map(_job, tasks):
            res[name][f"d{m['delay']}_p{m['loss']}"].append(m)
            ctl = m.get("control_vs_r12")
            print(f"{name:11s} seed {m['seed']:2d} d={m['delay']} p={m['loss']:.1f}: Gini {m['gini']:.3f} "
                  f"R {m['total_reward_per_ep']:.0f} coll {m['collisions_per_ep']:.2f} ho {m['handovers_per_ep']:.2f} "
                  f"stale {m['stale_view_fraction']:.3f}" + (f"  control {'OK' if all(ctl.values()) else ctl}" if ctl else ""), flush=True)
    (out_dir / "results.json").write_text(json.dumps(res, indent=1))
    med = lambda v: float(np.median(v))
    L = ["method       cond        n  Gini  fair  reward   coll  ho/ep  tasks  stale  control"]
    for name in methods:
        for (d, p) in CONDITIONS:
            rows = sorted(res[name][f"d{d}_p{p}"], key=lambda r: r["seed"])
            ctl = (f"{sum(all(r['control_vs_r12'].values()) for r in rows)}/{len(rows)}" if d == 0 and p == 0.0 else "")
            L.append(f"{name:11s}  d={d} p={p:.1f}  {len(rows):2d} {med([r['gini'] for r in rows]):.3f} {sum(r['gini'] < 0.15 for r in rows):4d} "
                     f"{med([r['total_reward_per_ep'] for r in rows]):7.0f} {med([r['collisions_per_ep'] for r in rows]):6.2f} "
                     f"{med([r['handovers_per_ep'] for r in rows]):5.2f} {med([sum(r['tasks_per_ep']) for r in rows]):6.1f} "
                     f"{med([r['stale_view_fraction'] for r in rows]):.3f}  {ctl}")
    return L


# =============================================================== main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["timing", "robust"], required=True)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--methods", nargs="*", default=METHODS)
    a = ap.parse_args()
    out_dir = ROOT / "revision_r2_6" / f"results_{a.part}{'_quick' if a.quick else ''}_{datetime.now():%Y%m%d_%H%M%S}"
    out_dir.mkdir(parents=True)
    import numpy
    env_lines = [f"host: {platform.node()}  cpu: {platform.processor() or platform.machine()}  date: {datetime.now().isoformat(timespec='seconds')}",
                 f"python {platform.python_version()} numpy {numpy.__version__}"]
    for mod in ("torch", "nashpy"):
        try:
            env_lines.append(f"{mod} {__import__(mod).__version__}")
        except ImportError:
            env_lines.append(f"{mod} not available")
    for pth in ["revision_r2_6/r2_6_deploy.py", "revision_r13/r13_metrics.py", "nash_depin/environment_mixed.py", "nash_depin/nash_solver.py"]:
        env_lines.append(f"{hashlib.sha256((ROOT / pth).read_bytes()).hexdigest()}  {pth}")
    (out_dir / "env.txt").write_text("\n".join(env_lines) + "\n"); print("\n".join(env_lines))
    t0 = time.time()
    L = part_timing(out_dir, a.quick) if a.part == "timing" else part_robust(out_dir, a.quick, a.jobs, a.methods)
    L.append(f"elapsed {time.time() - t0:.0f} s")
    (out_dir / "summary.txt").write_text("\n".join(L) + "\n"); print("\n" + "\n".join(L))
    with open(out_dir / "SHA256SUMS", "w") as fh:
        for pth in sorted(out_dir.iterdir()):
            if pth.name != "SHA256SUMS": fh.write(f"{hashlib.sha256(pth.read_bytes()).hexdigest()}  {pth.name}\n")
    print(f"\nDONE -> {out_dir}")
