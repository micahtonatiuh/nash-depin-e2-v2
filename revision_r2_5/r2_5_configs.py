#!/usr/bin/env python3
"""
r2_5_configs.py -- Round 2, Reviewer 1, Comment 5 (broader configurations). Paper 1, Access-2026-41887.

Adds two game configurations to the R1.6 scenarios and trains them with the R1.6 pipeline
(revision_r16/r16_scalability.py is imported, never modified; same agents, hyperparameters,
training loop and frozen evaluation):

  S4 : skewed task distribution. 5x5 grid, three stations (0,0), (0,4), (4,0) of value +10,
       no obstacles; one job at a time that reappears after each completion at station
       k with probability (0.6, 0.3, 0.1)  (S3 uses a uniform draw and a shelf).   2000 episodes
  S5 : heterogeneous robots. E2 environment (5x5, one task at (0,0), E2 start), but R1's
       actuation is unreliable: a move command succeeds with probability 0.7, otherwise R1
       stays in its cell (R0 always succeeds). Learners see the commanded action.  1000 episodes

Controls (--check):
  S5 with success probability 1.0 reproduces E2ref (and hence E2) transition by transition;
  S4's weighted draw reproduces the target frequencies (and S4 = S3 without the shelf otherwise).

Run from the root of nash-depin-e2-v2 on the lab PC (see run_r2_5_lab.sh):
  python3 revision_r2_5/r2_5_configs.py --check
  python3 revision_r2_5/r2_5_configs.py --scenario S5 --algo nash --seeds 0 1 2 --out <dir>
"""
import argparse, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "revision_r16"))
import r16_scalability as r16                       # noqa: E402

S4_PROBS = (0.6, 0.3, 0.1)
S5_SUCCESS = 0.7

r16.SCENARIOS["S4"] = dict(grid=5, stations=[((0, 0), 10.0), ((0, 4), 10.0), ((4, 0), 10.0)],
                           obstacles=[], mode="dynamic", episodes=2000)
r16.SCENARIOS["S5"] = dict(grid=5, stations=[((0, 0), 10.0)], obstacles=[], mode="fixed", episodes=1000)


class _WeightedDraw:
    """Replaces env.rng: the scenario env only draws the next job with rng.integers(K)."""
    def __init__(self, gen, probs):
        self.gen, self.p = gen, np.asarray(probs, float)

    def integers(self, n, *a, **k):
        assert n == len(self.p), "S4 draw: unexpected call"
        return int(self.gen.choice(n, p=self.p))


class SkewedJobs(r16.ScenarioGridWorld):
    def __init__(self, *a, probs=S4_PROBS, **k):
        super().__init__(*a, **k)
        self.rng = _WeightedDraw(self.rng, probs)


class SlipperyR1(r16.ScenarioGridWorld):
    def __init__(self, *a, success=S5_SUCCESS, seed=None, **k):
        super().__init__(*a, seed=seed, **k)
        self.success = success
        self.slip_rng = np.random.default_rng([0 if seed is None else seed, 5005])   # own stream

    def step(self, actions):
        a = list(actions)
        if self.success < 1.0 and a[1] != 4 and self.slip_rng.random() >= self.success:
            a[1] = 4                                            # move fails: R1 stays
        return super().step(tuple(a))


_make_env_r16 = r16.make_env


def make_env(scn, cfg, seed):
    s = r16.SCENARIOS[scn]
    if scn == "S4":
        return SkewedJobs(s["grid"], s["stations"], s["obstacles"], s["mode"], cfg["environment"], seed=seed)
    if scn == "S5":
        return SlipperyR1(s["grid"], s["stations"], s["obstacles"], s["mode"], cfg["environment"], seed=seed)
    return _make_env_r16(scn, cfg, seed)


r16.make_env = make_env                                  # train() and evaluate() look it up at call time


def check():
    ok = True
    cfg, _ = r16.make_cfg("E2ref")
    for seed in range(3):                                # S5 with success 1.0 == E2ref
        a_env = r16.make_env("E2ref", cfg, seed)
        s = r16.SCENARIOS["S5"]
        b_env = SlipperyR1(s["grid"], s["stations"], s["obstacles"], s["mode"], cfg["environment"], seed=seed, success=1.0)
        rng = np.random.default_rng(300 + seed)
        for _ in range(5):
            ok &= a_env.reset()[0] == b_env.reset()[0]
            for _ in range(200):
                act = (int(rng.integers(5)), int(rng.integers(5)))
                ra, rb = a_env.step(act), b_env.step(act)
                ok &= ra[0] == rb[0] and list(ra[2]) == list(rb[2]) and ra[4]["collisions"] == rb[4]["collisions"]
    print("S5(success=1.0) vs E2ref, 3 seeds x 5 eps x 200 random steps:", "PASS" if ok else "FAIL")
    s5 = make_env("S5", cfg, 0); s5.reset(); fails = 0; n = 20000      # R1 always moves right/left
    for t in range(n):
        before = s5.agent_positions[1]; s5.step((4, 3 if s5.agent_positions[1][1] < 4 else 2))
        fails += s5.agent_positions[1] == before
        if s5.step_count >= s5.max_steps: s5.reset()
    rate = 1 - fails / n; ok1 = abs(rate - S5_SUCCESS) < 0.015
    print(f"S5 R1 move success rate: {rate:.3f} (target {S5_SUCCESS})", "PASS" if ok1 else "FAIL")
    s4 = make_env("S4", r16.make_cfg("S4")[0], 0); s4.reset()
    draws = np.bincount([s4.rng.integers(3) for _ in range(30000)], minlength=3) / 30000
    ok2 = np.allclose(draws, S4_PROBS, atol=0.01)
    print(f"S4 job draw frequencies: {draws.round(3).tolist()} (target {list(S4_PROBS)})", "PASS" if ok2 else "FAIL")
    return ok and ok1 and ok2


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--scenario", choices=list(r16.SCENARIOS))
    ap.add_argument("--algo", choices=["nash", "nash_util", "qmix", "vdn"])
    ap.add_argument("--seeds", type=int, nargs="*", default=list(range(20)))
    ap.add_argument("--episodes", type=int, default=None, help="override (smoke tests only)")
    ap.add_argument("--out", default=str(ROOT / "revision_r2_5" / "results"))
    a = ap.parse_args()
    if a.check:
        sys.exit(0 if check() else 1)
    for sd in a.seeds:
        r16.run(a.algo, a.scenario, sd, Path(a.out), a.episodes)
