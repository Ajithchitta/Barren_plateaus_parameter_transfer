"""Experiment 5: is the learned initializer better than simple alternatives, and does it keep working at 16-18 qubits?

Same TFIM problem and 4-layer Hamiltonian-variational circuit as Experiment 2 (8 shared angles).
Starting strategies compared on n = 10, 12, 14, 16 (100 Adam steps) and n = 18 (start only):
  learned         MLP f(h) trained on n = 4, 6, 8 (same network as Experiment 2), Adam lr 0.05
  learned_lr0.01  same start, smaller learning rate 0.01
  learned_n4      MLP trained on n = 4 only (ablation: less training data, smaller sizes)
  transfer_near   optimal angles of the n = 8 chain at the nearest training field h (no neural network)
  transfer_interp optimal n = 8 angles linearly interpolated between the two nearest training fields
  layerwise       grow the circuit one layer at a time (Skolik et al. 2021), 25 steps per layer
  gaussian        small Gaussian, sigma = 0.1 (3 seeds)
  random          uniform [0, 2pi) (3 seeds)
Run:  OMP_NUM_THREADS=1 python exp5_baselines_scaling.py   (needs exp2_learned_init.py beside it)
"""
import json, time
import numpy as onp
import pennylane as qml
from pennylane import numpy as np
from multiprocessing import Pool
import exp2_learned_init as E2

TEST_NS = [10, 12, 14, 16]
START_ONLY_NS = [18]
TEST_H = list(onp.linspace(0.3, 1.9, 8))
STEPS = 100
SEEDS = [0, 1, 2]
P = E2.P

def adam(f, p0, steps, lr, mask=None, e0=None):
    params = np.array(onp.array(p0, dtype=float), requires_grad=True)
    opt = qml.AdamOptimizer(lr)
    errs = [(float(f(params)) - e0) / abs(e0)]
    for _ in range(steps):
        if mask is None:
            params = opt.step(f, params)
        else:
            g = qml.grad(f)(params) * mask
            params = np.array(opt.apply_grad(g, (params,))[0], requires_grad=True)
        errs.append((float(f(params)) - e0) / abs(e0))
    return errs, onp.array(params)

def optimize_source(h):
    """Best angles for the 8-qubit chain at field h (best of 3 small-Gaussian starts, 300 steps)."""
    e0 = E2.ground_energy(8, h); f = E2.energy_fn(8, h)
    best = None
    for s in range(3):
        p0 = onp.random.default_rng(500 + s).normal(0, 0.1, 2 * P)
        errs, p = adam(f, p0, 300, 0.05, e0=e0)
        if best is None or errs[-1] < best[0]:
            best = (errs[-1], p)
    return best[1].tolist(), float(best[0])

def layerwise(f, e0, seed):
    rng = onp.random.default_rng(900 + seed)
    params = onp.zeros(2 * P); params[:2] = rng.normal(0, 0.1, 2)
    errs = None
    for s in range(1, P + 1):
        mask = onp.zeros(2 * P); mask[:2 * s] = 1.0
        e, params = adam(f, params, STEPS // P, 0.05, mask=mask, e0=e0)
        errs = e if errs is None else errs + e[1:]
    return errs

def job(args):
    n, h, starts, start_only = args
    e0 = E2.ground_energy(n, h); f = E2.energy_fn(n, h)
    out = []
    for name, seed, p0, lr in starts:
        if start_only:
            errs = [(float(f(np.array(p0))) - e0) / abs(e0)]
        else:
            errs, _ = adam(f, p0, STEPS, lr, e0=e0)
        out.append(dict(n=n, h=float(h), e0=e0, method=name, seed=seed, errs=errs))
    if not start_only:
        for s in SEEDS:
            out.append(dict(n=n, h=float(h), e0=e0, method="layerwise", seed=s, errs=layerwise(f, e0, s)))
    print(n, round(h, 2), "done", flush=True)
    return out

if __name__ == "__main__":
    t0 = time.time()
    W, _ = E2.train_initializer()                       # same seed as Experiment 2
    saved_ns = E2.TRAIN_NS
    E2.TRAIN_NS = [4]
    W4, _ = E2.train_initializer()                      # ablation: trained on 4 qubits only
    E2.TRAIN_NS = saved_ns
    with Pool(4) as pool:
        src = pool.map(optimize_source, list(E2.TRAIN_H))
    src_p = onp.array([s[0] for s in src]); src_err = [s[1] for s in src]
    print("n=8 source errors:", [round(e, 4) for e in src_err], flush=True)
    TH = onp.array(E2.TRAIN_H)
    jobs = []
    for n in TEST_NS + START_ONLY_NS:
        for h in TEST_H:
            near = src_p[onp.argmin(abs(TH - h))]
            interp = onp.array([onp.interp(h, TH, src_p[:, j]) for j in range(2 * P)])
            starts = [("learned", 0, onp.array(E2.mlp(W, h)), 0.05),
                      ("learned_lr0.01", 0, onp.array(E2.mlp(W, h)), 0.01),
                      ("learned_n4", 0, onp.array(E2.mlp(W4, h)), 0.05),
                      ("transfer_near", 0, near, 0.05),
                      ("transfer_interp", 0, interp, 0.05)]
            for s in SEEDS:
                r = onp.random.default_rng(1000 * n + s + int(h * 100))
                starts.append(("random", s, r.uniform(0, 2 * onp.pi, 2 * P), 0.05))
                starts.append(("gaussian", s, r.normal(0, 0.1, 2 * P), 0.05))
            jobs.append((n, h, starts, n in START_ONLY_NS))
    with Pool(4) as pool:
        parts = pool.map(job, jobs)
    json.dump(dict(runs=[r for p in parts for r in p], source_errors=src_err,
                   config=dict(TEST_NS=TEST_NS, START_ONLY_NS=START_ONLY_NS, TEST_H=[float(h) for h in TEST_H],
                               STEPS=STEPS, SEEDS=SEEDS, P=P)), open("exp5_results.json", "w"))
    print(f"total {time.time()-t0:.0f}s")
