"""Experiment 3b: does the learned initializer still help when the circuit is noisy?

Same TFIM problem, circuit and initializer as Experiment 2 (initializer trained WITHOUT noise
on n = 4, 6, 8; same seed, so the same network). Now every gate is followed by a depolarizing
channel of strength p on the qubits it touches. We compare learned, small-Gaussian and
uniform-random starts by (i) the noisy energy error at the start for n = 6 and n = 8 and
(ii) 40 steps of Adam fine-tuning for n = 6. Errors are relative to the exact noiseless
ground-state energy E0, so they include the error caused by noise itself.
Run:  OMP_NUM_THREADS=1 python exp3b_noisy_learned_init.py   (needs exp2_learned_init.py beside it)
"""
import json, time
import numpy as onp
import pennylane as qml
from pennylane import numpy as np
from multiprocessing import Pool
import exp2_learned_init as E2

PS = [0.0, 0.001, 0.005, 0.02]
TEST_H = [0.4, 0.8, 1.2, 1.6]
START_NS = [6, 8]
TUNE_N = 6
STEPS = 40
LR = 0.05
SEEDS = [0, 1, 2]

def noisy_energy_fn(n, h, p):
    dev = qml.device("default.mixed", wires=n)
    H = E2.hamiltonian(n, h)
    @qml.qnode(dev, diff_method="backprop")
    def circuit(params):
        for q in range(n):
            qml.Hadamard(wires=q)
            if p > 0: qml.DepolarizingChannel(p, wires=q)
        for l in range(E2.P):
            for q in range(n - 1):
                qml.IsingZZ(2 * params[2 * l], wires=[q, q + 1])
                if p > 0:
                    qml.DepolarizingChannel(p, wires=q); qml.DepolarizingChannel(p, wires=q + 1)
            for q in range(n):
                qml.RX(2 * params[2 * l + 1], wires=q)
                if p > 0: qml.DepolarizingChannel(p, wires=q)
        return qml.expval(H)
    return circuit

def starts_for(n, h, learned):
    s = [("learned", 0, learned[h])]
    for seed in SEEDS:
        r = onp.random.default_rng(1000 * n + seed + int(h * 100))
        s.append(("random", seed, r.uniform(0, 2 * onp.pi, 2 * E2.P)))
        s.append(("gaussian", seed, r.normal(0, 0.1, 2 * E2.P)))
    return s

def job(args):
    kind, n, h, p, learned = args
    e0 = E2.ground_energy(n, h)
    f = noisy_energy_fn(n, h, p)
    out = []
    for name, seed, p0 in starts_for(n, h, learned):
        params = np.array(onp.array(p0, dtype=float), requires_grad=True)
        errs = [(float(f(params)) - e0) / abs(e0)]
        if kind == "tune":
            opt = qml.AdamOptimizer(LR)
            for _ in range(STEPS):
                params = opt.step(f, params)
                errs.append((float(f(params)) - e0) / abs(e0))
        out.append(dict(kind=kind, n=n, h=h, p=p, method=name, seed=seed, e0=e0, errs=errs))
    print(kind, n, h, p, "done", flush=True)
    return out

if __name__ == "__main__":
    t0 = time.time()
    W, _ = E2.train_initializer()
    learned = {h: onp.array(E2.mlp(W, h)) for h in TEST_H}
    jobs = [("start", n, h, p, learned) for n in START_NS for h in TEST_H for p in PS if n != TUNE_N]
    jobs += [("tune", TUNE_N, h, p, learned) for h in TEST_H for p in PS]
    with Pool(4) as pool:
        parts = pool.map(job, jobs)
    json.dump(dict(runs=[r for p in parts for r in p], config=dict(PS=PS, TEST_H=TEST_H, START_NS=START_NS,
              TUNE_N=TUNE_N, STEPS=STEPS, LR=LR, SEEDS=SEEDS)), open("exp3b_results.json", "w"))
    print(f"total {time.time()-t0:.0f}s")
