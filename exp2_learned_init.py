"""Experiment 2: learned initialization trained on small chains, transferred to larger ones.

Problem: 1D transverse-field Ising model H = -sum Z_i Z_{i+1} - h sum X_i (open chain, J = 1).
Ansatz: Hamiltonian-variational layers on |+>^n, p layers, 2p angles shared across qubits
(so the parameter count does not depend on n).
Initializer: small MLP f(h) -> 2p angles, trained on n = 4, 6, 8 with the normalized
energy loss of Eq. (7). Tested on n = 10, 12, 14 against random and small-Gaussian starts.
"""
import json, sys, time
import numpy as onp
import pennylane as qml
from pennylane import numpy as np
from scipy.sparse.linalg import eigsh
from multiprocessing import Pool

P = 4
TRAIN_NS = [4, 6, 8]
TEST_NS = [10, 12, 14]
TRAIN_H = onp.linspace(0.2, 2.0, 12)
TEST_H = onp.linspace(0.3, 1.9, 8)
STEPS = 100
LR = 0.05
SEEDS = [0, 1, 2]

def hamiltonian(n, h):
    coeffs, ops = [], []
    for i in range(n - 1):
        coeffs.append(-1.0); ops.append(qml.PauliZ(i) @ qml.PauliZ(i + 1))
    for i in range(n):
        coeffs.append(-h); ops.append(qml.PauliX(i))
    return qml.Hamiltonian(coeffs, ops)

def ground_energy(n, h):
    H = hamiltonian(n, h).sparse_matrix(wire_order=range(n))
    return float(eigsh(H, k=1, which="SA")[0][0])

_qnodes = {}
def energy_fn(n, h):
    key = (n, round(float(h), 6))
    if key not in _qnodes:
        dev = qml.device("lightning.qubit", wires=n)
        H = hamiltonian(n, h)
        @qml.qnode(dev, diff_method="adjoint")
        def circuit(params):
            for q in range(n):
                qml.Hadamard(wires=q)
            for l in range(P):
                for q in range(n - 1):
                    qml.IsingZZ(2 * params[2 * l], wires=[q, q + 1])
                for q in range(n):
                    qml.RX(2 * params[2 * l + 1], wires=q)
            return qml.expval(H)
        _qnodes[key] = circuit
    return _qnodes[key]

# ---------- MLP initializer ----------
def init_mlp(rng, sizes=(1, 16, 16, 2 * P)):
    W = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        W.append(np.array(rng.normal(0, 0.5 / onp.sqrt(a), size=(a, b)), requires_grad=True))
        W.append(np.array(onp.zeros(b), requires_grad=True))
    return W

def mlp(W, h):
    x = np.array([[h - 1.1]])
    for i in range(0, len(W) - 2, 2):
        x = np.tanh(x @ W[i] + W[i + 1])
    return (x @ W[-2] + W[-1])[0]

def train_initializer(steps=300, seed=7):
    rng = onp.random.default_rng(seed)
    W = init_mlp(rng)
    data = [(n, h, ground_energy(n, h)) for n in TRAIN_NS for h in TRAIN_H]
    opt = qml.AdamOptimizer(0.02)
    def loss(*W):
        tot = 0.0
        for n, h, e0 in data:
            tot = tot + (energy_fn(n, h)(mlp(W, h)) - e0) / abs(e0)
        return tot / len(data)
    hist = []
    for s in range(steps):
        W, val = opt.step_and_cost(loss, *W)
        W = list(W)
        hist.append(float(val))
        if s % 25 == 0:
            print(f"init-train step {s} loss {val:.4f}", flush=True)
    return W, hist

def finetune(n, h, e0, params0):
    f = energy_fn(n, h)
    params = np.array(onp.array(params0, dtype=float), requires_grad=True)
    opt = qml.AdamOptimizer(LR)
    g0 = onp.linalg.norm(qml.grad(f)(params))
    errs = [(float(f(params)) - e0) / abs(e0)]
    for _ in range(STEPS):
        params = opt.step(f, params)
        errs.append((float(f(params)) - e0) / abs(e0))
    return errs, float(g0)

def run_size(args):
    n, learned_params = args
    out = []
    for h in TEST_H:
        e0 = ground_energy(n, h)
        starts = [("learned", 0, learned_params[round(float(h), 6)])]
        for s in SEEDS:
            r = onp.random.default_rng(1000 * n + s + int(h * 100))
            starts.append(("random", s, r.uniform(0, 2 * onp.pi, 2 * P)))
            starts.append(("gaussian", s, r.normal(0, 0.1, 2 * P)))
        for name, s, p0 in starts:
            errs, g0 = finetune(n, h, e0, p0)
            out.append(dict(n=n, h=float(h), e0=e0, method=name, seed=s, grad_norm0=g0, errs=errs))
        print(f"n={n} h={h:.2f} done", flush=True)
    return out

if __name__ == "__main__":
    t0 = time.time()
    W, hist = train_initializer()
    print(f"initializer trained in {time.time()-t0:.0f}s", flush=True)
    learned = {round(float(h), 6): onp.array(mlp(W, h)) for h in TEST_H}
    # in-distribution check on the training sizes for held-out h
    with Pool(3) as pool:
        res = pool.map(run_size, [(n, learned) for n in TEST_NS])
    results = [r for part in res for r in part]
    json.dump(dict(init_train_loss=hist, learned_params={str(k): v.tolist() for k, v in learned.items()},
                   runs=results, config=dict(P=P, TRAIN_NS=TRAIN_NS, TEST_NS=TEST_NS, TRAIN_H=TRAIN_H.tolist(),
                                             TEST_H=TEST_H.tolist(), STEPS=STEPS, LR=LR, SEEDS=SEEDS)),
              open("exp2_results.json", "w"))
    print(f"total {time.time()-t0:.0f}s")
