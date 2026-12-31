"""Experiment 7: small-to-large parameter transfer on a graph problem (MaxCut with QAOA).

Graphs: connected Erdos-Renyi random graphs G(n, d/(n-1)) with average degree about d.
Circuit: QAOA with p = 4 layers (8 angles: gamma_l for the cost layer, beta_l for the mixer), the same
for any graph size. Score: approximation ratio r = <C> / C_max, with C_max found by brute force.
Sources: 3 graphs with n = 8 for each d in {2, 3, 4, 5}, optimized for 300 Adam steps from a linear ramp.
Starts compared on new graphs with n = 10, 12, 14, 16 and d in {2.5, 3.5, 4.5} (2 graphs each):
  transfer_near    median optimized angles of the n = 8 graphs with the nearest d
  transfer_interp  those median angles interpolated in d
  learned          small network f(d) -> 8 angles, trained on n = 6 and 8 graphs (loss: 1 - r)
  ramp             linear ramp (annealing-inspired start, Sack and Serbyn 2021), time step 0.75
  gaussian         small Gaussian sigma = 0.1 (3 seeds)
  random           uniform [0, 2pi) (3 seeds)
Then 60 Adam steps, learning rate 0.02.
Run:  OMP_NUM_THREADS=1 python exp7_maxcut.py
"""
import json, time
import numpy as onp
import networkx as nx
import pennylane as qml
from pennylane import numpy as np
from multiprocessing import Pool

P = 4
TRAIN_D = [2.0, 3.0, 4.0, 5.0]
TEST_D = [2.5, 3.5, 4.5]
TEST_NS = [10, 12, 14, 16]
STEPS, LR, SEEDS = 60, 0.02, [0, 1, 2]
RAMP_DT = 0.75

def graph(n, d, seed):
    s = seed
    while True:
        G = nx.gnp_random_graph(n, d / (n - 1), seed=s)
        if nx.is_connected(G): return G
        s += 1000

def cmax(G, n):
    x = onp.arange(2 ** n, dtype=onp.int64); c = onp.zeros(2 ** n, dtype=onp.int32)
    for i, j in G.edges(): c += ((x >> i) ^ (x >> j)) & 1
    return int(c.max())

def ratio_fn(G, n):
    """Returns f(params) = -<C>/C_max (to be minimized) and C_max."""
    m = G.number_of_edges(); cm = cmax(G, n)
    H = qml.Hamiltonian([0.5] * m, [qml.PauliZ(i) @ qml.PauliZ(j) for i, j in G.edges()])
    dev = qml.device("lightning.qubit", wires=n)
    @qml.qnode(dev, diff_method="adjoint")
    def circ(p):
        for q in range(n): qml.Hadamard(wires=q)
        for l in range(P):
            for i, j in G.edges(): qml.IsingZZ(p[2 * l], wires=[i, j])
            for q in range(n): qml.RX(2 * p[2 * l + 1], wires=q)
        return qml.expval(H)
    return (lambda p: (circ(p) - 0.5 * m) / cm), cm      # <C> = m/2 - <sum ZZ>/2

def ramp():
    # gamma_i = (i/p) dt, beta_i = -(1 - i/p) dt; the minus sign matches this circuit's mixer convention
    return onp.array([v for i in range(1, P + 1) for v in (i / P * RAMP_DT, -(1 - i / P) * RAMP_DT)])

def adam(f, p0, steps, lr):
    p = np.array(onp.array(p0, float), requires_grad=True); opt = qml.AdamOptimizer(lr)
    vals = [-float(f(p))]
    for _ in range(steps):
        p = opt.step(f, p); vals.append(-float(f(p)))
    return vals, onp.array(p)

def source(args):
    d, k = args
    G = graph(8, d, 100 * k + int(10 * d)); f, _ = ratio_fn(G, 8)
    vals, p = adam(f, ramp(), 300, 0.05)
    return d, p.tolist(), vals[-1]

def mlp_init(rng):
    sizes = (1, 16, 16, 2 * P); W = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        W.append(np.array(rng.normal(0, 0.5 / onp.sqrt(a), (a, b)), requires_grad=True))
        W.append(np.array(onp.zeros(b), requires_grad=True))
    return W

def mlp(W, d):
    x = np.array([[(d - 3.5) / 1.5]])
    for i in range(0, len(W) - 2, 2): x = np.tanh(x @ W[i] + W[i + 1])
    return (x @ W[-2] + W[-1])[0] + np.array(ramp())     # predicts a correction to the ramp

def train_network():
    data = [ratio_fn(graph(n, d, 7 * k + n), n)[0] for n in [6, 8] for d in TRAIN_D for k in range(2)]
    ds = [d for n in [6, 8] for d in TRAIN_D for k in range(2)]
    W = mlp_init(onp.random.default_rng(7)); opt = qml.AdamOptimizer(0.02)
    def loss(*W):
        return sum(1 + f(mlp(W, d)) for f, d in zip(data, ds)) / len(data)
    hist = []
    for s in range(300):
        W, v = opt.step_and_cost(loss, *W); W = list(W); hist.append(float(v))
        if s % 50 == 0: print("network step", s, round(float(v), 4), flush=True)
    return W, hist

def job(args):
    n, d, g, starts = args
    G = graph(n, d, 5000 + 31 * g + n + int(10 * d)); f, cm = ratio_fn(G, n)
    out = []
    for name, seed, p0 in starts:
        vals, _ = adam(f, p0, STEPS, LR)
        out.append(dict(n=n, d=d, graph=g, edges=G.number_of_edges(), cmax=cm, method=name, seed=seed, ratios=vals))
    print("n", n, "d", d, "graph", g, "done", flush=True)
    return out

if __name__ == "__main__":
    t0 = time.time()
    with Pool(4) as pool:
        src = pool.map(source, [(d, k) for d in TRAIN_D for k in range(3)])
    med = {d: onp.median(onp.array([p for dd, p, r in src if dd == d]), axis=0) for d in TRAIN_D}
    print("source ratios:", [(d, round(r, 4)) for d, p, r in src], flush=True)
    W, hist = train_network()
    jobs = []
    for n in TEST_NS:
        for d in TEST_D:
            near = med[min(TRAIN_D, key=lambda x: (abs(x - d), x))]
            interp = onp.array([onp.interp(d, TRAIN_D, [med[x][j] for x in TRAIN_D]) for j in range(2 * P)])
            starts = [("transfer_near", 0, near), ("transfer_interp", 0, interp),
                      ("learned", 0, onp.array(mlp(W, d))), ("ramp", 0, ramp())]
            for s in SEEDS:
                r = onp.random.default_rng(100 * s + n + int(10 * d))
                starts.append(("gaussian", s, r.normal(0, 0.1, 2 * P)))
                starts.append(("random", s, r.uniform(0, 2 * onp.pi, 2 * P)))
            for g in range(2):
                jobs.append((n, d, g, starts))
    with Pool(4) as pool:
        parts = pool.map(job, jobs)
    json.dump(dict(runs=[r for p in parts for r in p], sources=[dict(d=d, params=p, ratio=r) for d, p, r in src],
                   network_loss=hist, config=dict(P=P, TRAIN_D=TRAIN_D, TEST_D=TEST_D, TEST_NS=TEST_NS,
                                                  STEPS=STEPS, LR=LR, SEEDS=SEEDS, RAMP_DT=RAMP_DT)),
              open("exp7_results.json", "w"))
    print(f"total {time.time()-t0:.0f}s")
