"""Experiment 6: small-to-large parameter transfer on molecules (linear hydrogen chains, STO-3G).

Molecules: H2 (4 qubits), H4 (8 qubits), H6 (12 qubits), equally spaced, bond length R in angstrom.
Hamiltonians from PennyLane's built-in quantum chemistry (Hartree-Fock, STO-3G, Jordan-Wigner).
Circuit: Hartree-Fock state, then every double and single excitation gate (UCCSD-style, as in
qml.qchem.excitations), one angle per excitation.
Transfer rule: each excitation is labelled by how far its orbitals sit below or above the Fermi level
(spin-orbital offsets). An H6 excitation whose label also exists in H4 gets the H4 angle; others start at 0.
Starts compared on H6 at 5 new bond lengths:
  hf               all angles 0 (the usual chemistry start)
  transfer_near    optimized H4 angles at the nearest training bond length, mapped as above
  transfer_interp  optimized H4 angles interpolated in R, mapped as above
  learned          small network f(R) -> angles for all H4 labels, trained on H2 and H4 (Eq. 7 style loss)
  gaussian         small Gaussian sigma = 0.1 (3 seeds)
  random           uniform [0, 2pi) (3 seeds)
Then 60 Adam steps (learning rate 0.02). Errors are reported in milliHartree against exact
diagonalization in the right electron sector, and as the fraction of correlation energy still missing.
Run:  OMP_NUM_THREADS=1 python exp6_hydrogen_chains.py
"""
import json, time
import numpy as onp
import pennylane as qml
from pennylane import numpy as np
from scipy.sparse.linalg import eigsh
from multiprocessing import Pool

TRAIN_R = [0.6, 0.8, 1.0, 1.2, 1.4, 1.6]
TEST_R = [0.7, 0.9, 1.1, 1.3, 1.5]
STEPS, LR, SEEDS = 60, 0.02, [0, 1, 2]

_cache = {}
def problem(na, R):
    key = (na, round(R, 4))
    if key in _cache: return _cache[key]
    mol = qml.qchem.Molecule(["H"] * na, onp.array([[0, 0, i * R] for i in range(na)], float), unit="angstrom")
    H, nq = qml.qchem.molecular_hamiltonian(mol)
    M = H.sparse_matrix(wire_order=range(nq)).tocsr()
    idx = [i for i in range(2 ** nq) if bin(i).count("1") == na
           and sum((i >> (nq - 1 - q)) & 1 for q in range(0, nq, 2)) == na // 2]
    e0 = float(eigsh(M[idx][:, idx], k=1, which="SA")[0][0])
    singles, doubles = qml.qchem.excitations(na, nq)
    hf = qml.qchem.hf_state(na, nq)
    dev = qml.device("lightning.qubit", wires=nq)
    @qml.qnode(dev, diff_method="adjoint")
    def f(p):
        qml.BasisState(hf, wires=range(nq))
        for j, w in enumerate(doubles): qml.DoubleExcitation(p[j], wires=w)
        for j, w in enumerate(singles): qml.SingleExcitation(p[len(doubles) + j], wires=w)
        return qml.expval(H)
    ehf = float(f(np.zeros(len(doubles) + len(singles))))
    labels = [label(w, na) for w in doubles + singles]
    _cache[key] = (f, e0, ehf, labels)
    return _cache[key]

def label(wires, ne):
    occ = sorted(ne - 1 - w for w in wires if w < ne)      # depth below the Fermi level
    vir = sorted(w - ne for w in wires if w >= ne)         # height above it
    return (len(wires), tuple(occ), tuple(vir))

def adam(f, p0, steps, lr):
    p = np.array(onp.array(p0, float), requires_grad=True); opt = qml.AdamOptimizer(lr)
    vals = [float(f(p))]
    for _ in range(steps):
        p = opt.step(f, p); vals.append(float(f(p)))
    return vals, onp.array(p)

def optimize_h4(R):
    f, e0, ehf, labels = problem(4, R)
    vals, p = adam(f, onp.zeros(len(labels)), 300, 0.05)
    return dict(zip([str(l) for l in labels], p.tolist())), (vals[-1] - e0) * 1000

def init_mlp(rng, nout):
    sizes = (1, 16, 16, nout); W = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        W.append(np.array(rng.normal(0, 0.5 / onp.sqrt(a), (a, b)), requires_grad=True))
        W.append(np.array(onp.zeros(b), requires_grad=True))
    return W

def mlp(W, R):
    x = np.array([[R - 1.1]])
    for i in range(0, len(W) - 2, 2): x = np.tanh(x @ W[i] + W[i + 1])
    return 0.3 * (x @ W[-2] + W[-1])[0]

def train_network(all_labels):
    data = []
    for na in [2, 4]:
        for R in TRAIN_R:
            f, e0, ehf, labels = problem(na, R)
            data.append((f, e0, ehf, [all_labels.index(l) for l in labels]))
    W = init_mlp(onp.random.default_rng(7), len(all_labels)); opt = qml.AdamOptimizer(0.02)
    def loss(*W):
        tot = 0.0
        for R, (f, e0, ehf, ix) in zip(TRAIN_R * 2, data):
            out = mlp(W, R)
            tot = tot + (f(np.stack([out[i] for i in ix])) - e0) / abs(ehf - e0)
        return tot / len(data)
    hist = []
    for s in range(300):
        W, v = opt.step_and_cost(loss, *W); W = list(W); hist.append(float(v))
        if s % 50 == 0: print("network step", s, round(float(v), 4), flush=True)
    return W, hist

def job(args):
    R, starts = args
    f, e0, ehf, labels = problem(6, R)
    out = []
    for name, seed, p0 in starts:
        vals, _ = adam(f, p0, STEPS, LR)
        out.append(dict(R=R, method=name, seed=seed, e0=e0, ehf=ehf, energies=vals))
    print("H6 R", R, "done", flush=True)
    return out

if __name__ == "__main__":
    t0 = time.time()
    with Pool(4) as pool:
        src = pool.map(optimize_h4, TRAIN_R)
    print("H4 source errors (mHa):", [round(s[1], 2) for s in src], flush=True)
    h4_labels = problem(4, 1.0)[3]
    W, hist = train_network(h4_labels)
    jobs = []
    for R in TEST_R:
        labels6 = problem(6, R)[3]
        def mapped(d): return onp.array([d.get(str(l), 0.0) for l in labels6])
        near = src[int(onp.argmin([abs(r - R) for r in TRAIN_R]))][0]
        keys = list(src[0][0].keys())
        interp = {k: float(onp.interp(R, TRAIN_R, [s[0][k] for s in src])) for k in keys}
        net = dict(zip([str(l) for l in h4_labels], onp.array(mlp(W, R)).tolist()))
        starts = [("hf", 0, onp.zeros(len(labels6))), ("transfer_near", 0, mapped(near)),
                  ("transfer_interp", 0, mapped(interp)), ("learned", 0, mapped(net))]
        for s in SEEDS:
            r = onp.random.default_rng(100 * s + int(R * 10))
            starts.append(("gaussian", s, r.normal(0, 0.1, len(labels6))))
            starts.append(("random", s, r.uniform(0, 2 * onp.pi, len(labels6))))
        jobs.append((R, starts))
    _cache.clear()
    with Pool(4) as pool:
        parts = pool.map(job, jobs)
    json.dump(dict(runs=[r for p in parts for r in p], h4_source_errors_mHa=[s[1] for s in src], network_loss=hist,
                   config=dict(TRAIN_R=TRAIN_R, TEST_R=TEST_R, STEPS=STEPS, LR=LR, SEEDS=SEEDS,
                               n_params_H4=len(h4_labels), n_params_H6=len(problem(6, 1.1)[3]))),
              open("exp6_results.json", "w"))
    print(f"total {time.time()-t0:.0f}s")
