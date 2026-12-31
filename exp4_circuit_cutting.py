"""Experiment 4: circuit cutting (wire cutting) with PennyLane's qml.cut_circuit.

Circuit: two blocks of k qubits that share one "bridge" qubit (n = 2k - 1).
Block = 2 layers of RY, RZ on each qubit + CZ ladder inside the block.
  K = 0: A then B, run as one n-qubit circuit (no cut)
  K = 1: A, cut on the bridge wire, B
  K = 2: A, cut, B, cut, A again (the bridge wire is cut twice)
Each fragment acts on at most k qubits.

4a  exact simulation: cut vs uncut values and gradients, number of fragment circuits, run time
4b  finite shots: spread of the energy estimate, same shots per circuit and same total shots
4c  training a 7-qubit TFIM (h = 1) with parameter-shift gradients, uncut vs one cut, exact and 1000 shots
Run:  OMP_NUM_THREADS=1 python exp4_circuit_cutting.py
"""
import json, time, sys
import numpy as onp
import pennylane as qml
from pennylane import numpy as np
from multiprocessing import Pool

def block(params, wires):
    for l in range(params.shape[0]):
        for i, w in enumerate(wires):
            qml.RY(params[l, i, 0], wires=w)
            qml.RZ(params[l, i, 1], wires=w)
        for a, b in zip(wires[:-1], wires[1:]):
            qml.CZ(wires=[a, b])

def local_cost_H(n):
    return qml.Hamiltonian([1.0 / n] * n, [qml.PauliZ(i) for i in range(n)])

def tfim_H(n, h=1.0):
    return qml.Hamiltonian([-1.0] * (n - 1) + [-h] * n,
                           [qml.PauliZ(i) @ qml.PauliZ(i + 1) for i in range(n - 1)] + [qml.PauliX(i) for i in range(n)])

def make(k, K, H, shots=None, seed=None, diff="best"):
    n = 2 * k - 1
    A, B = list(range(k)), list(range(k - 1, n))
    def circ(pA, pB, pA2):
        block(pA, A)
        if K >= 1: qml.WireCut(wires=k - 1)
        block(pB, B)
        if K >= 2:
            qml.WireCut(wires=k - 1)
            block(pA2, A)
        return qml.expval(H)
    dev = qml.device("default.qubit", wires=n, seed=seed)
    kw = dict(diff_method=diff)
    if shots: kw["shots"] = shots
    qn = qml.QNode(circ, dev, **kw)
    if K == 0:
        return qn, 1
    cutq = qml.cut_circuit(qn, device_wires=qml.wires.Wires(range(n)))
    return cutq, None

def count_tapes(k, K, H, params):
    n = 2 * k - 1
    qn = make(k, 0 if K == 0 else K, H)[0]
    if K == 0: return 1, n
    base = qml.QNode(lambda a, b, c: None, qml.device("default.qubit", wires=n))
    A, B = list(range(k)), list(range(k - 1, n))
    with qml.queuing.AnnotatedQueue() as q:
        block(params[0], A); qml.WireCut(wires=k - 1); block(params[1], B)
        if K >= 2:
            qml.WireCut(wires=k - 1); block(params[2], A)
        qml.expval(H)
    tape = qml.tape.QuantumScript.from_queue(q)
    tapes, _ = qml.cut_circuit(tape, device_wires=qml.wires.Wires(range(n)))
    return len(tapes), max(len(t.wires) for t in tapes)

def rand_params(rng, k, scale=None):
    f = (lambda s: rng.normal(0, scale, s)) if scale else (lambda s: rng.uniform(0, 2 * onp.pi, s))
    return [np.array(f((2, k, 2)), requires_grad=True) for _ in range(3)]

def part_a():
    out = []
    rng = onp.random.default_rng(11)
    for k in [3, 4, 5, 6]:
        n = 2 * k - 1; H = local_cost_H(n)
        for K in [1, 2]:
            ref, _ = make(k, 0 if K == 1 else 0, H)
            # reference: the same uncut circuit (A,B or A,B,A)
            def uncut(pA, pB, pA2, K=K, k=k, n=n, H=H):
                dev = qml.device("default.qubit", wires=n)
                @qml.qnode(dev)
                def c(pA, pB, pA2):
                    block(pA, list(range(k))); block(pB, list(range(k - 1, n)))
                    if K >= 2: block(pA2, list(range(k)))
                    return qml.expval(H)
                return c(pA, pB, pA2), qml.grad(c)(pA, pB, pA2)
            cutq, _ = make(k, K, H)
            dv, dg, tu, tc = [], [], [], []
            for _ in range(5):
                P = rand_params(rng, k)
                t = time.time(); vu, gu = uncut(*P); tu.append(time.time() - t)
                t = time.time(); vc = cutq(*P); gc = qml.grad(cutq)(*P); tc.append(time.time() - t)
                dv.append(abs(float(vu) - float(vc)))
                dg.append(max(float(onp.max(onp.abs(onp.array(a) - onp.array(b)))) for a, b in zip(gu, gc) if a is not None and onp.size(a)))
            nt, width = count_tapes(k, K, H, P)
            out.append(dict(k=k, n=n, K=K, max_value_diff=max(dv), max_grad_diff=max(dg), fragment_circuits=nt,
                            max_fragment_width=width, time_uncut_s=float(onp.median(tu)), time_cut_s=float(onp.median(tc))))
            print("4a", out[-1], flush=True)
    return out

def build_tapes(k, K, H, flat, shots=None):
    """Return (tapes, fn) for one parameter vector; fn maps tape results to the estimate."""
    n = 2 * k - 1
    pA, pB, pA2 = flat.reshape(3, 2, k, 2)
    with qml.queuing.AnnotatedQueue() as q:
        block(pA, list(range(k)))
        if K >= 1: qml.WireCut(wires=k - 1)
        block(pB, list(range(k - 1, n)))
        if K >= 2:
            qml.WireCut(wires=k - 1); block(pA2, list(range(k)))
        qml.expval(H)
    tape = qml.tape.QuantumScript.from_queue(q)
    if K == 0:
        tapes, fn = [tape], (lambda r: r[0])
    else:
        tapes, fn = qml.cut_circuit(tape, device_wires=qml.wires.Wires(range(n)))
    if shots:
        tapes = [t.copy(shots=shots) for t in tapes]
    return tapes, fn

def estimate_many(k, K, H, flats, shots=None, seed=None):
    """Estimate the cost for many parameter vectors in one batch of circuit runs."""
    n = 2 * k - 1
    allt, fns, sizes = [], [], []
    for f in flats:
        t, fn = build_tapes(k, K, H, f, shots)
        allt += t; fns.append(fn); sizes.append(len(t))
    res = qml.execute(allt, qml.device("default.qubit", wires=n, seed=seed), diff_method=None)
    out, i = [], 0
    for fn, s in zip(fns, sizes):
        out.append(float(fn(res[i:i + s]))); i += s
    return out, len(allt)

def part_b(args):
    K, S, R = args
    k = 4; n = 7; H = local_cost_H(n)
    rng = onp.random.default_rng(5)
    ntapes = len(build_tapes(k, K, H, onp.zeros(3 * 2 * k * 2))[0])
    res = []
    for pset in range(5):
        flat = rng.uniform(0, 2 * onp.pi, 3 * 2 * k * 2)
        exact = estimate_many(k, K, H, [flat])[0][0]
        for label, s in [("same_shots_per_circuit", S), ("same_total_shots", max(1, S // ntapes))]:
            if K == 0 and label == "same_total_shots":
                continue
            vals = [estimate_many(k, K, H, [flat], shots=s, seed=10000 * pset + r)[0][0] for r in range(R)]
            res.append(dict(K=K, budget=label, shots_per_circuit=s, circuits=ntapes, total_shots=s * ntapes,
                            pset=pset, exact=exact, mean=float(onp.mean(vals)), std=float(onp.std(vals, ddof=1)), repeats=R))
    print("4b", K, [(r["budget"][:4], round(r["std"], 5)) for r in res], flush=True)
    return res

def part_c(args):
    K, seed, shots = args
    k = 4; n = 7; H = tfim_H(n)
    from scipy.sparse.linalg import eigsh
    e0 = float(eigsh(H.sparse_matrix(wire_order=range(n)), k=1, which="SA")[0][0])
    rng = onp.random.default_rng(100 + seed)
    m = 2 * 2 * k * 2                     # trainable: blocks A and B
    theta = rng.normal(0, 0.1, m)
    pad = onp.zeros(2 * k * 2)            # third block unused (K <= 1)
    full = lambda th: onp.concatenate([th, pad])
    mom, vel, lr, b1, b2 = onp.zeros(m), onp.zeros(m), 0.05, 0.9, 0.999
    errs = [(estimate_many(k, K, H, [full(theta)])[0][0] - e0) / abs(e0)]
    used, runs, t0 = 0, 0, time.time()
    for step in range(1, 41):
        shifted = []
        for j in range(m):
            for sgn in (+1, -1):
                th = theta.copy(); th[j] += sgn * onp.pi / 2; shifted.append(full(th))
        vals, nt = estimate_many(k, K, H, shifted, shots=shots, seed=None if shots is None else 7919 * seed + step)
        runs += nt; used += nt * (shots or 0)
        g = 0.5 * (onp.array(vals[0::2]) - onp.array(vals[1::2]))
        mom = b1 * mom + (1 - b1) * g; vel = b2 * vel + (1 - b2) * g * g
        theta = theta - lr * (mom / (1 - b1 ** step)) / (onp.sqrt(vel / (1 - b2 ** step)) + 1e-8)
        errs.append((estimate_many(k, K, H, [full(theta)])[0][0] - e0) / abs(e0))
    print("4c", K, seed, shots, round(errs[-1], 4), f"circuits={runs}", f"{time.time()-t0:.0f}s", flush=True)
    return dict(K=K, seed=seed, shots=shots, e0=e0, errs=errs, circuit_runs=runs, total_shots=used, seconds=time.time() - t0)

if __name__ == "__main__":
    t0 = time.time()
    A = part_a()
    with Pool(4) as pool:
        Bres = pool.map(part_b, [(K, 1000, 40) for K in [0, 1, 2]])
        Cres = pool.map(part_c, [(K, s, sh) for K in [0, 1] for s in [0, 1, 2] for sh in [None, 1000]])
    json.dump(dict(part_a=A, part_b=[r for p in Bres for r in p], part_c=Cres), open("exp4_results.json", "w"), indent=1)
    print(f"total {time.time()-t0:.0f}s")
