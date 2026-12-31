"""Experiment 3a: how hardware noise changes gradient size as the circuit gets deeper.

n = 6 qubits, the same hardware-efficient circuit and local cost as Experiment 1.
After every layer of rotations, each qubit gets a noise channel of strength p = 0.01:
depolarizing (unital) or amplitude damping (non-unital). We estimate
Var[dC/d theta] with the parameter-shift rule for a parameter in the FIRST layer
and one in the LAST layer, at depths L = 2, 4, 8, 16, 32, using 100 random starts.
Run:  OMP_NUM_THREADS=1 python exp3a_noise_gradients.py
"""
import json, time
import numpy as np
import pennylane as qml
from multiprocessing import Pool

N = 6
DEPTHS = [2, 4, 8, 16, 32]
SAMPLES = 100
P = 0.01
NOISES = ["none", "depolarizing", "amplitude_damping"]

def make_cost(L, noise):
    dev = qml.device("default.mixed", wires=N)
    @qml.qnode(dev)
    def circuit(theta):
        for l in range(L):
            for q in range(N):
                qml.RY(theta[l, q, 0], wires=q)
                qml.RZ(theta[l, q, 1], wires=q)
                if noise == "depolarizing":
                    qml.DepolarizingChannel(P, wires=q)
                elif noise == "amplitude_damping":
                    qml.AmplitudeDamping(P, wires=q)
            for q in range(N - 1):
                qml.CZ(wires=[q, q + 1])
        return [qml.expval(qml.PauliZ(q)) for q in range(N)]
    def cost(theta):
        z = np.array(circuit(theta), dtype=float)
        return 1.0 - np.mean((1.0 + z) / 2.0)
    return cost

def run_noise(noise):
    rng = np.random.default_rng({"none": 1, "depolarizing": 2, "amplitude_damping": 3}[noise])
    out = []
    for L in DEPTHS:
        cost = make_cost(L, noise)
        t0 = time.time()
        g_first, g_last = [], []
        for _ in range(SAMPLES):
            th = rng.uniform(0, 2 * np.pi, size=(L, N, 2))
            for idx, store in [((0, 0, 0), g_first), ((L - 1, 0, 0), g_last)]:
                a, b = th.copy(), th.copy()
                a[idx] += np.pi / 2; b[idx] -= np.pi / 2
                store.append(0.5 * (cost(a) - cost(b)))
        out.append(dict(noise=noise, L=L, n=N, p=P if noise != "none" else 0.0, samples=SAMPLES,
                        var_first=float(np.var(g_first)), var_last=float(np.var(g_last))))
        print(noise, L, f"first={np.var(g_first):.3e} last={np.var(g_last):.3e} {time.time()-t0:.0f}s", flush=True)
    return out

if __name__ == "__main__":
    with Pool(3) as pool:
        parts = pool.map(run_noise, NOISES)
    json.dump([r for p in parts for r in p], open("exp3a_results.json", "w"), indent=1)
