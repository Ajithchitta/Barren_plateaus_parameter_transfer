"""Experiment 1: gradient variance at random initialization vs number of qubits.

Hardware-efficient ansatz (RY, RZ on every qubit + CZ ladder), parameters drawn
uniformly from [0, 2pi). We estimate Var[dC/d theta_1] with the parameter-shift
rule for four settings: shallow/deep circuit x local/global cost (Cerezo et al. 2021b).
"""
import json, time
import numpy as np
import pennylane as qml

SEED = 1234
SAMPLES = 200
NS = [2, 4, 6, 8, 10, 12]
SHALLOW_L = 2

def make_cost(n, L, kind):
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev)
    def circuit(theta):  # theta shape (batch, L, n, 2)
        for l in range(L):
            for q in range(n):
                qml.RY(theta[:, l, q, 0], wires=q)
                qml.RZ(theta[:, l, q, 1], wires=q)
            for q in range(n - 1):
                qml.CZ(wires=[q, q + 1])
        if kind == "global":
            return qml.probs(wires=range(n))
        return [qml.expval(qml.PauliZ(q)) for q in range(n)]

    def cost(theta):
        out = circuit(theta)
        if kind == "global":
            out = np.asarray(out)
            return 1.0 - out[:, 0]
        z = np.stack([np.asarray(o) for o in out], axis=1)
        return 1.0 - np.mean((1.0 + z) / 2.0, axis=1)
    return cost

def grad_samples(n, L, kind, rng):
    theta = rng.uniform(0, 2 * np.pi, size=(SAMPLES, L, n, 2))
    plus, minus = theta.copy(), theta.copy()
    plus[:, 0, 0, 0] += np.pi / 2
    minus[:, 0, 0, 0] -= np.pi / 2
    cost = make_cost(n, L, kind)
    return 0.5 * (cost(plus) - cost(minus))

def main():
    rng = np.random.default_rng(SEED)
    results = []
    for n in NS:
        for depth_name, L in [("shallow", SHALLOW_L), ("deep", 4 * n)]:
            for kind in ["local", "global"]:
                t0 = time.time()
                g = grad_samples(n, L, kind, rng)
                results.append(dict(n=n, depth=depth_name, L=L, cost=kind,
                                    var=float(np.var(g)), mean=float(np.mean(g)),
                                    samples=SAMPLES))
                print(n, depth_name, L, kind, f"var={np.var(g):.3e}", f"{time.time()-t0:.1f}s", flush=True)
    with open("exp1_results.json", "w") as f:
        json.dump(results, f, indent=1)

if __name__ == "__main__":
    main()
