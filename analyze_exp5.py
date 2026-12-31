import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
D = json.load(open("exp5_results.json")); runs = D["runs"]; cfg = D["config"]
M = ["learned", "learned_lr0.01", "learned_n4", "transfer_near", "transfer_interp", "layerwise", "gaussian", "random"]
lab = {"learned": "Learned (SBLI), lr 0.05", "learned_lr0.01": "Learned (SBLI), lr 0.01", "learned_n4": "Learned, trained on 4 qubits only",
       "transfer_near": "Copy 8-qubit optimum, nearest h", "transfer_interp": "Copy 8-qubit optimum, interpolated h",
       "layerwise": "Layerwise from near zero", "gaussian": "Small Gaussian", "random": "Uniform random"}
S = {}
for n in cfg["TEST_NS"] + cfg["START_ONLY_NS"]:
    for m in M:
        rs = [r for r in runs if r["n"] == n and r["method"] == m]
        if not rs: continue
        e0 = [r["errs"][0] for r in rs]; ef = [r["errs"][-1] for r in rs]
        S[f"{n}-{m}"] = dict(n=n, method=m, runs=len(rs), start_median=float(np.median(e0)),
                            final_median=float(np.median(ef)) if len(rs[0]["errs"]) > 1 else None,
                            below2_final=(int(sum(e < 0.02 for e in ef)) if len(rs[0]["errs"]) > 1 else None))
for k, v in S.items(): print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items() if a not in ("n", "method")})
json.dump(dict(summary=S, source_errors=D["source_errors"]), open("exp5_summary.json", "w"), indent=1)
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4))
ns = cfg["TEST_NS"] + cfg["START_ONLY_NS"]
for m, mk in zip(["learned", "learned_n4", "transfer_near", "transfer_interp", "gaussian", "random"], "osD^vx"):
    y = [S[f"{n}-{m}"]["start_median"] for n in ns if f"{n}-{m}" in S]
    axes[0].semilogy(ns[:len(y)], y, mk + "-", label=lab[m])
axes[0].set_xlabel("Qubits n"); axes[0].set_ylabel("Median relative error at step 0"); axes[0].set_title("(a) Quality of the starting point")
axes[0].legend(fontsize=7); axes[0].grid(alpha=0.3)
n = 16
for m in ["learned", "learned_lr0.01", "transfer_interp", "layerwise", "gaussian", "random"]:
    E = np.array([r["errs"] for r in runs if r["n"] == n and r["method"] == m])
    axes[1].semilogy(np.median(E, axis=0), label=lab[m])
axes[1].set_xlabel("Adam step"); axes[1].set_ylabel("Median relative error"); axes[1].set_title("(b) Training at 16 qubits, median over 8 field values")
axes[1].legend(fontsize=7); axes[1].grid(alpha=0.3)
fig.tight_layout(); fig.savefig("fig_exp5_baselines_scaling.png", dpi=200)
