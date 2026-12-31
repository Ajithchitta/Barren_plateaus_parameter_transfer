import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = json.load(open("exp1_results.json"))
fig, ax = plt.subplots(figsize=(5.5, 4))
fits = {}
for depth in ["shallow", "deep"]:
    for cost in ["local", "global"]:
        rows = [r for r in R if r["depth"] == depth and r["cost"] == cost]
        n = np.array([r["n"] for r in rows]); v = np.array([r["var"] for r in rows])
        sl, ic = np.polyfit(n[n >= 4], np.log2(v[n >= 4]), 1)
        fits[f"{depth}-{cost}"] = dict(slope_log2_per_qubit=sl, var=dict(zip(n.tolist(), v.tolist())))
        ax.semilogy(n, v, "o-" if cost == "local" else "s--", label=f"{depth} ({'L=2' if depth=='shallow' else 'L=4n'}), {cost} cost")
ax.set_xlabel("Number of qubits n"); ax.set_ylabel("Var[dC/dθ₁] at random start")
ax.set_title("Gradient variance vs qubits (200 samples each)")
ax.legend(fontsize=8); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig("fig_exp1_gradient_variance.png", dpi=200)
json.dump(fits, open("exp1_fits.json", "w"), indent=1)
for k, f in fits.items(): print(k, round(f["slope_log2_per_qubit"], 3))
