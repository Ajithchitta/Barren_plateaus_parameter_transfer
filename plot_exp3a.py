import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.ticker
R = json.load(open("exp3a_results.json"))
lab = {"none": "No noise", "depolarizing": "Depolarizing p=0.01", "amplitude_damping": "Amplitude damping p=0.01"}
col = {"none": "tab:blue", "depolarizing": "tab:red", "amplitude_damping": "tab:orange"}
fig, ax = plt.subplots(figsize=(5.8, 4))
for nz in ["none", "depolarizing", "amplitude_damping"]:
    rows = sorted([r for r in R if r["noise"] == nz], key=lambda r: r["L"])
    L = [r["L"] for r in rows]
    ax.loglog(L, [r["var_first"] for r in rows], "o-", color=col[nz], label=f"{lab[nz]}, first-layer θ")
    ax.loglog(L, [r["var_last"] for r in rows], "s--", color=col[nz], alpha=0.7, label=f"{lab[nz]}, last-layer θ")
ax.set_xlabel("Circuit depth L (layers)"); ax.set_ylabel("Var[dC/dθ] at random start")
ax.set_title("6 qubits, local cost, 100 samples per point")
ax.set_xticks([2, 4, 8, 16, 32]); ax.set_xticklabels(["2", "4", "8", "16", "32"]); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.legend(fontsize=7); ax.grid(alpha=0.3, which="both")
fig.tight_layout(); fig.savefig("fig_exp3a_noise_gradients.png", dpi=200)
for r in R: print(r["noise"], r["L"], f'{r["var_first"]:.2e}', f'{r["var_last"]:.2e}')
