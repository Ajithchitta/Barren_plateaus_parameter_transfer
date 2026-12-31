import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
D = json.load(open("exp3b_results.json")); runs = D["runs"]; cfg = D["config"]
M = ["learned", "gaussian", "random"]
lab = {"learned": "Learned (SBLI)", "gaussian": "Small Gaussian σ=0.1", "random": "Random uniform [0,2π)"}
summary = []
for p in cfg["PS"]:
    for m in M:
        s6 = [r for r in runs if r["kind"] == "tune" and r["p"] == p and r["method"] == m]
        s8 = [r for r in runs if r["kind"] == "start" and r["p"] == p and r["method"] == m]
        row = dict(p=p, method=m,
                   n6_start_median=float(np.median([r["errs"][0] for r in s6])),
                   n6_final_median=float(np.median([r["errs"][-1] for r in s6])),
                   n8_start_median=float(np.median([r["errs"][0] for r in s8])))
        summary.append(row)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
# best final error reached by any start, per (h, p): a rough floor set by noise and circuit depth
floor = {}
for p in cfg["PS"]:
    floor[p] = float(np.median([min(r["errs"][-1] for r in runs if r["kind"] == "tune" and r["p"] == p and r["h"] == h) for h in cfg["TEST_H"]]))
print("median best final per p:", floor)
json.dump(dict(summary=summary, best_final_median=floor), open("exp3b_summary.json", "w"), indent=1)
fig, axes = plt.subplots(1, len(cfg["PS"]), figsize=(13, 3.6), sharey=True)
for ax, p in zip(axes, cfg["PS"]):
    for m in M:
        E = np.array([r["errs"] for r in runs if r["kind"] == "tune" and r["p"] == p and r["method"] == m])
        x = np.arange(E.shape[1]); ax.semilogy(x, np.median(E, axis=0), label=lab[m])
        ax.fill_between(x, np.percentile(E, 25, axis=0), np.percentile(E, 75, axis=0), alpha=0.2)
    ax.set_title(f"depolarizing p = {p}"); ax.set_xlabel("Adam step"); ax.grid(alpha=0.3)
axes[0].set_ylabel("Error vs noiseless E₀"); axes[0].legend(fontsize=7)
fig.suptitle("6-qubit TFIM under depolarizing noise: median and 25–75% band over 4 field values")
fig.tight_layout(); fig.savefig("fig_exp3b_noisy_convergence.png", dpi=200)
