import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
D = json.load(open("exp2_results.json"))
runs = D["runs"]; cfg = D["config"]
methods = ["learned", "gaussian", "random"]
labels = {"learned": "Learned (SBLI)", "gaussian": "Small Gaussian σ=0.1", "random": "Random uniform [0,2π)"}
def first_step(errs, thr):
    for i, e in enumerate(errs):
        if e <= thr: return i
    return None
summary = {}
for n in cfg["TEST_NS"]:
    for m in methods:
        rs = [r for r in runs if r["n"] == n and r["method"] == m]
        e0 = np.array([r["errs"][0] for r in rs]); ef = np.array([r["errs"][-1] for r in rs])
        g0 = np.array([r["grad_norm0"] for r in rs])
        s5 = [first_step(r["errs"], 0.05) for r in rs]; s2 = [first_step(r["errs"], 0.02) for r in rs]
        summary[f"{n}-{m}"] = dict(n=n, method=m, runs=len(rs),
            init_err_median=float(np.median(e0)), final_err_median=float(np.median(ef)),
            final_err_mean=float(np.mean(ef)), final_err_max=float(np.max(ef)),
            grad_norm0_median=float(np.median(g0)),
            reach5=float(np.mean([s is not None for s in s5])), steps5_median=(float(np.median([s for s in s5 if s is not None])) if any(s is not None for s in s5) else None),
            reach2=float(np.mean([s is not None for s in s2])), steps2_median=(float(np.median([s for s in s2 if s is not None])) if any(s is not None for s in s2) else None))
json.dump(summary, open("exp2_summary.json", "w"), indent=1)
for k, v in summary.items():
    print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items() if a not in ("n", "method")})
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
for ax, n in zip(axes, cfg["TEST_NS"]):
    for m in methods:
        E = np.array([r["errs"] for r in runs if r["n"] == n and r["method"] == m])
        med = np.median(E, axis=0); lo, hi = np.percentile(E, 25, axis=0), np.percentile(E, 75, axis=0)
        x = np.arange(E.shape[1]); ax.semilogy(x, med, label=labels[m]); ax.fill_between(x, lo, hi, alpha=0.2)
    ax.set_title(f"n = {n} qubits"); ax.set_xlabel("Adam step"); ax.grid(alpha=0.3)
axes[0].set_ylabel("Relative energy error (C − E₀)/|E₀|"); axes[0].legend(fontsize=8)
fig.suptitle("TFIM fine-tuning from three kinds of start (median and 25–75% band over 8 field values)")
fig.tight_layout(); fig.savefig("fig_exp2_convergence.png", dpi=200)
