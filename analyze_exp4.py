import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
D = json.load(open("exp4_results.json"))
A, B, C = D["part_a"], D["part_b"], D["part_c"]
print("4a"); [print(r) for r in A]
summ = {}
for K in [0, 1, 2]:
    for bud in ["same_shots_per_circuit", "same_total_shots"]:
        rs = [r for r in B if r["K"] == K and r["budget"] == bud]
        if not rs: continue
        summ[f"K{K}-{bud}"] = dict(K=K, budget=bud, circuits=rs[0]["circuits"], shots_per_circuit=rs[0]["shots_per_circuit"],
                                    total_shots=rs[0]["total_shots"], mean_std=float(np.mean([r["std"] for r in rs])),
                                    max_bias=float(max(abs(r["mean"] - r["exact"]) for r in rs)))
u = summ["K0-same_shots_per_circuit"]["mean_std"]
for k, v in summ.items():
    v["variance_ratio_vs_uncut"] = (v["mean_std"] / u) ** 2
    v["shots_overhead_for_same_precision"] = v["circuits"] * v["shots_per_circuit"] / 1000 * v["variance_ratio_vs_uncut"]
    print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items()})
csum = {}
for K in [0, 1]:
    for sh in [None, 1000]:
        rs = [r for r in C if r["K"] == K and r["shots"] == sh]
        csum[f"K{K}-shots{sh}"] = dict(final_err_median=float(np.median([r["errs"][-1] for r in rs])),
                                       final_errs=[r["errs"][-1] for r in rs], circuit_runs=rs[0]["circuit_runs"],
                                       total_shots=rs[0]["total_shots"], seconds_median=float(np.median([r["seconds"] for r in rs])))
        print(K, sh, csum[f"K{K}-shots{sh}"])
json.dump(dict(shots=summ, training=csum), open("exp4_summary.json", "w"), indent=1)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
ax = axes[0]
for K, m in [(1, "o-"), (2, "s--")]:
    rs = sorted([r for r in A if r["K"] == K], key=lambda r: r["n"])
    ax.semilogy([r["n"] for r in rs], [r["fragment_circuits"] for r in rs], m, label=f"{K} cut{'s' if K > 1 else ''}: fragment circuits")
ax.axhline(1, color="gray", lw=1, ls=":", label="no cut: 1 circuit")
ax.set_xlabel("Total qubits n (two blocks of k = (n+1)/2)"); ax.set_ylabel("Circuits run per cost evaluation")
ax.set_title("(a) Circuits needed to rebuild one value"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
ax = axes[1]
for K, sh, ls, lab in [(0, None, "-", "No cut, exact"), (1, None, "--", "1 cut, exact"), (0, 1000, "-", "No cut, 1000 shots"), (1, 1000, "--", "1 cut, 1000 shots per circuit")]:
    E = np.array([r["errs"] for r in C if r["K"] == K and r["shots"] == sh])
    ax.semilogy(np.median(E, axis=0), ls, label=lab, lw=1.5 if sh else 2.5, alpha=0.9)
ax.set_xlabel("Adam step"); ax.set_ylabel("Relative energy error"); ax.set_title("(b) 7-qubit TFIM training, median of 3 seeds")
ax.legend(fontsize=8); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig("fig_exp4_circuit_cutting.png", dpi=200)
