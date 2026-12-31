import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
D = json.load(open("exp6_results.json")); runs = D["runs"]; cfg = D["config"]
M = ["transfer_interp", "transfer_near", "learned", "hf", "gaussian", "random"]
lab = {"transfer_interp": "Copy H4 angles, interpolated R", "transfer_near": "Copy H4 angles, nearest R", "learned": "Learned network (H2+H4)",
       "hf": "Hartree-Fock start (all zero)", "gaussian": "Small Gaussian", "random": "Uniform random"}
S = {}
for m in M:
    rs = [r for r in runs if r["method"] == m]
    err0 = [1000 * (r["energies"][0] - r["e0"]) for r in rs]
    errf = [1000 * (r["energies"][-1] - r["e0"]) for r in rs]
    miss0 = [(r["energies"][0] - r["e0"]) / (r["ehf"] - r["e0"]) for r in rs]
    missf = [(r["energies"][-1] - r["e0"]) / (r["ehf"] - r["e0"]) for r in rs]
    def first(r, thr=1.6):
        for i, e in enumerate(r["energies"]):
            if 1000 * (e - r["e0"]) <= thr: return i
        return None
    st = [first(r) for r in rs]
    S[m] = dict(runs=len(rs), start_err_mHa_median=float(np.median(err0)), final_err_mHa_median=float(np.median(errf)),
                start_missing_corr_median=float(np.median(miss0)), final_missing_corr_median=float(np.median(missf)),
                reach_chem_acc=int(sum(s is not None for s in st)), steps_to_chem_acc_median=(float(np.median([s for s in st if s is not None])) if any(s is not None for s in st) else None),
                per_R_start_mHa={str(r["R"]): round(1000 * (r["energies"][0] - r["e0"]), 2) for r in rs if r["seed"] == 0},
                per_R_final_mHa={str(r["R"]): round(1000 * (r["energies"][-1] - r["e0"]), 2) for r in rs if r["seed"] == 0})
    print(m, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in S[m].items()})
print("corr energies (mHa):", {str(r["R"]): round(1000 * (r["ehf"] - r["e0"]), 1) for r in runs if r["method"] == "hf"})
print("H4 source err:", D["h4_source_errors_mHa"], "params", cfg["n_params_H4"], cfg["n_params_H6"])
json.dump(S, open("exp6_summary.json", "w"), indent=1)
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4))
for m, mk in zip(M[:4], "o^sD"):
    rs = sorted([r for r in runs if r["method"] == m and r["seed"] == 0], key=lambda r: r["R"])
    axes[0].semilogy([r["R"] for r in rs], [1000 * (r["energies"][0] - r["e0"]) for r in rs], mk + "-", label=lab[m])
axes[0].axhline(1.6, color="gray", ls=":", label="chemical accuracy (1.6 mHa)")
axes[0].set_xlabel("Bond length R (Å)"); axes[0].set_ylabel("Error at the start (mHa)"); axes[0].set_title("(a) H6 starting error, before any training")
axes[0].legend(fontsize=7); axes[0].grid(alpha=0.3)
for m in M:
    E = np.array([[1000 * (e - r["e0"]) for e in r["energies"]] for r in runs if r["method"] == m])
    axes[1].semilogy(np.median(E, axis=0), label=lab[m])
axes[1].axhline(1.6, color="gray", ls=":")
axes[1].set_xlabel("Adam step"); axes[1].set_ylabel("Median error (mHa)"); axes[1].set_title("(b) H6 training, median over 5 bond lengths")
axes[1].legend(fontsize=7); axes[1].grid(alpha=0.3)
fig.tight_layout(); fig.savefig("fig_exp6_hydrogen_chains.png", dpi=200)
