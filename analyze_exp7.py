import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
D = json.load(open("exp7_results.json")); runs = D["runs"]; cfg = D["config"]
M = ["transfer_interp", "transfer_near", "learned", "ramp", "gaussian", "random"]
lab = {"transfer_interp": "Copy 8-node angles, interpolated d", "transfer_near": "Copy 8-node angles, nearest d", "learned": "Learned network",
       "ramp": "Linear ramp", "gaussian": "Small Gaussian", "random": "Uniform random"}
S = {}
for n in cfg["TEST_NS"]:
    for m in M:
        rs = [r for r in runs if r["n"] == n and r["method"] == m]
        S[f"{n}-{m}"] = dict(n=n, method=m, runs=len(rs), start=float(np.median([r["ratios"][0] for r in rs])),
                            final=float(np.median([r["ratios"][-1] for r in rs])), final_min=float(np.min([r["ratios"][-1] for r in rs])))
for k, v in S.items(): print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items() if a not in ("n", "method")})
print("sources:", [(s["d"], round(s["ratio"], 4)) for s in D["sources"]], "net final loss", round(D["network_loss"][-1], 4))
# per-graph: does copying beat the ramp at the start?
pairs = {}
for r in runs:
    pairs.setdefault((r["n"], r["d"], r["graph"]), {})[r["method"] + str(r["seed"])] = r
wins = sum(p["transfer_interp0"]["ratios"][0] > p["ramp0"]["ratios"][0] for p in pairs.values())
winsf = sum(p["transfer_interp0"]["ratios"][-1] >= p["ramp0"]["ratios"][-1] - 1e-9 for p in pairs.values())
print("copy beats ramp at start on", wins, "of", len(pairs), "graphs; at end on", winsf)
json.dump(dict(summary=S, copy_beats_ramp_start=int(wins), copy_ge_ramp_end=int(winsf), graphs=len(pairs)), open("exp7_summary.json", "w"), indent=1)
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4))
for m, mk in zip(M, "o^sDvx"):
    axes[0].plot(cfg["TEST_NS"], [S[f"{n}-{m}"]["start"] for n in cfg["TEST_NS"]], mk + "-", label=lab[m])
axes[0].set_xlabel("Graph size n (qubits)"); axes[0].set_ylabel("Median approximation ratio at the start"); axes[0].set_title("(a) Quality of the start, 6 graphs per size")
axes[0].legend(fontsize=7); axes[0].grid(alpha=0.3)
n = cfg["TEST_NS"][-1]
for m in M:
    E = np.array([r["ratios"] for r in runs if r["n"] == n and r["method"] == m])
    axes[1].plot(np.median(E, axis=0), label=lab[m])
axes[1].set_xlabel("Adam step"); axes[1].set_ylabel("Median approximation ratio"); axes[1].set_title(f"(b) Training at n = {n}")
axes[1].legend(fontsize=7); axes[1].grid(alpha=0.3)
fig.tight_layout(); fig.savefig("fig_exp7_maxcut.png", dpi=200)
