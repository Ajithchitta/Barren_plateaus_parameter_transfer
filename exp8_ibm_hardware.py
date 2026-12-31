"""Experiment 8: small-to-large transfer on a real IBM quantum computer (sized to stay inside the free Open Plan).

Problem: the same transverse-field Ising chain and 4-layer Hamiltonian-variational circuit as Experiments 2 and 5,
    H = -sum Z_i Z_{i+1} - h sum X_i  (open chain), 8 angles shared across qubits.
What it measures: the energy at the START only (no training on hardware), for
    copy8     angles optimized on an 8-qubit chain at the same field h (done here on your laptop, no network)
    gaussian  small Gaussian angles, sigma = 0.1
    random    uniform angles in [0, 2 pi), 2 seeds
at fields h = 0.5, 1.0, 1.5. That is 12 sets of angles, all in ONE job. The exact ground-state energy for any
chain length comes from the free-fermion formula, so the error can be checked at sizes we could not simulate before.

Modes
  python exp8_ibm_hardware.py          dry run (default): no account, no cost, nothing sent anywhere. Compiles the
                                       circuit for IBM's 156-qubit Fez device (a saved copy of its settings), runs a
                                       noisy simulation at 12 qubits with Fez-like error rates, and estimates the
                                       real run's quantum time.
  python exp8_ibm_hardware.py --real   real run on the least busy IBM device (default 20 qubits). Needs your token
                                       in the environment variable QISKIT_IBM_TOKEN (never paste it into a chat).
Options: --n 20 (chain length), --shots 4096, --max-seconds 120 (IBM stops the job if it uses more quantum time,
         and the script sends nothing if its own estimate is above this).
         --mitigate: stronger error mitigation (resilience level 2: zero-noise extrapolation, gate twirling,
         dynamical decoupling). Uses about 3x the quantum time, so pair it with --max-seconds 300.
Install once:  pip install qiskit qiskit-ibm-runtime qiskit-aer scipy
Output: exp8_results_dryrun.json or exp8_results_real.json, plus a table printed at the end.
"""
import argparse, json, os, sys, time
import numpy as np
from scipy.optimize import minimize

P = 4
H_LIST = [0.5, 1.0, 1.5]

# ---------- classical part: a small statevector simulator for the chain circuit ----------
def zz_diag(n):
    z = 1 - 2 * ((np.arange(2 ** n)[:, None] >> np.arange(n)[::-1]) & 1)
    return (z[:, :-1] * z[:, 1:]).sum(1).reshape((2,) * n).astype(float)

def state(params, n, zz):
    psi = np.full((2,) * n, 2 ** (-n / 2), dtype=complex)          # |+> on every qubit
    for l in range(P):
        g, b = params[2 * l], params[2 * l + 1]
        psi = psi * np.exp(-1j * g * zz)                            # prod_i IsingZZ(2g) = exp(-i g sum ZZ)
        c, s = np.cos(b), np.sin(b)
        for q in range(n):                                          # RX(2b) = exp(-i b X)
            psi = c * psi - 1j * s * np.flip(psi, axis=q)
    return psi

def energy(params, n, h, zz):
    psi = state(params, n, zz)
    ezz = float(np.sum(np.abs(psi) ** 2 * zz))
    ex = sum(float(np.real(np.vdot(psi, np.flip(psi, axis=q)))) for q in range(n))
    return -ezz - h * ex

def exact_energy(n, h):
    """Open-chain TFIM ground energy from free fermions: minus the sum of singular values of a bidiagonal matrix."""
    B = np.diag([h] * n) + np.diag([1.0] * (n - 1), 1)
    return -np.linalg.svd(B, compute_uv=False).sum()

def optimize_source(h, n=8, restarts=12, seed=0):
    zz = zz_diag(n); rng = np.random.default_rng(seed); best = None
    for r in range(restarts):
        p0 = rng.normal(0, 0.3, 2 * P) if r else np.array([v for i in range(1, P + 1) for v in (0.2 * i, 0.2 * (P - i + 1))])
        res = minimize(energy, p0, args=(n, h, zz), method="BFGS")
        if best is None or res.fun < best.fun: best = res
    return best.x, (best.fun - exact_energy(n, h)) / abs(exact_energy(n, h))

def starts():
    out = []
    for h in H_LIST:
        src, err8 = optimize_source(h)
        print(f"  8-qubit source at h = {h}: relative error {100 * err8:.2f}%", flush=True)
        r = np.random.default_rng(int(100 * h))
        out += [dict(h=h, method="copy8", seed=0, params=src.tolist()),
                dict(h=h, method="gaussian", seed=0, params=r.normal(0, 0.1, 2 * P).tolist()),
                dict(h=h, method="random", seed=0, params=r.uniform(0, 2 * np.pi, 2 * P).tolist()),
                dict(h=h, method="random", seed=1, params=r.uniform(0, 2 * np.pi, 2 * P).tolist())]
    return out

# ---------- quantum part ----------
def build(n):
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector
    th = ParameterVector("t", 2 * P); qc = QuantumCircuit(n)
    qc.h(range(n))
    for l in range(P):
        for start in (0, 1):                                        # even bonds, then odd bonds
            for i in range(start, n - 1, 2):
                qc.rzz(2 * th[2 * l], i, i + 1)                     # RZZ(2g) = exp(-i g ZZ), same as PennyLane IsingZZ(2g)
        for q in range(n):
            qc.rx(2 * th[2 * l + 1], q)
    return qc

def observable(n, h):
    from qiskit.quantum_info import SparsePauliOp
    terms = [("ZZ", [i, i + 1], -1.0) for i in range(n - 1)] + [("X", [i], -h) for i in range(n)]
    return SparsePauliOp.from_sparse_list(terms, num_qubits=n)

def estimate_seconds(n_sets, shots):
    """Rough, deliberately high estimate of quantum time: 2 measurement settings (ZZ and X) per set of angles,
    about 0.3 ms per shot, 50% extra for measurement-error calibration, plus 10 s fixed overhead per job."""
    return 1.5 * n_sets * 2 * shots * 300e-6 + 10.0

def dry_run_values(n, S, backend, shots):
    """Noisy simulation on your laptop: the circuit compiled to IBM's native gates on a line of n qubits, with
    depolarizing errors set to the device's median two-qubit and one-qubit error rates."""
    from qiskit import transpile
    from qiskit.transpiler import CouplingMap
    from qiskit_aer.noise import NoiseModel, depolarizing_error
    from qiskit_aer.primitives import EstimatorV2 as AerEstimator
    tgt = backend.target
    def med(name):
        if name not in tgt: return None
        errs = [p.error for p in tgt[name].values() if p is not None and p.error is not None]
        return float(np.median(errs)) if errs else None
    e2 = med("cz") or med("ecr") or 3e-3; e1 = med("sx") or 3e-4
    print(f"  median two-qubit error {e2:.2e}, one-qubit error {e1:.2e}", flush=True)
    nm = NoiseModel(); nm.add_all_qubit_quantum_error(depolarizing_error(e2, 2), ["cz"])
    nm.add_all_qubit_quantum_error(depolarizing_error(e1, 1), ["sx", "x"])
    qc = transpile(build(n), basis_gates=["cz", "rz", "sx", "x"], coupling_map=CouplingMap.from_line(n),
                   initial_layout=list(range(n)), optimization_level=1, seed_transpiler=1)
    est = AerEstimator(options=dict(backend_options=dict(noise_model=nm, method="density_matrix"),
                                    default_precision=1 / np.sqrt(shots)))
    res = est.run([(qc, observable(n, s["h"]), s["params"]) for s in S]).result()
    return [(float(r.data.evs), float(r.data.stds)) for r in res]

def run(args):
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    n = args.n if args.real else min(args.n, 12)
    print("Step 1: optimizing the 8-qubit source angles on your laptop", flush=True)
    S = starts()

    if args.real:
        from qiskit_ibm_runtime import QiskitRuntimeService
        token = os.environ.get("QISKIT_IBM_TOKEN")
        if not token:
            sys.exit("Set your IBM token first:  export QISKIT_IBM_TOKEN='...'   (never paste it into a chat)")
        service = QiskitRuntimeService(channel="ibm_quantum_platform", token=token,
                                       instance=os.environ.get("QISKIT_IBM_INSTANCE") or None,
                                       plans_preference=["open"])   # use your free Open Plan instance first
        backend = service.least_busy(operational=True, simulator=False, min_num_qubits=n)
    else:
        from qiskit_ibm_runtime.fake_provider import FakeFez
        backend = FakeFez()
    print(f"Step 2: device {backend.name}, chain of {args.n} qubits", flush=True)

    isa = generate_preset_pass_manager(optimization_level=3, backend=backend, seed_transpiler=1).run(build(args.n))
    ops = isa.count_ops(); two_q = sum(v for k, v in ops.items() if k in ("cz", "ecr", "cx", "rzz"))
    print(f"  compiled for the device: depth {isa.depth()}, two-qubit gates {two_q}", flush=True)
    est = estimate_seconds(len(S), args.shots) * (3 if args.mitigate else 1)   # zero-noise extrapolation runs about 3 noise levels
    print(f"Step 3: estimated quantum time for the real run: about {est:.0f} s or less (cap {args.max_seconds} s)", flush=True)
    if args.real and est > args.max_seconds:
        sys.exit("The estimate is above the cap, so nothing was sent. Lower --shots.")

    used = None; t0 = time.time()
    if args.real:
        from qiskit_ibm_runtime import EstimatorV2 as Estimator
        pubs = [(isa, observable(n, s["h"]).apply_layout(isa.layout), s["params"]) for s in S]
        estimator = Estimator(mode=backend)                         # job mode: allowed on the free Open Plan
        estimator.options.default_shots = args.shots
        estimator.options.resilience_level = 2 if args.mitigate else 1   # 1: measurement-error mitigation (TREX); 2: adds zero-noise extrapolation
        if args.mitigate:
            estimator.options.dynamical_decoupling.enable = True     # quiet idle qubits
            estimator.options.twirling.enable_gates = True           # turn coherent gate errors into random noise
        estimator.options.max_execution_time = args.max_seconds    # IBM stops the job past this much quantum time
        print("Step 4: sending ONE job to IBM (it can wait in a queue for a while)", flush=True)
        job = estimator.run(pubs); print(f"  job id {job.job_id()}", flush=True)
        res = job.result()
        try: used = job.usage()
        except Exception: pass
        values = [(float(r.data.evs), float(r.data.stds)) for r in res]
    else:
        print("Step 4: noisy simulation at 12 qubits with Fez-like error rates (nothing is sent anywhere)", flush=True)
        values = dry_run_values(n, S, backend, args.shots)

    zz = zz_diag(n) if n <= 22 else None
    rows = []
    for s, (hw, sd) in zip(S, values):
        e0 = exact_energy(n, s["h"])
        ideal = energy(np.array(s["params"]), n, s["h"], zz) if zz is not None else None
        rows.append(dict(s, n=n, exact=e0, measured=hw, std=sd, ideal=ideal,
                         err_measured=(hw - e0) / abs(e0), err_ideal=None if ideal is None else (ideal - e0) / abs(e0)))
    out = dict(backend=backend.name, real=args.real, mitigated=args.mitigate, n=n, shots=args.shots, compiled_depth=isa.depth(),
               compiled_two_qubit_gates=two_q, estimated_seconds=est, quantum_seconds_used=used,
               wall_seconds=time.time() - t0, rows=rows)
    fn = ("exp8_results_real_mitigated.json" if args.mitigate else "exp8_results_real.json") if args.real else "exp8_results_dryrun.json"
    json.dump(out, open(fn, "w"), indent=1)

    print(f"\nResults ({backend.name}, n = {n}). Relative energy error at the start, lower is better:")
    print(f"{'h':>4} {'start':>9} {'seed':>4} {'noiseless':>10} {'measured':>10}")
    for r in rows:
        ide = "" if r["err_ideal"] is None else f"{100 * r['err_ideal']:.1f}%"
        print(f"{r['h']:>4} {r['method']:>9} {r['seed']:>4} {ide:>10} {100 * r['err_measured']:>9.1f}%")
    if used is not None: print(f"Quantum time used: {used} s")
    print(f"Saved {fn}. Paste this table back to Claude.")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--shots", type=int, default=4096)
    ap.add_argument("--max-seconds", type=int, default=120)
    ap.add_argument("--mitigate", action="store_true", help="stronger error mitigation (zero-noise extrapolation, twirling, dynamical decoupling); about 3x the quantum time")
    run(ap.parse_args())
