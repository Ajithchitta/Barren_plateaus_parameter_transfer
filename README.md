# Shallow Local Circuits and Small-to-Large Parameter Transfer for Mitigating Barren Plateaus

Code and results for the paper by Ajith CH (Independent Researcher). Every number, table and figure in the
paper's Results section comes from the scripts in this folder. All runs are simulations on a normal computer
(4-core CPU, no GPU), except experiment 8, which is a prepared test for a real IBM quantum computer that has
not been run yet.

## Setup

    python -m venv .venv && source .venv/bin/activate     # or: conda activate quantum
    pip install -r requirements.txt

Tested with Python 3.12 and 3.13, PennyLane 0.45.1. Run each script from this folder. On macOS and Linux, put
`OMP_NUM_THREADS=1` in front of the multi-process scripts, as shown below, so they don't slow each other down.

## Experiments

| # | What it tests | Run | Output | Time on 4 cores |
|---|---|---|---|---|
| 1 | Gradient variance: shallow or deep circuit, local or global cost, 2 to 12 qubits | `python exp1_gradient_variance.py` then `python plot_exp1.py` | exp1_results.json, exp1_fits.json, fig_exp1_gradient_variance.png | about 2.5 min |
| 2 | Learned starting points on Ising chains, trained on 4-8 qubits, tested on 10-14 | `OMP_NUM_THREADS=1 python exp2_learned_init.py` then `python analyze_exp2.py` | exp2_results.json, exp2_summary.json, fig_exp2_convergence.png | about 7 min |
| 3a | Gradients under depolarizing and amplitude-damping noise | `OMP_NUM_THREADS=1 python exp3a_noise_gradients.py` then `python plot_exp3a.py` | exp3a_results.json, fig_exp3a_noise_gradients.png | about 15 min for 3a and 3b |
| 3b | Learned starts under depolarizing noise | `OMP_NUM_THREADS=1 python exp3b_noisy_learned_init.py` then `python analyze_exp3b.py` | exp3b_results.json, exp3b_summary.json, fig_exp3b_noisy_convergence.png | (with 3a) |
| 4 | Circuit cutting: exactness, measurement cost, training | `OMP_NUM_THREADS=1 python exp4_circuit_cutting.py` then `python analyze_exp4.py` | exp4_results.json, exp4_summary.json, fig_exp4_circuit_cutting.png | about 25 min |
| 5 | Simpler alternatives (copying 8-qubit angles, layerwise) and chains up to 18 qubits | `OMP_NUM_THREADS=1 python exp5_baselines_scaling.py` then `python analyze_exp5.py` | exp5_results.json, exp5_summary.json, fig_exp5_baselines_scaling.png | about 17 min |
| 6 | Transfer on hydrogen-chain molecules H2, H4, H6 | `OMP_NUM_THREADS=1 python exp6_hydrogen_chains.py` then `python analyze_exp6.py` | exp6_results.json, exp6_summary.json, fig_exp6_hydrogen_chains.png | about 4 min |
| 7 | Transfer on MaxCut with QAOA, 10 to 16 nodes | `OMP_NUM_THREADS=1 python exp7_maxcut.py` then `python analyze_exp7.py` | exp7_results.json, exp7_summary.json, fig_exp7_maxcut.png | about 7 min |
| 8 | Prepared test on a real IBM quantum computer (not yet run) | see below | exp8_results_dryrun.json or exp8_results_real.json | about 2 min dry run |

Experiments 2, 3b and 5 import exp2_learned_init.py, so keep the files together. The .log files are the console
output of the runs reported in the paper.

## Experiment 8: real IBM hardware (optional)

    pip install qiskit qiskit-ibm-runtime qiskit-aer
    python exp8_ibm_hardware.py              # dry run: nothing is sent, no account needed
    export QISKIT_IBM_TOKEN='...'            # your own IBM Quantum API key; never commit it
    python exp8_ibm_hardware.py --real       # one job on IBM's free Open Plan, capped at 120 s of quantum time

## License

Add the license you choose (for example MIT) before making the repository public.
