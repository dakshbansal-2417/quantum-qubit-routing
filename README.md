# qroute: provably optimal qubit routing on a 127-qubit IBM chip

[![tests](https://github.com/dakshbansal-2417/quantum-qubit-routing/actions/workflows/tests.yml/badge.svg)](https://github.com/dakshbansal-2417/quantum-qubit-routing/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.12%2B-blue)
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A quantum chip can only run a two-qubit gate on qubits that are physically wired together, so a compiler must **place** the circuit's qubits on the chip and insert **SWAP** gates, each of which adds noise. Industry tools (Qiskit's SABRE) do this with heuristics. **qroute solves it exactly**: a mixed-integer program plus an exact search that find the fewest SWAPs and *prove* nothing better exists, and a noise-aware variant that maximizes the probability the circuit runs correctly using the chip's real calibration data. Every answer is checked independently, including a unitary-equivalence proof.

![Price of realism](analysis/figures/price_of_realism.png)

**Headline results** (IBM FakeBrisbane, 127 qubits, 26 QASMBench circuits, every solution verified):

- **24 of 26 circuits proven optimal.** On the other two, the best solution found has a weak lower bound.
- **Ignoring the chip's wiring costs 60% more SWAPs** (96 vs 60 in total). The convex "easy" model, solved to certified global optimality, still needs up to 2× the SWAPs of the joint optimum, and 5 vs 0 on ising_n10.
- **Noise-aware routing: 1.15× higher success probability** than the fewest-SWAP solution (up to 2.15×, dnn_n8) and **1.23× higher than Qiskit's noise-aware layout**, never worse on any circuit. Sometimes the best plan uses *more* SWAPs on better couplers (qft_n4: 3 SWAPs, 78% vs 2 SWAPs, 60%).
- **Where exact methods stop**: on the full chip the model grows to 1.9 M binary variables; proofs are practical up to about 5–6 logical qubits.

Full write-up: [project report (PDF)](report/Quantum_Qubit_Routing_Report.pdf) · tables: [analysis/summary.md](analysis/summary.md)

```bash
pip install -e .
qroute my_circuit.qasm                      # fewest SWAPs, with proof and verification
qroute my_circuit.qasm --objective noise    # highest success probability
streamlit run app.py                        # interactive demo (pip install -e ".[app]")
```

![Noise-aware routing](analysis/figures/noise_aware.png)

Course optimization project. **Team:** Harit Goyal (BC2025037), Daksh Bansal (BC2025025), Tanishq Bansal (BC2025100), Kavya Singla (BC2025042)

## Quick start

You need **Python 3.12 or newer** (tested on 3.14) and **git**.

**Windows (PowerShell)**
```powershell
git clone https://github.com/dakshbansal-2417/quantum-qubit-routing.git
cd quantum-qubit-routing
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
python scripts/get_data.py
qroute data/QASMBench/small/adder_n4/adder_n4.qasm
```

**macOS / Linux**
```bash
git clone https://github.com/dakshbansal-2417/quantum-qubit-routing.git
cd quantum-qubit-routing
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python scripts/get_data.py
qroute data/QASMBench/small/adder_n4/adder_n4.qasm
```

If PowerShell refuses to run `Activate.ps1`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use `.venv\Scripts\activate.bat` from Command Prompt.

The last command routes one circuit and prints the easy solution, the SABRE baseline, the hard model's result with its proof of optimality, and the three verification checks. It takes a few seconds.

## Using the model

```bash
qroute <circuit.qasm>                     # easy + SABRE + hard + verification
qroute <circuit.qasm> --objective noise   # maximize success probability instead of fewest SWAPs
qroute <circuit.qasm> --plot out.png      # also draw easy vs hard layouts
qroute <circuit.qasm> --json out.json     # save all results
qroute <circuit.qasm> --block 20          # size of the chip block (default max(n+4, 2n))
qroute <circuit.qasm> --full-chip         # all 127 qubits (exact methods only if small)
streamlit run app.py                      # web demo: pick, upload and route circuits
pytest                                    # test suite (no data download needed)
```
Any OpenQASM 2 file works, not only QASMBench. `python route.py ...` does the same without installing the package.

## Reproducing all results

```bash
python experiments/run_all.py      # 26 small circuits, chip blocks, exact methods (~1.5 h)
python experiments/run_scale.py    # small + medium circuits on the full 127-qubit chip (~1 h)
python experiments/run_noise.py    # noise-aware vs fewest-SWAP vs Qiskit (~20 min)
python analysis/plots.py           # figures in analysis/figures/, tables in analysis/summary.md
```
The committed `experiments/results/` already contains the outputs, so `analysis/plots.py` runs without the long experiments. Solver times differ between machines; with the default time limits, SWAP counts and proofs match the committed results.

## The two models

**Easy (convex QP, closed form).** Logical qubit `i` gets a continuous position `x_i` in the plane:
`min tr(XᵀLX)` subject to `1ᵀX = 0`, `XᵀX = I`, where `L` is the Laplacian of the interaction counts `w_ij`. The constraints stop all qubits collapsing onto one point. The global optimum is given by the 2nd and 3rd eigenvectors of `L` (certificate: objective = λ₂ + λ₃). Positions are snapped onto physical qubits with a linear assignment. It ignores the wiring and the gate order.

**Hard (MILP).** Binary `x[i,p,t]` (qubit `i` on physical qubit `p` at time `t`) and `s[e,t]` (SWAP on wire `e` at time `t`). Minimize `Σ s[e,t]` subject to: one place per qubit, at most one qubit per place, every gate on a wired pair when it runs, SWAPs in a round disjoint, SWAPs move qubits and otherwise qubits stay, gate dependencies respected (gates on different qubits may run in parallel). Solved with HiGHS (branch and bound), warm-started from a greedy router or SABRE.

**Noise-aware objective.** Same constraints; the objective becomes `-log` of the estimated success probability: `Σ w_e` over the coupler each CNOT runs on, `3 w_e` per SWAP, plus readout error where each qubit ends, with `w = -log(1 - error)` from FakeBrisbane's calibration. Linearized with `y[g,e] ≥ x[a,p,t] + x[b,q,t] - 1`.

**Chip block.** The exact methods run on a connected block of `max(n+4, 2n)` qubits: the better (by SABRE) of a block shaped around SABRE's full-chip routing and a block around the chip centre. A round block has no long straight path, which cost ising_n10 5 SWAPs before the shape-aware block.

**Exact search.** The same hard problem solved by breadth-first search over (placement, gate progress), with lower-bound pruning. It gives the true optimum when the circuit is small enough and certifies the MILP's answer.

**Verification.** Every solution is replayed step by step, checked with Qiskit's `CheckMap`, and for blocks up to 11 qubits proven to be the same unitary as the original circuit.

## Results

See [analysis/summary.md](analysis/summary.md) and [analysis/figures/](analysis/figures/). On 26 small circuits the hard model is proven optimal on 24 and equals SABRE on all of them (SABRE is strong on small circuits; the point is the proof). The easy model's layout needs 96 SWAPs in total against 60. The noise-aware model is proven optimal on 20 of 26 and beats every baseline on success probability. On the full 127-qubit chip (51 small + medium circuits) the easy layout needs 2.0× the SWAPs of SABRE. Exact methods stop scaling at about 5–6 logical qubits. The report PDF describes the submitted version (centred blocks only, 22/26 proven); the numbers here include the later improvements.

## Repository layout

| Path | What it is |
|---|---|
| `src/qroute/cli.py` | The `qroute` command: whole model on one circuit (`route.py` is a shortcut) |
| `src/qroute/load_data.py` | FakeBrisbane graph, hop distances, QASMBench parsing into ordered CNOT lists |
| `src/qroute/easy_qp.py` | Easy model: spectral placement, Ky Fan certificate, LP snapping |
| `src/qroute/hard_milp.py` | Hard model: time-expanded MILP (HiGHS), SWAP or noise objective, warm starts |
| `src/qroute/exact_search.py` | Exact search: true optimum and lower bounds for small circuits |
| `src/qroute/blocks.py` | Choosing the chip block for the exact methods |
| `src/qroute/noise.py` | Calibration data, success-probability estimate, Qiskit noise-aware baseline |
| `src/qroute/verify.py` | Replay, Qiskit `CheckMap`, unitary equivalence, SABRE baseline |
| `app.py` | Streamlit demo |
| `tests/` | pytest suite, run by GitHub Actions on every push |
| `experiments/` | Experiment scripts and their results (`results/`) |
| `analysis/` | Plots and the results summary |
| `scripts/get_data.py` | Downloads the pinned QASMBench circuits |
| `docs/` | Course guidelines and the proposal presentation |
| `report/` | Project report (PDF) |
| `ROADMAP.md` | Project steps and status |

## Data
- **Hardware:** IBM `FakeBrisbane` from `qiskit-ibm-runtime` (a snapshot of the real device's coupling map; no IBM account needed).
- **Circuits:** [QASMBench](https://github.com/pnnl/QASMBench) small and medium suites, pinned to commit `357b942`.
