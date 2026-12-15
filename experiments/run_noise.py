"""Noise-aware experiment: fewest SWAPs vs highest success probability.

For each small circuit (on one chip block, chosen around the low-error qubits that
Qiskit's noise-aware compiler picks):
  sabre            SABRE (noise-blind) on the block
  swap_opt         our MILP minimizing SWAPs
  noise_opt        our MILP maximizing the estimated success probability (ESP),
                   warm-started with swap_opt, so it can only be better or equal
  qiskit_l1        Qiskit's noise-aware layout (level 1, VF2) on the full chip,
                   routed by SABRE with the same CNOT/SWAP accounting
ESP is computed the same way for all four (see src/qroute/noise.py).

Usage:  python experiments/run_noise.py [--time-limit 60] [--max-gates 45]
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qroute.hard_milp import dag_merge, greedy_warm_start, solve_hard  # noqa: E402
from qroute.load_data import list_small_circuits, load_circuit, load_hardware, subgraph  # noqa: E402
from qroute.noise import calibration, esp, noise_block, warm_from, weights  # noqa: E402
from qroute.verify import replay, sabre  # noqa: E402

OUT = ROOT / "experiments" / "results"


def run(time_limit: float, max_gates: int):
    hw = load_hardware()
    edge_err, readout = calibration()
    rows = []
    for path in list_small_circuits():
        try:
            w = load_circuit(path)
        except Exception:
            continue
        K = len(dag_merge(w.gates)[0])
        if w.n < 3 or K == 0 or K > max_gates:
            continue
        nodes, qk, qk_e, qk_block = noise_block(w, hw, edge_err, readout)
        sub = subgraph(hw, nodes)
        nw = weights(nodes, sub, edge_err, readout)
        score = lambda ws: -esp(w, ws.slot_of, ws.layout, ws.gaps, nodes, edge_err,  # noqa: E731
                                readout)["log_esp"]

        sab = sabre(w, sub)
        warm = [sab, qk_block, greedy_warm_start(w.gates, qk_block.layout, sub)]
        swap_opt = solve_hard(w.gates, w.n, sub, warm, time_limit=time_limit)
        noise_opt = solve_hard(w.gates, w.n, sub, warm + [warm_from(swap_opt, "swap_opt")],
                               time_limit=time_limit, noise=nw, warm_key=score)

        def summary(tag, slot_of, layout, swaps):
            e = esp(w, slot_of, layout, swaps, nodes, edge_err, readout)
            ok = replay(w.gates, slot_of, layout, swaps, sub)["ok"]
            return {f"{tag}_swaps": e["swaps"], f"{tag}_esp": round(e["esp"], 5),
                    f"{tag}_worst_coupler": round(e["worst_coupler"], 4), f"{tag}_ok": ok}

        row = {"circuit": w.name, "n": w.n, "gates": len(w.gates), "block": len(nodes)}
        row.update(summary("sabre", sab.slot_of, sab.layout, sab.gaps))
        row.update(summary("swap_opt", swap_opt.slot_of, swap_opt.layout, swap_opt.swaps))
        row.update(summary("noise_opt", noise_opt.slot_of, noise_opt.layout, noise_opt.swaps))
        row.update({"swap_opt_status": swap_opt.status, "noise_opt_status": noise_opt.status,
                    "noise_opt_bound_esp": round(math.exp(-noise_opt.dual_bound), 5),
                    "qiskit_l1_esp": round(qk_e["esp"], 5), "qiskit_l1_swaps": qk.swaps,
                    "qiskit_l1_worst_coupler": round(qk_e["worst_coupler"], 4)})
        rows.append(row)
        print(f"{w.name}: ESP sabre {row['sabre_esp']:.3f} | swap-opt {row['swap_opt_esp']:.3f} "
              f"({row['swap_opt_swaps']} SWAPs) | noise-opt {row['noise_opt_esp']:.3f} "
              f"({row['noise_opt_swaps']} SWAPs, {noise_opt.status}) | qiskit {qk_e['esp']:.3f}",
              flush=True)
        OUT.mkdir(exist_ok=True)
        pd.DataFrame(rows).to_csv(OUT / "noise_results.csv", index=False)
    print(f"\nSaved {len(rows)} circuits to {OUT / 'noise_results.csv'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--time-limit", type=float, default=60.0)
    ap.add_argument("--max-gates", type=int, default=45)
    a = ap.parse_args()
    run(a.time_limit, a.max_gates)
