"""Noise-aware routing: use FakeBrisbane's calibration data, not just its wiring.

FakeBrisbane carries an error rate for every coupler (its native two-qubit gate is
ECR) and a readout error for every qubit. Errors differ a lot across the chip
(median coupler 0.8 %, worst 100 %: one coupler is broken), so the solution with the
fewest SWAPs is not always the one most likely to give the right answer.

Estimated success probability (ESP) of a routed circuit, the standard figure of
merit for noise-aware compilation:

    ESP = prod_CNOTs (1 - eps_e) * prod_SWAPs (1 - eps_e)^3 * prod_qubits (1 - ro_p)

with eps_e the error of the coupler a CNOT/SWAP runs on (a CNOT is one ECR, a SWAP
three), and ro_p the readout error where each logical qubit ends up. Single-qubit
gate errors (median 0.02 %) are left out. Taking -log turns ESP into a sum of
weights w = -log(1 - eps), which is what the MILP's noise objective minimizes.
"""
from __future__ import annotations

import math

import numpy as np
from qiskit import transpile

from .hard_milp import WarmStart, apply_swap
from .load_data import Hardware, Workload

EPS_CAP = 0.999   # a 100 % error coupler gets weight -log(0.001) instead of infinity


def calibration() -> tuple[dict, np.ndarray]:
    """Coupler errors {(p, q): eps} (undirected, p < q) and readout errors per qubit."""
    from qiskit_ibm_runtime.fake_provider import FakeBrisbane
    t = FakeBrisbane().target
    edge = {}
    for (p, q), props in t["ecr"].items():
        key = (min(p, q), max(p, q))
        edge[key] = min(edge.get(key, 1.0), props.error)
    readout = np.array([t["measure"][(p,)].error for p in range(t.num_qubits)])
    return edge, readout


def weights(nodes: list[int], hw_block: Hardware, edge_err: dict, readout: np.ndarray) -> dict:
    """MILP noise weights for a block (block index -> chip qubit via `nodes`)."""
    w = [-math.log(1 - min(edge_err[tuple(sorted((nodes[p], nodes[q])))], EPS_CAP))
         for p, q in hw_block.edges]
    r = [-math.log(1 - min(readout[nodes[p]], EPS_CAP)) for p in range(hw_block.num_qubits)]
    return {"edge": np.array(w), "readout": np.array(r)}


def esp(work: Workload, slot_of, layout, swaps, nodes, edge_err, readout) -> dict:
    """Success probability of a solution given in block indices (slot form)."""
    def err(p, q):
        return min(edge_err[tuple(sorted((nodes[p], nodes[q])))], 1.0)
    where = list(layout)
    logp, n_swaps, worst = 0.0, 0, 0.0
    for k, gap in enumerate(swaps):
        for rnd in gap:
            for p, q in rnd:
                e = err(p, q)
                logp += 3 * math.log(max(1 - e, 1e-300)); n_swaps += 1; worst = max(worst, e)
                where = apply_swap(where, p, q)
        for j, (a, b) in enumerate(work.gates):
            if slot_of[j] == k:
                e = err(where[a], where[b])
                logp += math.log(max(1 - e, 1e-300)); worst = max(worst, e)
    for p in where:
        logp += math.log(1 - readout[nodes[p]])
    return {"esp": math.exp(logp), "log_esp": logp, "swaps": n_swaps, "worst_coupler": worst}


def warm_from(res, source: str) -> WarmStart:
    """Turn a HardResult into a warm start for another MILP solve."""
    return WarmStart(source, list(res.layout), list(res.slot_of), res.swaps)


def qiskit_noise_layout(work: Workload, seeds=range(3)) -> list[list[int]]:
    """Initial layouts chosen by Qiskit's noise-aware compiler (level 1: VF2Layout and
    VF2PostLayout use the calibration data to pick low-error qubits).

    Only the layout is taken from Qiskit. It is then routed with the same CNOT/SWAP
    accounting as our models, so that gate cancellations Qiskit can make on our
    CNOT-only skeleton circuits (an artefact: single-qubit gates were removed) do not
    distort the comparison.
    """
    from qiskit_ibm_runtime.fake_provider import FakeBrisbane
    backend = FakeBrisbane()
    layouts = []
    for seed in seeds:
        out = transpile(work.circuit, backend=backend, optimization_level=1, seed_transpiler=seed)
        lay = [int(p) for p in out.layout.initial_index_layout(filter_ancillas=True)[: work.n]]
        if lay not in layouts:
            layouts.append(lay)
    return layouts


def noise_block(work: Workload, hw: Hardware, edge_err, readout, size: int | None = None):
    """Chip block around the low-error qubits Qiskit's noise-aware layout picks.

    Returns (block nodes, Qiskit baseline on the full chip as a WarmStart, its ESP dict,
    the same baseline in block indices as a WarmStart).
    """
    from .blocks import default_size, grow
    from .verify import sabre
    chip = list(range(hw.num_qubits))
    best, best_e = None, None
    for lay in qiskit_noise_layout(work):
        ws = sabre(work, hw, initial_layout=lay)
        e = esp(work, ws.slot_of, ws.layout, ws.gaps, chip, edge_err, readout)
        if best is None or e["log_esp"] > best_e["log_esp"]:
            best, best_e = ws, e
    used = set(best.layout) | {p for gap in best.gaps for rnd in gap for e in rnd for p in e}
    nodes = grow(hw, used, size or default_size(work.n))
    idx = {p: k for k, p in enumerate(nodes)}
    in_block = WarmStart("qiskit_l1", [idx[p] for p in best.layout], best.slot_of,
                         [[[(idx[p], idx[q]) for p, q in rnd] for rnd in gap] for gap in best.gaps])
    return nodes, best, best_e, in_block
