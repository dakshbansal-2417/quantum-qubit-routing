"""Tests for the qroute models, solvers and verification.

They build their own small circuits, so no benchmark download is needed:
    pytest
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from qroute.easy_qp import certify, solve_easy, solve_spectral
from qroute.exact_search import exact_route, to_warm_start
from qroute.hard_milp import dag_merge, greedy_warm_start, solve_hard
from qroute.load_data import load_circuit, load_hardware, region, subgraph
from qroute.verify import check_map, equivalent, replay, routed_circuit, sabre

HEADER = 'OPENQASM 2.0;\ninclude "qelib1.inc";\n'


def qasm(tmp_path, name, n, body):
    p = tmp_path / f"{name}.qasm"
    p.write_text(f"{HEADER}qreg q[{n}];\ncreg c[{n}];\n{body}\n")
    return p


@pytest.fixture(scope="module")
def hw():
    return load_hardware()


@pytest.fixture
def triangle(tmp_path):
    """Three qubits that all interact: impossible without a SWAP on a tree-like chip."""
    return load_circuit(qasm(tmp_path, "triangle", 3,
                             "cx q[0],q[1];\ncx q[1],q[2];\ncx q[0],q[2];\ncx q[0],q[1];"))


@pytest.fixture
def all_pairs4(tmp_path):
    body = "\n".join(f"cx q[{a}],q[{b}];" for a in range(4) for b in range(a + 1, 4))
    return load_circuit(qasm(tmp_path, "pairs4", 4, body + "\n" + body))


# --------------------------------------------------------------------------- data
def test_hardware_is_fakebrisbane(hw):
    assert hw.num_qubits == 127
    assert len(hw.edges) == 144
    assert (hw.dist == hw.dist.T).all() and hw.dist.max() < 127   # symmetric, connected
    assert max(d for _, d in hw.graph.degree()) == 3              # heavy-hex: degree <= 3


def test_region_is_connected_block(hw):
    nodes = region(hw, 12)
    sub = subgraph(hw, nodes)
    assert len(nodes) == 12 and sub.num_qubits == 12
    assert sub.dist.max() < 12


def test_circuit_parsing_decomposes_toffoli(tmp_path):
    w = load_circuit(qasm(tmp_path, "tof", 3, "h q[2];\nccx q[0],q[1],q[2];\nmeasure q -> c;"))
    assert w.n == 3
    assert len(w.gates) == 6                  # standard Toffoli decomposition: 6 CNOTs
    assert w.weights.sum() == 2 * len(w.gates)


# --------------------------------------------------------------------------- easy model
def test_easy_model_is_certified_optimal():
    rng = np.random.default_rng(0)
    w = rng.integers(0, 5, size=(7, 7)).astype(float)
    w = np.triu(w, 1); w = w + w.T
    X, obj, vals = solve_spectral(w)
    cert = certify(w, X, vals)
    assert cert["optimal"]
    assert cert["centred_err"] < 1e-9 and cert["orthonormal_err"] < 1e-9
    assert obj > 0                            # constraints prevent the collapse to a point


def test_easy_layout_is_injective(hw, all_pairs4):
    sub = subgraph(hw, region(hw, 8))
    e = solve_easy(all_pairs4, sub)
    assert len(set(e.layout)) == all_pairs4.n
    assert all(0 <= p < sub.num_qubits for p in e.layout)


# --------------------------------------------------------------------------- hard model
def test_dag_merge_folds_repeats_and_layers():
    uniq, rep, layer = dag_merge([(0, 1), (0, 1), (2, 3), (1, 2)])
    assert uniq == [(0, 1), (2, 3), (1, 2)]
    assert rep == [0, 0, 1, 2]
    assert layer == [0, 0, 1]                 # (0,1) and (2,3) can run in parallel


def test_hard_milp_proves_optimum_and_verifies(hw, triangle):
    sub = subgraph(hw, region(hw, 7))
    e = solve_easy(triangle, sub)
    res = solve_hard(triangle.gates, triangle.n, sub,
                     [greedy_warm_start(triangle.gates, e.layout, sub)], time_limit=60)
    assert res.status == "optimal"
    assert res.objective == 1 and np.ceil(res.dual_bound - 1e-6) == 1
    qc = routed_circuit(triangle, res.slot_of, res.layout, res.swaps, sub)
    assert replay(triangle.gates, res.slot_of, res.layout, res.swaps, sub)["ok"]
    assert check_map(qc, sub)
    assert equivalent(triangle, res.layout, qc, sub) is True


def test_exact_search_agrees_with_milp(hw, all_pairs4):
    sub = subgraph(hw, region(hw, 8))
    ex = exact_route(all_pairs4.gates, all_pairs4.n, sub, time_limit=120)
    assert ex.status == "optimal"
    ws = to_warm_start(ex, all_pairs4.gates)
    assert replay(all_pairs4.gates, ws.slot_of, ws.layout, ws.gaps, sub)["ok"]
    res = solve_hard(all_pairs4.gates, all_pairs4.n, sub, [ws], time_limit=120)
    assert res.status == "optimal" and res.objective == ex.value


def test_fixed_layout_is_respected(hw, triangle):
    sub = subgraph(hw, region(hw, 7))
    layout = [0, 1, 2]
    ws = greedy_warm_start(triangle.gates, layout, sub)
    res = solve_hard(triangle.gates, triangle.n, sub, [ws], fix_layout=True, time_limit=60)
    assert res.layout == layout


# --------------------------------------------------------------------------- verification
def test_replay_catches_broken_solutions(hw, triangle):
    sub = subgraph(hw, region(hw, 7))
    res = solve_hard(triangle.gates, triangle.n, sub,
                     [greedy_warm_start(triangle.gates, [0, 1, 2], sub)], time_limit=60)
    no_swaps = [[[] for _ in gap] for gap in res.swaps]
    assert not replay(triangle.gates, res.slot_of, res.layout, no_swaps, sub)["ok"]
    non_edge = [p for p in range(sub.num_qubits) if sub.dist[0, p] > 1][0]
    bad = [[[(0, non_edge)]]] + res.swaps[1:]
    assert not replay(triangle.gates, res.slot_of, res.layout, bad, sub)["ok"]


def test_sabre_baseline_is_converted_exactly(hw, all_pairs4):
    sub = subgraph(hw, region(hw, 8))
    ws = sabre(all_pairs4, sub, seeds=range(3))
    assert ws.swaps >= 0
    assert replay(all_pairs4.gates, ws.slot_of, ws.layout, ws.gaps, sub)["ok"]


# --------------------------------------------------------------------------- command line
def test_cli_end_to_end(tmp_path):
    from qroute.cli import main
    p = qasm(tmp_path, "tri", 3, "cx q[0],q[1];\ncx q[1],q[2];\ncx q[0],q[2];")
    out = tmp_path / "out.json"
    main([str(p), "--json", str(out), "--time-limit", "30", "--search-limit", "30"])
    res = json.loads(out.read_text())
    assert res["hard"]["status"] == "optimal" and res["hard"]["swaps"] == 1
    assert all(v is not False for v in res["verified"].values())


# --------------------------------------------------------------------------- noise-aware
def test_noise_objective_never_lowers_success_probability(hw, all_pairs4):
    from qroute.noise import calibration, esp, warm_from, weights
    edge_err, readout = calibration()
    nodes = sorted(region(hw, 8))
    sub = subgraph(hw, nodes)
    swap_opt = solve_hard(all_pairs4.gates, all_pairs4.n, sub,
                          [sabre(all_pairs4, sub, seeds=range(3))], time_limit=60)
    noise_opt = solve_hard(all_pairs4.gates, all_pairs4.n, sub, [warm_from(swap_opt, "swap_opt")],
                           time_limit=60, noise=weights(nodes, sub, edge_err, readout))
    e_swap = esp(all_pairs4, swap_opt.slot_of, swap_opt.layout, swap_opt.swaps, nodes, edge_err, readout)
    e_noise = esp(all_pairs4, noise_opt.slot_of, noise_opt.layout, noise_opt.swaps, nodes, edge_err, readout)
    assert noise_opt.status == "optimal"
    assert replay(all_pairs4.gates, noise_opt.slot_of, noise_opt.layout, noise_opt.swaps, sub)["ok"]
    assert e_noise["esp"] >= e_swap["esp"] - 1e-9
    assert abs(-e_noise["log_esp"] - noise_opt.cost) < 1e-6      # MILP objective = -log ESP
