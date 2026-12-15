"""Choosing the chip block that the exact methods run on.

The exact MILP and search cannot handle all 127 qubits, so they run on a connected
block of the chip. A block can hide better solutions: a round patch around the chip
centre has no straight path of 10 qubits, so a chain-shaped circuit (ising_n10)
needs 5 SWAPs there but 0 on the full chip.

Two candidate blocks are built:
  centre     a BFS ball around the chip's most central qubit (the original choice)
  footprint  shaped by the circuit: route it on the full chip with SABRE, take every
             physical qubit that solution uses (placement and SWAP endpoints), and
             grow that set outwards in breadth-first order to the requested size.
             It contains SABRE's full-chip solution.
The default ("best") keeps the candidate on which SABRE needs fewer SWAPs (footprint
on a tie). Neither shape wins everywhere: ising_n10 needs footprint (0 vs 5 SWAPs),
dnn_n8 does better on the centre block (13 vs 15).
"""
from __future__ import annotations

import networkx as nx

from .load_data import Hardware, Workload, region


def default_size(n: int) -> int:
    return max(n + 4, 2 * n)


def grow(hw: Hardware, seed_nodes, size: int) -> list[int]:
    """Connected block containing `seed_nodes`, grown by hop distance to `size`."""
    nodes = set(int(p) for p in seed_nodes)
    comps = list(nx.connected_components(hw.graph.subgraph(nodes)))
    while len(comps) > 1:                                  # join separate pieces
        a, b = min(((x, y) for x in comps[0] for y in comps[1]),
                   key=lambda e: hw.dist[e[0], e[1]])
        nodes |= set(nx.shortest_path(hw.graph, a, b))
        comps = list(nx.connected_components(hw.graph.subgraph(nodes)))
    d = hw.dist[sorted(nodes)].min(axis=0)                # hops to the nearest seed
    order = sorted(range(hw.num_qubits), key=lambda p: (d[p], p))
    return sorted(set(order[:max(size, len(nodes))]) | nodes)


def choose_block(work: Workload, hw: Hardware, size: int | None = None,
                 method: str = "best", seeds=range(10)) -> tuple[list[int], str]:
    """Physical qubits of the block, and which candidate was chosen.

    method: "best" (default), "footprint" or "centre"; see the module docstring.
    """
    from .load_data import subgraph
    from .verify import sabre
    size = size or default_size(work.n)
    centre = region(hw, size)
    if method == "centre":
        return centre, "centre"
    ws = sabre(work, hw, seeds=seeds)
    used = set(ws.layout) | {p for gap in ws.gaps for rnd in gap for e in rnd for p in e}
    foot = grow(hw, used, size)
    if method == "footprint":
        return foot, "footprint"
    score = {name: sabre(work, subgraph(hw, nodes), seeds=seeds).swaps
             for name, nodes in (("footprint", foot), ("centre", centre))}
    best = min(score, key=lambda k: (score[k], k != "footprint"))
    return (foot if best == "footprint" else centre), best


__all__ = ["choose_block", "default_size", "grow"]
