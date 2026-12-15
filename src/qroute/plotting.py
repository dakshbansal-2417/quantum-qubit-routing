"""Draw a routing solution on the chip: easy layout vs hard layout + SWAPs."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402

C_EASY, C_HARD, C_GREY = "#d1495b", "#2e86ab", "#c8c8c8"


def _draw(ax, sub, layout, title, swaps=None, gates=None):
    pos = {p: sub.pos[p] for p in range(sub.num_qubits)}
    used = {p: i for i, p in enumerate(layout)}
    nx.draw_networkx_edges(sub.graph, pos, ax=ax, edge_color=C_GREY, width=2)
    if gates:
        pairs = {}
        for a, b in gates:
            k = tuple(sorted((layout[a], layout[b])))
            pairs[k] = pairs.get(k, 0) + 1
        for (p, q), c in pairs.items():
            if sub.dist[p, q] > 1:
                ax.plot(*zip(pos[p], pos[q]), ls=":", color=C_EASY, lw=0.8 + 0.4 * c, alpha=0.7)
    if swaps:
        for p, q in swaps:
            ax.plot(*zip(pos[p], pos[q]), color=C_HARD, lw=4, alpha=0.5, solid_capstyle="round")
    nx.draw_networkx_nodes(sub.graph, pos, ax=ax, node_size=260, nodelist=list(pos),
                           node_color=["#1f3b57" if p in used else "white" for p in pos],
                           edgecolors="#1f3b57")
    nx.draw_networkx_labels(sub.graph, pos, ax=ax, font_size=8, font_color="white",
                            labels={p: f"q{i}" for p, i in used.items()})
    ax.set_title(title, fontsize=10)
    ax.axis("off")


def plot_layouts(sub, nodes, work, easy_layout, hard, path):
    """Easy layout (dotted = gates that are not adjacent) vs hard layout + SWAPs."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    _draw(axes[0], sub, easy_layout, f"Easy layout\n(dotted: interacting pairs not wired together)",
          gates=work.gates)
    sw = [e for gap in hard.swaps for rnd in gap for e in rnd]
    _draw(axes[1], sub, hard.layout, f"Hard model: {len(sw)} SWAPs\n(blue: edges where SWAPs happen)",
          swaps=sw)
    fig.suptitle(f"{work.name} on FakeBrisbane qubits {min(nodes)}–{max(nodes)}", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
