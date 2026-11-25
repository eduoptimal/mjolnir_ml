"""Render the discrimination graph G_x without a plotting dependency.

The graph is the one the monograph draws: nodes are the surviving hypotheses,
an edge joins two that disagree at the chosen cell, and the edge is labelled
with the full set of cells on which that pair differs. Three emitters share one
view:

    to_ascii    a compact adjacency matrix, always available (stdlib only)
    to_mermaid  the exact fenced block the monograph uses; renders on GitHub
    to_dot      Graphviz DOT, for piping into any local viewer

`phart` is deliberately not imported here: the harness stays stdlib-only. The
notebook shows the boxed `phart` render behind a guarded optional import.
"""
from __future__ import annotations

import io
import math
from dataclasses import dataclass

from mjolnir_ml.admittance.calculus import (
    State,
    is_complete_multipartite,
    version_space,
)

_DOT = "·"


@dataclass(frozen=True)
class GraphView:
    """A resolved discrimination graph, ready to emit."""

    title: str
    cell: object | None
    nodes: tuple
    values: dict
    edges: tuple
    parts: dict
    complete_multipartite: bool | None

    def as_dict(self) -> dict:
        return {"title": self.title, "cell": self.cell,
                "nodes": list(self.nodes),
                "values": dict(self.values),
                "edges": [(u, v, sorted(d, key=str))
                          for u, v, d in self.edges],
                "parts": {repr(k): list(v) for k, v in self.parts.items()},
                "complete_multipartite": self.complete_multipartite}


    def visualize(self, *, path=None, **params):
        """Render this already-resolved view."""
        return to_image(self, path=path, **params)


def _resolve(obj, cells, labels):
    if isinstance(obj, State):
        cells = obj.cells
        hyps = version_space(obj)
    else:
        if cells is None:
            raise TypeError("pass a State, or hypotheses with explicit cells")
        cells = tuple(cells)
        hyps = frozenset(tuple(h) for h in obj)
    hyps = sorted(hyps, key=lambda h: tuple(map(repr, h)))
    if labels is not None:
        labels = tuple(labels)
        if len(labels) != len(hyps):
            raise ValueError("labels must match the number of survivors")
        if len(set(labels)) != len(labels):
            raise ValueError("labels must be unique")
        names = labels
    else:
        names = tuple(f"h{i + 1}" for i in range(len(hyps)))
    return cells, hyps, names


def graph_view(obj, cell=None, *, cells=None, labels=None) -> GraphView:
    """Resolve the discrimination graph over the surviving hypotheses.

    With `cell`, this is `G_cell` (the graph permission reads). Without it, this
    is the full disagreement graph: a pair is joined when it differs anywhere.
    """
    cells, hyps, names = _resolve(obj, cells, labels)
    if cell is not None and cell not in cells:
        raise KeyError(f"unknown cell {cell!r}")
    i = None if cell is None else cells.index(cell)
    edges = []
    for a in range(len(hyps)):
        for b in range(a + 1, len(hyps)):
            diff = frozenset(cells[k] for k in range(len(cells))
                             if hyps[a][k] != hyps[b][k])
            if i is not None and cell not in diff:
                continue
            edges.append((names[a], names[b], diff))
    values = ({} if i is None else
              {names[n]: hyps[n][i] for n in range(len(hyps))})
    parts = {}
    if i is not None:
        for n in range(len(hyps)):
            parts.setdefault(hyps[n][i], []).append(names[n])
        parts = {v: tuple(ns) for v, ns in parts.items()}
    complete = (None if i is None
                else is_complete_multipartite(hyps, cells, cell))
    title = (f"G_{cell}" if cell is not None else "G (all disagreements)")
    return GraphView(title, cell, names, values, tuple(edges), parts,
                     complete)


def _token(diff) -> str:
    return "{" + ",".join(sorted(map(str, diff))) + "}"


def to_ascii(obj, cell=None, *, cells=None, labels=None,
             ascii_only=False, max_nodes=14) -> str:
    """A compact adjacency matrix (the lightweight default)."""
    view = obj if isinstance(obj, GraphView) else graph_view(
        obj, cell, cells=cells, labels=labels)
    if not view.nodes:
        return f"{view.title}: empty version space (refuted)"
    if len(view.nodes) > max_nodes:
        raise ValueError(
            f"{len(view.nodes)} survivors is too many for the matrix; "
            f"use to_dot or to_mermaid")
    mark = "." if ascii_only else _DOT
    n = len(view.nodes)
    index = {node: k for k, node in enumerate(view.nodes)}
    edge = {frozenset((u, v)): d for u, v, d in view.edges}
    grid = []
    for a in range(n):
        row = []
        for b in range(n):
            if a == b:
                row.append(mark)
                continue
            diff = edge.get(frozenset((view.nodes[a], view.nodes[b])))
            row.append(_token(diff) if diff else mark)
        grid.append(row)

    widths = [max(len(view.nodes[b]), *(len(grid[a][b]) for a in range(n)))
              for b in range(n)]
    row_w = max(len(node) for node in view.nodes)

    out = [f"{view.title} over V(Γ) ({n} survivor"
           f"{'' if n == 1 else 's'})"
           + (f", cell = {view.cell}" if view.cell is not None else "")]
    for value in sorted(view.parts, key=repr):
        out.append(f"  {view.cell}={value}: " + " ".join(view.parts[value]))
    if view.cell is not None and view.complete_multipartite:
        sizes = [len(view.parts[v]) for v in sorted(view.parts, key=repr)]
        shape = ",".join(map(str, sizes))
        out.append(f"  complete multipartite: K_{shape}")
    out.append("")
    out.append(" " * (row_w + 2)
               + "  ".join(view.nodes[b].ljust(widths[b]) for b in range(n)))
    for a in range(n):
        out.append(view.nodes[a].ljust(row_w) + "  "
                   + "  ".join(grid[a][b].ljust(widths[b]) for b in range(n)))
    if view.cell is None:
        out.append("  legend: " + f"{mark} agree everywhere; "
                   "{a,b} differ on those cells")
    else:
        out.append("  legend: " + f"{mark} agree at {view.cell}; "
                   f"{{a,b}} differ on those cells (all include {view.cell})")
    return "\n".join(out)


def to_mermaid(obj, cell=None, *, cells=None, labels=None,
               direction="LR") -> str:
    """The fenced body of a Mermaid `graph`, matching the monograph figures."""
    view = obj if isinstance(obj, GraphView) else graph_view(
        obj, cell, cells=cells, labels=labels)
    index = {node: k for k, node in enumerate(view.nodes)}
    disp = {}
    for node in view.nodes:
        if view.values:
            disp[node] = f"{node} [{view.cell}={view.values[node]}]"
        else:
            disp[node] = node
    lines = [f"graph {direction}"]
    for node in view.nodes:
        lines.append(f'  n{index[node]}(("{disp[node]}"))')
    for u, v, diff in view.edges:
        lines.append(f'  n{index[u]} ---|"{_token(diff)}"| n{index[v]}')
    return "\n".join(lines)


def to_dot(obj, cell=None, *, cells=None, labels=None, name=None) -> str:
    """Graphviz DOT (undirected), for `dot -Tsvg` or any viewer."""
    view = obj if isinstance(obj, GraphView) else graph_view(
        obj, cell, cells=cells, labels=labels)
    index = {node: k for k, node in enumerate(view.nodes)}
    graph_name = name or (f"G_{view.cell}" if view.cell is not None else "G")
    lines = [f'graph "{graph_name}" {{']
    for node in view.nodes:
        label = node
        if view.values:
            label = f"{node}\\n{view.cell}={view.values[node]}"
        lines.append(f'  n{index[node]} [label="{label}"];')
    for u, v, diff in view.edges:
        lines.append(f'  n{index[u]} -- n{index[v]} [label="{_token(diff)}"];')
    lines.append("}")
    return "\n".join(lines)


_PALETTE = ("#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed",
            "#0891b2", "#be185d", "#4d7c0f", "#9333ea", "#0f766e")

_GOOD = "#059669"
_BAD = "#dc2626"
_NEUTRAL = "#d97706"

_GOOD_WORDS = frozenset({
    "pass", "ok", "true", "safe", "release", "released", "supported",
    "compliant", "yes", "allow", "allowed", "permitted", "clean", "valid",
    "met", "satisfied", "eligible", "covered", "approved", "approve"})
_BAD_WORDS = frozenset({
    "fail", "failed", "false", "unsafe", "deny", "denied", "unsupported",
    "noncompliant", "no", "block", "blocked", "violation", "error",
    "invalid", "reject", "rejected", "not_met", "not met", "unsatisfied",
    "ineligible", "not_covered", "not covered", "declined"})
_NEUTRAL_WORDS = frozenset({
    "unknown", "review", "ask", "abstain", "neutral", "defer", "deferred",
    "pending", "n/a", "na", "none", "warn", "warning"})


def _mpl():
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from matplotlib.patches import FancyArrowPatch
    except ImportError as ex:                                  # pragma: no cover
        raise ImportError(
            "to_figure/to_image need matplotlib: pip install matplotlib"
        ) from ex
    return Figure, FigureCanvasAgg, FancyArrowPatch


def _layout(view):
    nodes = view.nodes
    if view.cell is None:
        n = max(len(nodes), 1)
        return {node: (math.cos(2 * math.pi * i / n),
                       math.sin(2 * math.pi * i / n))
                for i, node in enumerate(nodes)}, 0
    classes = sorted(view.parts, key=repr)
    pos = {}
    for col, value in enumerate(classes):
        members = view.parts[value]
        height = len(members) - 1
        for row, node in enumerate(members):
            pos[node] = (col * 2.6, height / 2.0 - row)
    return pos, len(classes)


def _wrap_value(value, width=6):
    text = str(value).replace("_", " ").replace("-", " ")
    words = text.split()
    lines, current = [], ""
    for word in words:
        if current and len(current) + 1 + len(word) <= width:
            current = f"{current} {word}"
            continue
        if current:
            lines.append(current)
        while len(word) > width:
            lines.append(word[:width])
            word = word[width:]
        current = word
    if current:
        lines.append(current)
    return lines or [""]


def _node_text(node, value):
    if value is None:
        return node
    return "\n".join([node] + _wrap_value(value))


def _semantic_color(value):
    key = str(value).strip().lower()
    if key in _GOOD_WORDS:
        return _GOOD
    if key in _BAD_WORDS:
        return _BAD
    if key in _NEUTRAL_WORDS:
        return _NEUTRAL
    return None


def _node_color(view, palette, value_colors):
    colors = tuple(palette) if palette is not None else _PALETTE
    if not view.parts:
        return {node: colors[i % len(colors)]
                for i, node in enumerate(view.nodes)}
    classes = sorted(view.parts, key=repr)
    out = {}
    for node in view.nodes:
        value = view.values[node]
        chosen = None
        if value_colors is not None:
            chosen = value_colors.get(value)
            if chosen is None:
                chosen = value_colors.get(str(value))
        if chosen is None:
            chosen = _semantic_color(value)
        if chosen is None:
            chosen = colors[classes.index(value) % len(colors)]
        out[node] = chosen
    return out

def to_figure(obj, cell=None, *, cells=None, labels=None, ax=None,
              figsize=None, palette=None, value_colors=None, node_size=1000,
              fontsize=8.5, edge_labels=True, title=True, style=None):
    """Draw the discrimination graph as a matplotlib Figure.

    `figsize`, `style` are matplotlib's; `dpi` is applied when saving.
    `node_size`, `fontsize`, `edge_labels` and `title` are the diagram's own
    knobs. Defaults are compact; pass `figsize=(w, h)` for anything larger.
    """
    from contextlib import nullcontext

    Figure, FigureCanvasAgg, FancyArrowPatch = _mpl()
    view = obj if isinstance(obj, GraphView) else graph_view(
        obj, cell, cells=cells, labels=labels)
    if not view.nodes:
        raise ValueError("nothing to draw: the version space is empty")
    pos, ncols = _layout(view)

    if style:
        import matplotlib.style as mstyle
        ctx = mstyle.context(style)
    else:
        ctx = nullcontext()
    with ctx:
        if ax is None:
            if figsize is None:
                if view.cell is None:
                    side = max(3.2, 0.45 * len(view.nodes) + 1.8)
                    figsize = (side, side)
                else:
                    tallest = max(len(v) for v in view.parts.values())
                    if ncols == 1:
                        figsize = (3.2, max(2.0, 0.85 * tallest + 1.3))
                    else:
                        longest = max((len(_token(set(d) - {view.cell}))
                                       for _, _, d in view.edges), default=0)
                        pad = max(0.0, (longest - 8) * 0.05)
                        figsize = (max(3.4, 2.0 * (ncols - 1) + 1.6) + pad,
                                   max(2.4, 0.85 * tallest + 1.3))
            fig = Figure(figsize=figsize)
            FigureCanvasAgg(fig)
            ax = fig.add_subplot(111)
        else:
            fig = ax.figure
        ax.set_aspect("equal")
        ax.axis("off")

        shrink = math.sqrt(node_size / math.pi)
        for i, (u, v, diff) in enumerate(view.edges):
            x1, y1 = pos[u]
            x2, y2 = pos[v]
            rad = 0.11 if i % 2 == 0 else -0.11
            ax.add_patch(FancyArrowPatch(
                (x1, y1), (x2, y2), connectionstyle=f"arc3,rad={rad}",
                arrowstyle="-", color="#94a3b8", lw=1.3,
                shrinkA=shrink, shrinkB=shrink, zorder=1))
            if not edge_labels:
                continue
            mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            dx, dy = x2 - x1, y2 - y1
            dist = math.hypot(dx, dy) or 1.0
            px, py = -dy / dist, dx / dist
            extra = set(diff) - ({view.cell} if view.cell is not None else set())
            if extra:
                ax.text(mx + px * rad * dist * 0.6,
                        my + py * rad * dist * 0.6, _token(extra),
                        fontsize=max(6.0, fontsize - 1.8),
                        ha="center", va="center", color="#334155", zorder=3,
                        bbox={"boxstyle": "round,pad=0.16", "fc": "white",
                              "ec": "#e2e8f0", "lw": 0.7})

        colors = _node_color(view, palette, value_colors)
        ax.scatter([pos[n][0] for n in view.nodes],
                   [pos[n][1] for n in view.nodes], s=node_size,
                   c=[colors[n] for n in view.nodes], edgecolors="white",
                   linewidths=1.8, zorder=2)
        for node in view.nodes:
            x, y = pos[node]
            text = _node_text(node, view.values.get(node))
            ax.text(x, y, text, ha="center", va="center", fontsize=fontsize,
                    color="white", fontweight="bold", zorder=4,
                    linespacing=1.1)

        if title:
            ax.set_title(f"{view.title}   ·   |V(Γ)| = {len(view.nodes)}",
                         fontsize=fontsize + 1.5, fontweight="bold", pad=10)
            if view.parts:
                summary = "   ".join(
                    f"{view.cell}={value}: " + " ".join(view.parts[value])
                    for value in sorted(view.parts, key=repr))
                if len(view.parts) == 1:
                    summary += "   ·   permitted"
                ax.text(0.5, 1.0, summary, transform=ax.transAxes,
                        ha="center", va="bottom", fontsize=max(6.0, fontsize - 1.2),
                        color="#475569")

        xs = [p[0] for p in pos.values()]
        ys = [p[1] for p in pos.values()]
        ax.set_xlim(min(xs) - 0.7, max(xs) + 0.7)
        ax.set_ylim(min(ys) - 0.6, max(ys) + 0.6)
        fig.tight_layout()
    return fig


def to_image(obj, cell=None, *, cells=None, labels=None, path=None, dpi=140,
             figsize=None, palette=None, value_colors=None, node_size=1000,
             fontsize=8.5, edge_labels=True, title=True, style=None):
    """`to_figure` plus an optional save. Returns the Figure."""
    fig = to_figure(obj, cell, cells=cells, labels=labels, figsize=figsize,
                    palette=palette, value_colors=value_colors,
                    node_size=node_size, fontsize=fontsize,
                    edge_labels=edge_labels, title=title, style=style)
    if path is not None:
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return fig


def to_png_bytes(obj, cell=None, *, cells=None, labels=None, dpi=140,
                 figsize=None, palette=None, value_colors=None, node_size=1000,
                 fontsize=8.5, edge_labels=True, title=True,
                 style=None) -> bytes:
    """PNG bytes of the graph (or of an already-built Figure)."""
    if hasattr(obj, "savefig"):
        fig = obj
    else:
        fig = to_figure(obj, cell, cells=cells, labels=labels,
                        figsize=figsize, palette=palette,
                        value_colors=value_colors, node_size=node_size,
                        fontsize=fontsize, edge_labels=edge_labels,
                        title=title, style=style)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi, bbox_inches="tight")
    return buffer.getvalue()


def visualize(obj, cell=None, **params):
    """The public component: `visualize(state, cell, **params) -> Figure`."""
    return to_image(obj, cell, **params)


__all__ = ["GraphView", "graph_view", "to_ascii", "to_mermaid", "to_dot",
           "to_figure", "to_image", "to_png_bytes", "visualize"]
