"""Plotly styling shared by every chart: one palette, thin marks, recessive chrome, one y-axis."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

# Categorical slots, fixed order (validated: adjacent CVD dE >= 11.8, normal-vision >= 20.5).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
STATUS = {"good": "#0aac23", "warning": "#fbb315", "serious": "#f18a59", "critical": "#dc3c3d"}
STATUS_ICON = {"PASS": "✅", "WARN": "⚠️", "FAIL": "⛔"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
RECESSION_FILL = "rgba(25,25,25,0.07)"
SEQ_BLUE = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DIVERGING = [[0.0, "#1757ac"], [0.25, "#84b9f3"], [0.5, "#efefef"], [0.75, "#f08a8a"], [1.0, "#b52a2b"]]
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'


def base_layout(fig: go.Figure, title: str | None = None, y_title: str | None = None,
                height: int = 360, legend: bool = True) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=INK), x=0, xanchor="left") if title else None,
        font=dict(family=FONT, size=12, color=INK2),
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        height=height, margin=dict(l=64, r=16, t=72 if title else 24, b=48),
        hovermode="x unified",
        hoverlabel=dict(bgcolor="#ffffff", font=dict(family=FONT, color=INK)),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(color=INK2)),
        colorway=SERIES,
    )
    fig.update_xaxes(showgrid=False, linecolor=AXIS, ticks="outside", tickcolor=AXIS, automargin=True)
    fig.update_yaxes(automargin=True, gridcolor=GRID, zeroline=True, zerolinecolor=AXIS, zerolinewidth=1,
                     title=dict(text=y_title, font=dict(color=INK2)) if y_title else None)
    return fig


def line_chart(df: pd.DataFrame, title: str | None = None, y_title: str | None = None,
               colors: dict[str, str] | None = None, recessions: pd.Series | None = None,
               height: int = 360, hover_fmt: str = ".2f") -> go.Figure:
    """One line per column. Colours follow the column name (pass ``colors`` to pin them)."""
    fig = go.Figure()
    for i, col in enumerate(df.columns):
        s = df[col]
        s = s.loc[s.first_valid_index():s.last_valid_index()]  # keep interior gaps as gaps
        fig.add_trace(go.Scatter(
            x=s.index, y=s.values, name=col, mode="lines",
            line=dict(width=2, color=(colors or {}).get(col, SERIES[i % len(SERIES)])),
            hovertemplate=f"%{{y:{hover_fmt}}}",
        ))
    if recessions is not None:
        add_recessions(fig, recessions, df.dropna(how="all").index.min())
    return base_layout(fig, title, y_title, height, legend=len(df.columns) > 1)


def add_recessions(fig: go.Figure, usrec: pd.Series, start=None) -> None:
    """Shade NBER recession periods (neutral grey, not a status colour)."""
    r = usrec.dropna()
    if start is not None:
        r = r[r.index >= start]
    in_rec, begin = False, None
    for d, v in r.items():
        if v == 1 and not in_rec:
            in_rec, begin = True, d
        elif v == 0 and in_rec:
            fig.add_vrect(x0=begin, x1=d, fillcolor=RECESSION_FILL, line_width=0, layer="below")
            in_rec = False
    if in_rec:
        fig.add_vrect(x0=begin, x1=r.index[-1], fillcolor=RECESSION_FILL, line_width=0, layer="below")


def matrix_heatmap(m: pd.DataFrame, title: str, height: int = 380, fmt: str = ".2%",
                   zmax: float | None = None, diverging: bool = False) -> go.Figure:
    z = m.to_numpy()
    text = [["–" if pd.isna(v) else format(v, fmt) for v in row] for row in z]
    fig = go.Figure(go.Heatmap(
        z=z, x=[str(c) for c in m.columns], y=[str(i) for i in m.index], text=text, texttemplate="%{text}",
        colorscale=DIVERGING if diverging else [[i / (len(SEQ_BLUE) - 1), c] for i, c in enumerate(SEQ_BLUE)],
        zmin=-zmax if (diverging and zmax) else 0 if not diverging else None, zmax=zmax,
        zmid=0 if diverging else None,
        xgap=2, ygap=2, hovertemplate="%{y} → %{x}: %{text}<extra></extra>",
        colorbar=dict(thickness=10, outlinewidth=0, tickformat=fmt.replace("2", "0") if "%" in fmt else None),
    ))
    base_layout(fig, title, None, height, legend=False)
    fig.update_layout(hovermode="closest")
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)", zeroline=False)
    fig.update_xaxes(side="top", linecolor="rgba(0,0,0,0)", ticks="", type="category")
    fig.update_yaxes(type="category")
    return fig


def bar_chart(s: pd.Series, title: str | None = None, y_title: str | None = None,
              color: str = SERIES[0], height: int = 320, fmt: str = ",.1f",
              horizontal: bool = False) -> go.Figure:
    kw = dict(x=s.values, y=s.index, orientation="h") if horizontal else dict(x=s.index, y=s.values)
    fig = go.Figure(go.Bar(**kw, marker=dict(color=color, line=dict(width=0)),
                           hovertemplate=f"%{{{'x' if horizontal else 'y'}:{fmt}}}<extra>%{{{'y' if horizontal else 'x'}}}</extra>"))
    base_layout(fig, title, y_title, height, legend=False)
    fig.update_layout(hovermode="closest", bargap=0.35)
    return fig


def small_multiples(panels: dict[str, pd.Series], cols: int = 4, shared_y: bool = True,
                    ref_lines: list[tuple[float, str]] | None = None, projection_from: int | None = None,
                    row_height: int = 170, hover_fmt: str = ".1f", title: str | None = None,
                    y_title: str | None = None) -> go.Figure:
    """One small chart per entity, one colour, so 13 countries never need 13 hues.

    ``projection_from``: x values >= this are drawn dashed (IMF projections), the conventional
    reading of a dashed line. ``ref_lines``: (y, label) neutral horizontal references.
    """
    from plotly.subplots import make_subplots

    names = list(panels)
    traces, lines = [], []      # added in one go: per-subplot add_trace/add_hline calls are slow
    rows = -(-len(names) // cols)
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=names, shared_yaxes="all" if shared_y else False,
                        shared_xaxes="all", horizontal_spacing=0.04, vertical_spacing=0.42 / max(rows, 1))
    for k, name in enumerate(names):
        r, c = k // cols + 1, k % cols + 1
        s = panels[name].dropna()
        if s.empty:
            continue
        parts = [(s, "solid")]
        if projection_from is not None:
            hist = s[s.index < projection_from]
            proj = s[s.index >= projection_from - 1] if len(hist) else s
            parts = [(hist, "solid"), (proj, "dash")]
        for part, dash in parts:
            if part.empty:
                continue
            traces.append((go.Scatter(x=part.index, y=part.values, mode="lines", showlegend=False, name=name,
                                      line=dict(width=2, color=SERIES[0], dash=dash),
                                      hovertemplate=f"%{{x}}: %{{y:{hover_fmt}}}<extra>{name}</extra>"), r, c))
        n = "" if k == 0 else k + 1     # plotly numbers subplot axes row by row
        for y, label in ref_lines or []:
            lines.append(dict(type="line", x0=0, x1=1, xref=f"x{n} domain", y0=y, y1=y, yref=f"y{n}",
                              line=dict(color=AXIS, width=1)))
    if traces:
        ts, rs, cs = zip(*traces)
        fig.add_traces(list(ts), rows=list(rs), cols=list(cs))
    fig.update_layout(shapes=lines)
    base_layout(fig, title, None, row_height * rows + (60 if title else 30), legend=False)
    fig.update_layout(hovermode="closest", margin=dict(l=48, r=16, t=80 if title else 40, b=32))
    fig.update_annotations(font=dict(size=12, color=INK))
    if y_title:
        fig.update_yaxes(title=dict(text=y_title, font=dict(color=INK2, size=11)), col=1)
    return fig


def stacked_bars(df: pd.DataFrame, title: str | None = None, x_title: str | None = None,
                 height: int = 420, fmt: str = ".1f") -> go.Figure:
    """Horizontal stacked bars, one categorical slot per column (<= 8), 2px surface gaps."""
    fig = go.Figure()
    for i, col in enumerate(df.columns[:8]):
        fig.add_trace(go.Bar(y=df.index, x=df[col], name=col, orientation="h",
                             marker=dict(color=SERIES[i], line=dict(color="#ffffff", width=2)),
                             hovertemplate=f"{col}: %{{x:{fmt}}}<extra>%{{y}}</extra>"))
    base_layout(fig, title, None, height)
    fig.update_layout(barmode="stack", bargap=0.3, hovermode="closest", legend=dict(traceorder="normal"))
    if x_title:
        fig.update_xaxes(title=dict(text=x_title, font=dict(color=INK2)))
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)")
    fig.update_xaxes(showgrid=True, gridcolor=GRID)
    return fig
