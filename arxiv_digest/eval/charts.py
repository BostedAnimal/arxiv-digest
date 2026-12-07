"""Dependency-free SVG line charts for the HTML reports.

Follows the house data-viz rules: categorical slots in fixed order, 2px lines, 8px markers,
recessive grid, legend for >= 2 series plus direct end labels (text in ink colours, not series
colours), an optional dashed reference line, a hover crosshair + tooltip, and a table view.
Colours are CSS variables defined in REPORT_CSS (light + dark, validated reference palette).
"""

from __future__ import annotations

import html
import json
import math

REPORT_CSS = """
:root {
  color-scheme: light;
  --surface: #fcfcfb; --page: #f4f4f1; --ink: #0b0b0b; --ink-2: #52514e; --ink-3: #8a8983;
  --grid: #e6e5e0; --line: #dcdbd5;
  --series-1: #2a78d6; --series-2: #eb6834; --series-3: #1baf7a; --series-4: #eda100; --series-5: #e87ba4;
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) {
    color-scheme: dark;
    --surface: #1a1a19; --page: #121211; --ink: #f0efec; --ink-2: #c3c2b7; --ink-3: #8f8e86;
    --grid: #2c2c2a; --line: #383835;
    --series-1: #3987e5; --series-2: #d95926; --series-3: #199e70; --series-4: #c98500; --series-5: #d55181;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --surface: #1a1a19; --page: #121211; --ink: #f0efec; --ink-2: #c3c2b7; --ink-3: #8f8e86;
  --grid: #2c2c2a; --line: #383835;
  --series-1: #3987e5; --series-2: #d95926; --series-3: #199e70; --series-4: #c98500; --series-5: #d55181;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--ink);
       font: 16px/1.55 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
main { max-width: 920px; margin: 0 auto; padding: 28px 16px 80px; }
h1 { font-size: 26px; margin: 0 0 4px; }
h2 { font-size: 19px; margin: 36px 0 6px; }
p { margin: 6px 0 10px; }
.lede { color: var(--ink-2); }
.muted { color: var(--ink-3); }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin: 18px 0; }
.tile { background: var(--surface); border: 1px solid var(--line); border-radius: 10px; padding: 12px 14px; }
.tile .v { font-size: 26px; font-weight: 650; font-variant-numeric: tabular-nums; }
.tile .l { color: var(--ink-2); font-size: 13px; }
.tile .s { color: var(--ink-3); font-size: 12px; }
.chart { position: relative; background: var(--surface); border: 1px solid var(--line); border-radius: 10px;
         padding: 14px 14px 8px; margin: 12px 0; }
.chart h3 { font-size: 15px; margin: 0; }
.chart .sub { color: var(--ink-2); font-size: 13px; margin: 2px 0 6px; }
.legend { display: flex; flex-wrap: wrap; gap: 6px 16px; font-size: 13px; color: var(--ink-2); margin: 4px 0 2px; }
.legend i { display: inline-block; width: 14px; height: 3px; border-radius: 2px; vertical-align: middle; margin-right: 6px; }
.legend i.dash { background: repeating-linear-gradient(90deg, var(--ink-3) 0 4px, transparent 4px 7px) !important; }
svg text { fill: var(--ink-2); font-size: 11px; font-family: inherit; }
svg .axis-title { fill: var(--ink-3); font-size: 11px; }
svg .end-label { fill: var(--ink); font-size: 11.5px; }
.tip { position: absolute; pointer-events: none; background: var(--surface); border: 1px solid var(--line);
       border-radius: 8px; padding: 6px 9px; font-size: 12.5px; box-shadow: 0 4px 14px rgba(0,0,0,.12);
       display: none; white-space: nowrap; z-index: 3; }
.tip b { display: block; margin-bottom: 2px; }
.tip i { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 6px; }
details.tbl { margin: 4px 0 2px; font-size: 13px; }
details.tbl summary { cursor: pointer; color: var(--ink-3); }
table { width: 100%; border-collapse: collapse; font-size: 13px; background: var(--surface); }
th, td { text-align: right; padding: 5px 8px; border-bottom: 1px solid var(--grid); font-variant-numeric: tabular-nums; }
th:first-child, td:first-child { text-align: left; }
th { color: var(--ink-2); font-weight: 600; }
.note { background: var(--surface); border: 1px solid var(--line); border-left: 3px solid var(--ink-3);
        border-radius: 8px; padding: 10px 14px; margin: 12px 0; font-size: 14.5px; }
code { font-size: 13.5px; }
"""

HOVER_JS = """
document.querySelectorAll('.chart[data-chart]').forEach(function (el) {
  var d = JSON.parse(el.querySelector('script[type="application/json"]').textContent);
  var svg = el.querySelector('svg'), tip = el.querySelector('.tip'), cross = svg.querySelector('.cross');
  function fmt(v) { return v === null ? '–' : d.pct ? Math.round(v * 100) + '%' : (+v).toFixed(d.dec); }
  svg.addEventListener('mousemove', function (e) {
    var r = svg.getBoundingClientRect(), sx = (e.clientX - r.left) * d.W / r.width;
    var best = 0, bd = 1e9;
    d.xs.forEach(function (x, i) { var px = d.px[i], dd = Math.abs(px - sx); if (dd < bd) { bd = dd; best = i; } });
    if (sx < d.L - 10 || sx > d.W - d.R + 10) { tip.style.display = 'none'; cross.style.display = 'none'; return; }
    cross.setAttribute('x1', d.px[best]); cross.setAttribute('x2', d.px[best]); cross.style.display = '';
    var rows = d.series.map(function (s) {
      return '<div><i style="background:var(--series-' + s.slot + ')"></i>' + s.name + ': <b style="display:inline">' + fmt(s.ys[best]) + '</b></div>';
    }).join('');
    tip.innerHTML = '<b>' + d.xlabel + ' ' + d.xs[best] + '</b>' + rows;
    tip.style.display = 'block';
    var left = d.px[best] * r.width / d.W + 14, cw = el.clientWidth;
    if (left + tip.offsetWidth > cw - 8) left = d.px[best] * r.width / d.W - tip.offsetWidth - 14;
    tip.style.left = left + 'px'; tip.style.top = '54px';
  });
  svg.addEventListener('mouseleave', function () { tip.style.display = 'none'; cross.style.display = 'none'; });
});
"""


def _nice_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    if hi <= lo:
        hi = lo + 1
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = min((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw), default=raw)
    start = math.ceil(lo / step) * step
    ticks, t = [], start
    while t <= hi + 1e-9:
        ticks.append(round(t, 10))
        t += step
    return ticks


def _ok(v) -> bool:
    return v is not None and not (isinstance(v, float) and math.isnan(v))


def line_chart(chart_id: str, title: str, subtitle: str, x_label: str, y_label: str, series: list[dict],
               y_range: tuple[float, float] | None = None, pct: bool = False, decimals: int = 2,
               ref: tuple[float, str] | None = None, x_is_index: bool = True) -> str:
    """series: [{name, slot (1..5), points: [(x, y) or (x, y, lo, hi)], band: bool}]."""
    W, H, L, R, T, B = 760, 300, 52, 170, 14, 42
    xs = sorted({p[0] for s in series for p in s["points"]})
    ys = [v for s in series for p in s["points"] for v in (p[1:4] if s.get("band") else p[1:2]) if _ok(v)]
    if ref and _ok(ref[0]):
        ys.append(ref[0])
    lo, hi = y_range if y_range else (min(ys, default=0), max(ys, default=1))
    if not y_range:
        pad = (hi - lo) * 0.08 or 0.1
        lo, hi = lo - pad, hi + pad
    x0, x1 = (min(xs), max(xs)) if xs else (0, 1)
    if x1 == x0:
        x1 = x0 + 1

    def px(x):
        return L + (x - x0) / (x1 - x0) * (W - L - R)

    def py(y):
        return T + (1 - (y - lo) / (hi - lo)) * (H - T - B)

    fmt = (lambda v: f"{round(v * 100)}%") if pct else (lambda v: f"{v:.{decimals}f}")
    parts = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="{html.escape(title)}">']
    for t in _nice_ticks(lo, hi):
        parts.append(f'<line x1="{L}" x2="{W - R}" y1="{py(t):.1f}" y2="{py(t):.1f}" stroke="var(--grid)" stroke-width="1"/>')
        parts.append(f'<text x="{L - 8}" y="{py(t) + 4:.1f}" text-anchor="end">{fmt(t)}</text>')
    step = max(1, math.ceil(len(xs) / 12))
    for i, x in enumerate(xs):
        if i % step == 0 or i == len(xs) - 1:
            parts.append(f'<text x="{px(x):.1f}" y="{H - B + 16}" text-anchor="middle">{x:g}</text>')
    parts.append(f'<line x1="{L}" x2="{W - R}" y1="{H - B}" y2="{H - B}" stroke="var(--line)"/>')
    parts.append(f'<text class="axis-title" x="{(L + W - R) / 2}" y="{H - 6}" text-anchor="middle">{html.escape(x_label)}</text>')
    parts.append(f'<text class="axis-title" x="12" y="{(T + H - B) / 2}" text-anchor="middle" '
                 f'transform="rotate(-90 12 {(T + H - B) / 2})">{html.escape(y_label)}</text>')
    end_labels = []
    if ref and _ok(ref[0]):
        parts.append(f'<line x1="{L}" x2="{W - R}" y1="{py(ref[0]):.1f}" y2="{py(ref[0]):.1f}" stroke="var(--ink-3)" '
                     f'stroke-width="1.5" stroke-dasharray="5 4"/>')
        end_labels.append([py(ref[0]), ref[1]])
    for s in series:
        pts = [p for p in s["points"] if _ok(p[1])]
        color = f"var(--series-{s['slot']})"
        if s.get("band"):
            bp = [p for p in pts if len(p) >= 4 and _ok(p[2]) and _ok(p[3])]
            if len(bp) >= 2:
                poly = " ".join(f"{px(p[0]):.1f},{py(p[3]):.1f}" for p in bp) + " " + \
                       " ".join(f"{px(p[0]):.1f},{py(p[2]):.1f}" for p in reversed(bp))
                parts.append(f'<polygon points="{poly}" fill="{color}" opacity="0.14"/>')
        if len(pts) >= 2:
            d = " ".join(f"{'M' if i == 0 else 'L'}{px(p[0]):.1f},{py(p[1]):.1f}" for i, p in enumerate(pts))
            parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round"/>')
        for p in pts:
            parts.append(f'<circle cx="{px(p[0]):.1f}" cy="{py(p[1]):.1f}" r="4" fill="{color}" '
                         f'stroke="var(--surface)" stroke-width="2"/>')
        if pts and len(series) <= 4:
            end_labels.append([py(pts[-1][1]), s["name"]])
    # Direct end labels, nudged apart so they never collide.
    end_labels.sort(key=lambda t: t[0])
    for i in range(1, len(end_labels)):
        end_labels[i][0] = max(end_labels[i][0], end_labels[i - 1][0] + 14)
    for y, name in end_labels:
        parts.append(f'<text class="end-label" x="{W - R + 8}" y="{y + 4:.1f}">{html.escape(_short(name))}</text>')
    parts.append(f'<line class="cross" x1="0" x2="0" y1="{T}" y2="{H - B}" stroke="var(--ink-3)" stroke-width="1" style="display:none"/>')
    parts.append("</svg>")

    legend = "".join(f'<span><i style="background:var(--series-{s["slot"]})"></i>{html.escape(s["name"])}</span>' for s in series)
    if ref and _ok(ref[0]):
        legend += f'<span><i class="dash"></i>{html.escape(ref[1])}</span>'
    data = {"W": W, "L": L, "R": R, "xs": xs, "px": [px(x) for x in xs], "pct": pct, "dec": decimals,
            "xlabel": x_label, "series": [{"name": s["name"], "slot": s["slot"],
                                           "ys": [next((p[1] for p in s["points"] if p[0] == x and _ok(p[1])), None)
                                                  for x in xs]} for s in series]}
    head = "".join(f"<th>{html.escape(s['name'])}</th>" for s in series)
    rows = "".join(
        f"<tr><td>{x:g}</td>" + "".join(
            f"<td>{fmt(v) if _ok(v) else '–'}</td>" for v in (row for row in [s_["ys"][i] for s_ in data["series"]])) + "</tr>"
        for i, x in enumerate(xs))
    return (f'<figure class="chart" data-chart="{chart_id}"><h3>{html.escape(title)}</h3>'
            f'<div class="sub">{subtitle}</div><div class="legend">{legend}</div>{"".join(parts)}'
            f'<div class="tip"></div><details class="tbl"><summary>Table view</summary><table><tr><th>{html.escape(x_label)}</th>{head}</tr>{rows}</table></details>'
            f'<script type="application/json">{json.dumps(data)}</script></figure>')


def _short(name: str, n: int = 24) -> str:
    return name if len(name) <= n else name[: n - 1] + "…"


def page(title: str, body: str, description: str = "") -> str:
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<meta name="description" content="{html.escape(description)}"><title>{html.escape(title)}</title>'
            f'<style>{REPORT_CSS}</style></head><body><main>{body}</main><script>{HOVER_JS}</script></body></html>')
