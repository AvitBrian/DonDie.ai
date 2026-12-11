"""SVG strings for the web pages (inlined) and the README; no JavaScript or charting library."""

from __future__ import annotations

from dataclasses import dataclass
from html import escape

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

SERIES = ("#6aa6f0", "#f4924c", "#3fd0b0")
TEXT = "#eef1e9"
MUTED = "#a3b2a9"
GRID = "#3d514a"
SURFACE = "#1f2d28"
FONT = "Mona Sans, -apple-system, BlinkMacSystemFont, Segoe UI, Noto Sans, Helvetica, Arial, sans-serif"


@dataclass
class Series:
    label: str
    y_true: np.ndarray
    proba: np.ndarray
    threshold: float | None = None  # marks the operating point on the ROC curve


def _svg(width: int, height: int, body: str, title: str) -> str:
    """Wrap chart elements in an accessible, responsive <svg> with a background."""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{escape(title)}" '
        f'style="max-width:100%;height:auto;font-family:{FONT};font-size:12px">'
        f'<title>{escape(title)}</title><rect width="{width}" height="{height}" fill="{SURFACE}"/>'
        f"{body}</svg>"
    )


def _legend(items: list[tuple[str, str]], x: float, y: float) -> str:
    """A row of colour swatches with labels, starting at (x, y)."""
    parts = []
    cursor = x
    for label, color in items:
        parts.append(f'<rect x="{cursor:.1f}" y="{y - 9:.1f}" width="10" height="10" rx="2" fill="{color}"/>'
                     f'<text x="{cursor + 15:.1f}" y="{y:.1f}" fill="{TEXT}">{escape(label)}</text>')
        # Swatch, label at roughly 7px per character, then a gap before the next item.
        cursor += 15 + 7 * len(label) + 24
    return "".join(parts)


def _operating_point(y_true, proba, threshold: float) -> tuple[float, float]:
    """(false positive rate, true positive rate) when flagging at `threshold`."""
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba).ravel()
    false_positive_rate = float((proba[y_true == 0] >= threshold).mean())
    true_positive_rate = float((proba[y_true == 1] >= threshold).mean())
    return false_positive_rate, true_positive_rate


def roc_chart(series: list[Series], title: str = "ROC curve") -> str:
    """ROC curves with a hover tip at every threshold and a dot at each series' cut-off."""
    w, h = 440, 380
    left, right, top, bottom = 52, 16, 40, 48
    pw = w - left - right
    ph = h - top - bottom

    def sx(rate: float) -> float:
        return left + rate * pw

    def sy(rate: float) -> float:
        return top + (1 - rate) * ph

    body = []
    for t in (0, 0.25, 0.5, 0.75, 1):
        body.append(f'<line x1="{sx(t):.1f}" y1="{top}" x2="{sx(t):.1f}" y2="{top + ph}" stroke="{GRID}" stroke-width="1"/>'
                    f'<line x1="{left}" y1="{sy(t):.1f}" x2="{left + pw}" y2="{sy(t):.1f}" stroke="{GRID}" stroke-width="1"/>'
                    f'<text x="{sx(t):.1f}" y="{top + ph + 16}" fill="{MUTED}" text-anchor="middle">{t:.0%}</text>'
                    f'<text x="{left - 8}" y="{sy(t) + 4:.1f}" fill="{MUTED}" text-anchor="end">{t:.0%}</text>')
    body.append(f'<line x1="{sx(0)}" y1="{sy(0)}" x2="{sx(1)}" y2="{sy(1)}" stroke="{MUTED}" stroke-width="1" stroke-dasharray="4 4"/>'
                f'<text x="{sx(0.62):.1f}" y="{sy(0.55):.1f}" fill="{MUTED}" transform="rotate(-40 {sx(0.62):.1f} {sy(0.55):.1f})">chance</text>')
    body.append(f'<text x="{left + pw / 2}" y="{h - 8}" fill="{MUTED}" text-anchor="middle">False positive rate (survivors flagged)</text>'
                f'<text transform="translate(14 {top + ph / 2}) rotate(-90)" fill="{MUTED}" text-anchor="middle">True positive rate (deaths caught)</text>')

    legend = []
    for i, s in enumerate(series):
        color = SERIES[i]
        fpr, tpr, thresholds = roc_curve(s.y_true, s.proba)
        auc = roc_auc_score(s.y_true, s.proba)
        points = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(fpr, tpr))
        body.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round"/>')
        for x, y, t in list(zip(fpr, tpr, thresholds))[1:]:
            tip = f"{s.label}: threshold {min(t, 1):.2f}, catches {y:.0%} of deaths, flags {x:.0%} of survivors"
            body.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="7" fill="transparent"><title>{escape(tip)}</title></circle>')
        if s.threshold is not None:
            op_x, op_y = _operating_point(s.y_true, s.proba, s.threshold)
            tip = f"{s.label} at its {s.threshold:.0%} cut-off: catches {op_y:.0%} of deaths, flags {op_x:.0%} of survivors"
            body.append(f'<circle cx="{sx(op_x):.1f}" cy="{sy(op_y):.1f}" r="5" fill="{color}" stroke="{SURFACE}" stroke-width="2"><title>{escape(tip)}</title></circle>')
        legend.append((f"{s.label} (AUC {auc:.2f})", color))
    body.append(_legend(legend, left, 20))
    return _svg(w, h, "".join(body), title)


def distribution_chart(y_true, proba, title: str = "Predicted risk by outcome", bins: int = 10,
                       threshold: float | None = None) -> str:
    """Grouped bars: how many survivors and how many deaths fall in each predicted-risk band."""
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba).ravel()
    edges = np.linspace(0, 1, bins + 1)
    survived, _ = np.histogram(proba[y_true == 0], edges)
    died, _ = np.histogram(proba[y_true == 1], edges)
    # About four gridlines, at whole-number counts.
    top_count = max(1, int(max(survived.max(), died.max())))
    step = max(1, int(np.ceil(top_count / 4)))
    y_max = step * int(np.ceil(top_count / step))

    w, h = 440, 380
    left, right, top, bottom = 44, 12, 40, 48
    pw = w - left - right
    ph = h - top - bottom
    group = pw / bins
    bar = (group - 10) / 2

    def sy(count: float) -> float:
        return top + (1 - count / y_max) * ph

    body = []
    for v in range(0, y_max + 1, step):
        body.append(f'<line x1="{left}" y1="{sy(v):.1f}" x2="{left + pw}" y2="{sy(v):.1f}" stroke="{GRID}" stroke-width="1"/>'
                    f'<text x="{left - 8}" y="{sy(v) + 4:.1f}" fill="{MUTED}" text-anchor="end">{v}</text>')
    for i in range(bins):
        gx = left + i * group + 4
        for j, (counts, label) in enumerate(((survived, "Survived"), (died, "Died"))):
            n = int(counts[i])
            x = gx + j * (bar + 2)
            y0 = sy(0)
            if n:
                y1 = sy(n)
                # Bar with rounded top corners; short bars get a smaller radius.
                r = min(4, bar / 2, y0 - y1)
                path = (f"M{x:.1f},{y0:.1f} V{y1 + r:.1f} Q{x:.1f},{y1:.1f} {x + r:.1f},{y1:.1f} "
                        f"H{x + bar - r:.1f} Q{x + bar:.1f},{y1:.1f} {x + bar:.1f},{y1 + r:.1f} V{y0:.1f} Z")
                patients = "patient" if n == 1 else "patients"
                tip = f"{label}: {n} {patients} with predicted risk {edges[i]:.0%}–{edges[i + 1]:.0%}"
                body.append(f'<path d="{path}" fill="{SERIES[j]}"><title>{escape(tip)}</title></path>')
        # Label every other band so the axis labels do not overlap.
        if i % 2 == 0:
            body.append(f'<text x="{left + i * group:.1f}" y="{top + ph + 16}" fill="{MUTED}" text-anchor="middle">{edges[i]:.0%}</text>')
    body.append(f'<text x="{left + pw}" y="{top + ph + 16}" fill="{MUTED}" text-anchor="end">100%</text>'
                f'<line x1="{left}" y1="{sy(0):.1f}" x2="{left + pw}" y2="{sy(0):.1f}" stroke="{MUTED}" stroke-width="1"/>'
                f'<text x="{left + pw / 2}" y="{h - 8}" fill="{MUTED}" text-anchor="middle">Predicted risk</text>')
    if threshold is not None:
        tx = left + threshold * pw
        body.append(f'<line x1="{tx:.1f}" y1="{top - 6}" x2="{tx:.1f}" y2="{top + ph}" stroke="{TEXT}" stroke-width="1.5" stroke-dasharray="4 3"/>'
                    f'<text x="{tx + 4:.1f}" y="{top + 4}" fill="{TEXT}">cut-off {threshold:.0%}</text>')
    body.append(_legend([("Survived", SERIES[0]), ("Died", SERIES[1])], left, 20))
    return _svg(w, h, "".join(body), title)


def cv_chart(cv: dict, labels: dict[str, str], title: str = "5-fold cross-validation") -> str:
    """Horizontal bars with ± one standard deviation, one bar per model for each metric."""
    metrics = (("roc_auc", "ROC-AUC"), ("recall", "Deaths caught"), ("npv", "Survivors right"),
               ("precision", "Precision"), ("accuracy", "Accuracy"))
    # One colour per model, so at most as many models as there are colours.
    models = [(k, labels.get(k, k)) for k in cv["models"]][: len(SERIES)]
    w = 600
    left, right, top = 120, 56, 40
    bar = 12
    gap = 2
    row = len(models) * (bar + gap) + 16
    h = top + row * len(metrics) + 28
    pw = w - left - right

    def sx(value: float) -> float:
        return left + value * pw

    body = []
    for t in (0, 0.25, 0.5, 0.75, 1):
        body.append(f'<line x1="{sx(t):.1f}" y1="{top - 4}" x2="{sx(t):.1f}" y2="{h - 24}" stroke="{GRID}" stroke-width="1"/>'
                    f'<text x="{sx(t):.1f}" y="{h - 8}" fill="{MUTED}" text-anchor="middle">{t:.2f}</text>')
    for i, (key, name) in enumerate(metrics):
        y = top + i * row
        body.append(f'<text x="{left - 10}" y="{y + (len(models) * (bar + gap)) / 2 + 4:.1f}" fill="{TEXT}" text-anchor="end">{name}</text>')
        for j, (mkey, mname) in enumerate(models):
            m = cv["models"][mkey].get(key)
            if not m:
                continue
            by = y + j * (bar + gap)
            x1 = sx(m["mean"])
            # Bar with rounded right-hand corners.
            r = min(4, bar / 2)
            path = (f"M{left},{by:.1f} H{x1 - r:.1f} Q{x1:.1f},{by:.1f} {x1:.1f},{by + r:.1f} "
                    f"V{by + bar - r:.1f} Q{x1:.1f},{by + bar:.1f} {x1 - r:.1f},{by + bar:.1f} H{left} Z")
            tip = f"{mname}, {name}: {m['mean']:.2f} ± {m['std']:.2f}"
            # Error bar of one standard deviation, kept inside 0..1.
            lo = sx(max(0, m["mean"] - m["std"]))
            hi = sx(min(1, m["mean"] + m["std"]))
            body.append(f'<path d="{path}" fill="{SERIES[j]}"><title>{escape(tip)}</title></path>'
                        f'<line x1="{lo:.1f}" y1="{by + bar / 2:.1f}" x2="{hi:.1f}" y2="{by + bar / 2:.1f}" stroke="{TEXT}" stroke-width="1.5"/>'
                        f'<text x="{hi + 6:.1f}" y="{by + bar - 2:.1f}" fill="{TEXT}" font-size="11">{m["mean"]:.2f}</text>')
    body.append(_legend([(mname, SERIES[j]) for j, (_, mname) in enumerate(models)], left, 20))
    return _svg(w, h, "".join(body), title)
