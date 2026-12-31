"""Dependency-free SVG plots: actual vs predicted, and residuals.

SVG is plain text, so plots can be generated anywhere and are never
committed as binary outputs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _scale(values: np.ndarray, low: float, high: float) -> np.ndarray:
    span = float(values.max() - values.min()) or 1.0
    return low + (values - values.min()) / span * (high - low)


def _svg_scatter(x: np.ndarray, y: np.ndarray, title: str,
                 x_label: str, y_label: str, diagonal: bool) -> str:
    width, height, pad = 720, 520, 70
    xs = _scale(x, pad, width - pad)
    ys = height - _scale(y, pad, height - pad)
    points = "\n".join(
        f'<circle cx="{a:.1f}" cy="{b:.1f}" r="3" fill="#2563eb" fill-opacity="0.55"/>'
        for a, b in zip(xs, ys))
    diag = ""
    if diagonal:
        diag = (f'<line x1="{pad}" y1="{height - pad}" x2="{width - pad}" y2="{pad}" '
                'stroke="#dc2626" stroke-dasharray="6 4"/>')
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">
<rect width="100%" height="100%" fill="white"/>
<text x="{width // 2}" y="32" text-anchor="middle" font-family="sans-serif" font-size="18">{title}</text>
<line x1="{pad}" y1="{height - pad}" x2="{width - pad}" y2="{height - pad}" stroke="#333"/>
<line x1="{pad}" y1="{pad}" x2="{pad}" y2="{height - pad}" stroke="#333"/>
{diag}
{points}
<text x="{width // 2}" y="{height - 18}" text-anchor="middle" font-family="sans-serif">{x_label}</text>
<text x="20" y="{height // 2}" text-anchor="middle" font-family="sans-serif" transform="rotate(-90 20 {height // 2})">{y_label}</text>
<text x="{pad}" y="{height - pad + 22}" font-family="sans-serif" font-size="12">{x.min():,.0f}</text>
<text x="{width - pad - 60}" y="{height - pad + 22}" font-family="sans-serif" font-size="12">{x.max():,.0f}</text>
</svg>
"""


def actual_vs_predicted_svg(y_true, y_pred, title: str = "Held-out actual vs predicted rent") -> str:
    """Scatter of held-out truth against prediction, with the ideal diagonal."""
    true = np.asarray(y_true, dtype=float).ravel()
    pred = np.asarray(y_pred, dtype=float).ravel()
    if true.size == 0 or true.shape != pred.shape:
        raise ValueError("y_true and y_pred must be non-empty and the same length")
    return _svg_scatter(true, pred, title, "Actual monthly rent (PKR)",
                        "Predicted monthly rent (PKR)", diagonal=True)


def residuals_svg(y_true, y_pred, title: str = "Held-out residuals") -> str:
    """Scatter of prediction against residual (actual minus predicted)."""
    true = np.asarray(y_true, dtype=float).ravel()
    pred = np.asarray(y_pred, dtype=float).ravel()
    if true.size == 0 or true.shape != pred.shape:
        raise ValueError("y_true and y_pred must be non-empty and the same length")
    return _svg_scatter(pred, true - pred, title, "Predicted monthly rent (PKR)",
                        "Residual (PKR)", diagonal=False)


def write_plot(svg_text: str, path: str | Path) -> Path:
    """Write an SVG plot to disk, creating parent folders as needed."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(svg_text, encoding="utf-8")
    return target
