"""Draw bilingual accuracy differences and paired confidence intervals as SVG."""

from math import ceil, floor, isfinite, log10
from xml.sax.saxutils import escape


def _ticks(low, high):
    """Fit a readable scale including zero, even when a control performs better."""
    low, high = min(low, 0), max(high, 0)
    if low == high:
        return [-1, 0, 1]
    step = 10 ** floor(log10((high - low) / 5))
    step *= next(k for k in (1, 2, 5, 10) if 5 * step * k >= high - low)
    return [i * step for i in range(floor(low / step), ceil(high / step) + 1)]


def gain_chart(rows, language):
    """Return a standalone chart for the primary table, optionally with the supplement."""
    if language not in ("zh", "en") or not rows:
        raise ValueError("Expected Fig. 5 summary rows and language 'zh' or 'en'")

    def tr(zh, en):
        return zh if language == "zh" else en

    models = {"resnet18": "ResNet18", "mobilenet_v2": "MobileNetV2", "densenet121": "DenseNet121"}
    controls = {
        "area_averaged": tr("离线平均", "Offline mean"),
        "online_average": tr("在线平均", "Online mean"),
        "direct_laplacian": tr("直接 Laplacian", "Direct Laplacian"),
    }
    fields = ("gain_ci95_low_pp", "gain_pp", "gain_ci95_high_pp")
    values = [float(row[key]) for row in rows for key in fields]
    if not all(map(isfinite, values)):
        raise ValueError("Expected finite accuracy differences and intervals")
    ticks = _ticks(min(values), max(values))

    def x(value):
        return round(418 + (value - ticks[0]) * 485 / (ticks[-1] - ticks[0]), 2)

    groups = [
        (False, "#3856b6", tr("面积平均后进行 Laplacian 卷积", "Area averaging followed by Laplacian")),
        (True, "#04766d", tr("同尺寸对照（原图直接卷积）", "Same grid / direct convolution on raw images")),
    ]
    title = tr("OECK 测试准确率差（百分点）", "OECK test accuracy difference (percentage points)")
    desc = tr("OECK 准确率减去对照准确率。点为三次训练的平均差，横线为按类别分层的 95% 配对置信区间。",
              "OECK minus control. Dots show mean differences over three training seeds. "
              "Lines show 95% class-stratified paired bootstrap intervals.")
    parts = [f"<title id=\"title\">{title}</title><desc id=\"desc\">{desc}</desc>",
             '<style>text{font-family:"Segoe UI","Microsoft YaHei","PingFang SC",Arial,sans-serif;'
             'font-variant-numeric:tabular-nums}</style>']

    def text(xpos, ypos, label, size=21, color="#142d45", weight=400, anchor="start"):
        parts.append(f'<text x="{xpos}" y="{ypos}" fill="{color}" text-anchor="{anchor}" '
                     f'font-size="{size}" font-weight="{weight}">{escape(str(label))}</text>')

    def line(x1, y1, x2, y2, width, color):
        parts.append(f'<path d="M{x1} {y1} L{x2} {y2}" fill="none" stroke="{color}" stroke-width="{width}"/>')

    text(28, 44, title, 28, weight=700)
    text(1168, 44, tr("平均差  [95% 置信区间]", "Mean  [95% CI]"), 22, "#455e74", 600, "end")
    top = 65
    for direct, color, heading in groups:
        subset = [r for r in rows if (r["control"] == "direct_laplacian") == direct]
        if not subset:
            continue
        parts.append(f'<rect x="20" y="{top}" width="1160" height="39" rx="6" fill="{color}" fill-opacity=".08"/>')
        text(34, top + 27, heading, 21, color, 600)
        bottom = top + 46 + 46 * len(subset)
        for tick in ticks:
            line(x(tick), top + 40, x(tick), bottom, 1 if tick else 1.7, "#dee6eb" if tick else "#8ba0b2")
        for i, row in enumerate(subset):
            y = top + 66 + 46 * i
            lo, mean, hi = (float(row[key]) for key in fields)
            text(34, y + 7, models[row["backbone"]], weight=600)
            text(211, y + 7, controls[row["control"]], 20, "#455e74")
            line(x(lo), y, x(hi), y, 4, color)
            for end in lo, hi:
                line(x(end), y - 7, x(end), y + 7, 2, color)
            parts.append(f'<circle cx="{x(mean)}" cy="{y}" r="8" stroke="#fff" stroke-width="2" fill="{color}"/>')
            text(1007, y + 7, f"{mean:+.2f}", 22, color, 700, "end")
            text(1164, y + 7, f"[{lo:.2f}, {hi:.2f}]", 19, "#324b62", 400, "end")
        top = bottom + 12
    for tick in ticks:
        text(x(tick), top + 15, f"{tick:g}", 18, "#455e74", 400, "middle")
    height = top + 32
    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="{height}" '
        f'viewBox="0 0 1200 {height}" role="img" aria-labelledby="title desc">',
        f'<rect x="1" y="1" width="1198" height="{height - 2}" rx="18" fill="#fff" stroke="#d8e1eb" stroke-width="2"/>',
        *parts, "</svg>", "",
    ])
