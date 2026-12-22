"""Turn a training run into an animated SVG card for a GitHub profile.

    python card.py run.json card.svg --name david-gpt

Every character on the card was written by the model. Its colour is the
probability the model gave that character: dim means guessing, bright means sure.
"""

import argparse
import json
import re
from html import escape

W, H = 846, 404
LINES, COLUMNS = 9, 68
CHAR, LEADING, LEFT, TOP = 7.55, 24, 28, 112
PLOT = (606, 158, 212, 150)  # x, y, width, height
SHADES = ["#5b4d38", "#8a6c3c", "#c08f3f", "#f5b041", "#ffe0a3"]
LIMITS = [0.12, 0.35, 0.65, 0.92]
FLASH, FINAL = 1.9, 11.0  # seconds on screen for each early stage, and for the last


def to_lines(attempt):
    lines = [[]]
    for char, p in attempt:
        if char == "\n":
            lines.append([])
        elif len(lines[-1]) < COLUMNS:
            lines[-1].append((char, p))
    return [line for line in lines if any(c != " " for c, _ in line)][:LINES]


def looks_like_code(attempt):
    """Prefer full, varied samples that fit the card. This only picks between samples; it never edits one."""
    text = "\n".join("".join(c for c, _ in line) for line in to_lines(attempt))
    cut = sum(len(line) > COLUMNS for line in "".join(c for c, _ in attempt).split("\n")[:LINES])
    words = re.findall(r"[A-Za-z]{3,}", text)
    symbols = len(re.findall(r"[(){}\[\]<>=;:.]", text))
    return min(text.count("\n"), 8) * 12 + symbols + 40 * len(set(words)) / (len(words) + 1) - abs(symbols * 3 - len(words) * 2) - 15 * cut


def shade(p):
    return sum(p >= limit for limit in LIMITS)


def text_line(line, y):
    first = next(i for i, (c, _) in enumerate(line) if c != " ")
    spans, run, tone = [], "", None
    for char, p in line[first:]:
        now = tone if char == " " and tone is not None else shade(p)
        if now != tone and run:
            spans.append((tone, run))
            run = ""
        tone, run = now, run + ("\u00a0" if char == " " else char)
    spans.append((tone, run))
    body = "".join(f'<tspan class="s{t}">{escape(r)}</tspan>' for t, r in spans)
    return f'<text x="{LEFT + first * CHAR:.1f}" y="{y}">{body}</text>'


def curve_points(run):
    """Loss against training time, smoothed. The square root stretches out the fast early drop."""
    curve, px, py, pw, ph = run["curve"], *PLOT
    top, low, smooth, points = curve[0], min(curve) * 0.9, curve[0], []
    for i, value in enumerate(curve):
        smooth = 0.94 * smooth + 0.06 * value if i else value
        if i % max(1, len(curve) // 160) == 0 or i == len(curve) - 1:
            points.append((px + pw * (i / (len(curve) - 1)) ** 0.5, py + ph * (1 - (smooth - low) / (top - low))))
    return points


def build(run, name):
    stages = run["stages"]
    total = FLASH * (len(stages) - 1) + FINAL
    px, py, pw, ph = PLOT
    css, groups, reveal = [], [], []
    for n, stage in enumerate(stages):
        start = n * FLASH
        end = total if n == len(stages) - 1 else start + FLASH
        a, b = 100 * start / total, 100 * end / total
        last = n == len(stages) - 1
        before = f"0%,{a - 0.01:.2f}%{{opacity:0}}" if n else ""
        after = "" if last else f"{b:.2f}%,100%{{opacity:0}}"
        css.append(f"@keyframes g{n}{{{before}{a:.2f}%,{b - 0.01:.2f}%{{opacity:1}}{after}}}.g{n}{{animation:g{n} {total}s step-end infinite}}")
        lines = to_lines(max(stage["tries"], key=looks_like_code if last else lambda s: sum(map(len, to_lines(s)))))
        body = []
        for i, line in enumerate(lines):
            y = TOP + i * LEADING
            if last:
                css.append(
                    f"@keyframes t{i}{{0%,{a + i * 3.1:.2f}%{{transform:translateX(0)}}{a + (i + 1) * 3.1:.2f}%,100%{{transform:translateX({COLUMNS * CHAR + 10:.0f}px)}}}}"
                    f".t{i}{{animation:t{i} {total}s linear infinite}}"
                )
                cover = f'<rect class="t{i}" x="{LEFT - 4}" y="{y - 17}" width="{COLUMNS * CHAR + 12:.0f}" height="{LEADING}" fill="#12100c"/>'
                body.append(f'<g clip-path="url(#code)">{text_line(line, y)}{cover}</g>')
            else:
                body.append(text_line(line, y))
        minutes, seconds = divmod(stage["seconds"], 60)
        readout = (
            f'<text class="big" x="{px}" y="112">{stage["step"]:,}</text><text class="dim" x="{px}" y="132">training steps</text>'
            f'<text class="mid" x="{px + pw}" y="112" text-anchor="end">{minutes}:{seconds:02d}</text><text class="dim" x="{px + pw}" y="132" text-anchor="end">elapsed</text>'
        )
        groups.append(f'<g class="g{n}{" last" if last else ""}">{"".join(body)}{readout}</g>')
        progress = 1.05 if last else (stage["step"] / max(1, run["steps"])) ** 0.5
        reveal.append(f"{a:.2f}%{{transform:translateX({pw * progress:.1f}px)}}")
    points = curve_points(run)
    path = "M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in points)
    css.append(f"@keyframes r{{{''.join(reveal)}100%{{transform:translateX({pw * 1.05:.1f}px)}}}}.r{{animation:r {total}s linear infinite}}")
    legend = "".join(f'<rect x="{px + i * 16}" y="344" width="12" height="6" rx="1" fill="{c}"/>' for i, c in enumerate(SHADES))
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-label="{escape(name)}: a tiny language model learning to write code">
<style>
text{{font:13px ui-monospace,SFMono-Regular,Menlo,Consolas,'Liberation Mono',monospace}}
.ui,.dim,.name{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif}}
.name{{font-size:21px;font-weight:700;fill:#fff3dc}}.dim{{font-size:12px;fill:#968a76}}
.big{{font-size:27px;font-weight:700;fill:#f5b041}}.mid{{font-size:17px;fill:#e9dcc3}}
{"".join(f".s{i}{{fill:{c}}}" for i, c in enumerate(SHADES))}
{"".join(css)}
@media (prefers-reduced-motion:reduce){{*{{animation:none!important}}g[class^=g]:not(.last){{display:none}}rect[class^=t],.r{{display:none}}}}
</style>
<defs><clipPath id="code"><rect x="{LEFT - 4}" y="80" width="{COLUMNS * CHAR + 10:.0f}" height="{LINES * LEADING + 20}"/></clipPath>
<clipPath id="plot"><rect x="{px - 4}" y="{py - 8}" width="{pw + 8}" height="{ph + 16}"/></clipPath>
<linearGradient id="glow" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stop-color="#f5b041" stop-opacity=".28"/><stop offset="1" stop-color="#f5b041" stop-opacity="0"/></linearGradient></defs>
<rect x=".5" y=".5" width="{W - 1}" height="{H - 1}" rx="12" fill="#12100c" stroke="#332c21"/>
<text class="name" x="{LEFT}" y="42">{escape(name)}</text>
<text class="dim" x="{LEFT}" y="63">{run["params"]:,} parameters, trained from scratch on my own code</text>
<path d="M{LEFT} 80H{W - LEFT}" stroke="#2a241a"/>
{"".join(groups)}
<g clip-path="url(#plot)"><path d="{path}L{px + pw} {py + ph}L{px} {py + ph}Z" fill="url(#glow)"/><path d="{path}" fill="none" stroke="#f5b041" stroke-width="2" stroke-linejoin="round"/>
<g class="r"><rect x="{px}" y="{py - 10}" width="{pw + 40}" height="{ph + 20}" fill="#12100c"/><path d="M{px} {py}V{py + ph}" stroke="#ffe0a3" stroke-opacity=".55"/></g></g>
<path d="M{px} {py + ph + .5}H{px + pw}" stroke="#332c21"/><text class="dim" x="{px}" y="{py + ph + 18}">prediction error, falling</text>
{legend}<text class="dim" x="{px + 88}" y="351">guessing to certain</text>
<text class="dim" x="{LEFT}" y="{H - 22}">The model wrote everything after the first word. Best of {len(stages[-1]["tries"])} samples.</text>
</svg>
"""


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("out")
    p.add_argument("--name", default="my-gpt")
    a = p.parse_args()
    open(a.out, "w", encoding="utf-8").write(build(json.load(open(a.run)), a.name))
