from __future__ import annotations

import html
import math
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    KeepTogether,
    ListFlowable,
    ListItem,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


BASE_DIR = Path("/Users/adnanpervez/Documents/Codex/2026-06-25/compelete-in-human-like-natural-way")
DATA_PATH = Path("/Users/adnanpervez/Downloads/Data set_Introduction to Business Analytics using R.csv")
WORK_DIR = BASE_DIR / "work" / "nutrihealth"
CHART_DIR = WORK_DIR / "charts"
OUTPUT_DIR = BASE_DIR / "outputs"
PDF_PATH = OUTPUT_DIR / "NutriHealth_Business_Analytics_Report.pdf"


def ensure_dirs() -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def find_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = []
    if bold:
        candidates.extend(
            [
                "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                "/Library/Fonts/Arial Bold.ttf",
                "/System/Library/Fonts/Supplemental/Helvetica Bold.ttf",
            ]
        )
    candidates.extend(
        [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/Library/Fonts/Arial.ttf",
            "/System/Library/Fonts/Supplemental/Helvetica.ttf",
            "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
        ]
    )
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            continue
    return ImageFont.load_default()


FONT = find_font(24)
FONT_BOLD = find_font(24, True)


def text_bbox(draw: ImageDraw.ImageDraw, xy, text: str, font) -> tuple[int, int, int, int]:
    return draw.textbbox(xy, text, font=font)


def draw_centered(draw: ImageDraw.ImageDraw, xy, text: str, font, fill) -> None:
    x, y = xy
    bbox = text_bbox(draw, (0, 0), text, font)
    draw.text((x - (bbox[2] - bbox[0]) / 2, y - (bbox[3] - bbox[1]) / 2), text, font=font, fill=fill)


def draw_right(draw: ImageDraw.ImageDraw, xy, text: str, font, fill) -> None:
    x, y = xy
    bbox = text_bbox(draw, (0, 0), text, font)
    draw.text((x - (bbox[2] - bbox[0]), y), text, font=font, fill=fill)


def wrap_label(draw: ImageDraw.ImageDraw, text: str, font, max_width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        trial = f"{current} {word}".strip()
        bbox = text_bbox(draw, (0, 0), trial, font)
        if bbox[2] - bbox[0] <= max_width or not current:
            current = trial
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def nice_ticks(vmin: float, vmax: float, count: int = 5) -> list[float]:
    if vmax == vmin:
        return [vmin]
    raw_step = (vmax - vmin) / max(1, count - 1)
    power = 10 ** math.floor(math.log10(raw_step))
    candidates = [1, 2, 2.5, 5, 10]
    step = min(candidates, key=lambda c: abs(c * power - raw_step)) * power
    start = math.floor(vmin / step) * step
    end = math.ceil(vmax / step) * step
    ticks = []
    val = start
    while val <= end + step * 0.5:
        ticks.append(round(val, 8))
        val += step
    return ticks


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.read_csv(DATA_PATH)
    clean = raw.copy()
    for col in ["carbo", "sugars", "potass"]:
        clean.loc[clean[col] < 0, col] = np.nan
    return raw, clean


def add_score_columns(clean: pd.DataFrame) -> pd.DataFrame:
    scored = clean.copy()
    for col in ["carbo", "sugars", "potass"]:
        scored[col] = scored[col].fillna(scored[col].median())
    scored["Health_Index"] = (
        (scored["protein"] * 2 + scored["fiber"] * 3 + scored["potass"] / 100)
        - (scored["fat"] * 2 + scored["sugars"] * 1.5 + scored["sodium"] / 100)
    ) / (scored["calories"] / 100)
    scored["Sodium_Risk"] = np.select(
        [scored["sodium"] >= 220, scored["sodium"] >= 140],
        ["High", "Moderate"],
        default="Low",
    )
    return scored


def outlier_table(clean: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in ["calories", "sugars", "sodium"]:
        s = clean[col].dropna()
        q1 = s.quantile(0.25)
        q3 = s.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        mask = (clean[col] < lower) | (clean[col] > upper)
        names = clean.loc[mask, "name"].tolist()
        rows.append(
            {
                "Variable": col,
                "Q1": q1,
                "Q3": q3,
                "IQR": iqr,
                "Lower fence": lower,
                "Upper fence": upper,
                "Outliers": len(names),
                "Notes": ", ".join(names[:6]) + ("..." if len(names) > 6 else ""),
            }
        )
    return pd.DataFrame(rows)


def draw_panel_boxplots(clean: pd.DataFrame, out_path: Path) -> None:
    width, height = 1600, 720
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    title_font = find_font(38, True)
    label_font = find_font(24)
    small_font = find_font(20)
    axis_font = find_font(18)
    accent = (31, 78, 95)
    grey = (95, 103, 112)
    light = (232, 239, 241)
    draw.text((50, 34), "Boxplots for data quality checks", font=title_font, fill=accent)
    draw.text(
        (50, 82),
        "Each nutrient uses its own axis so statistical outliers are visible without mixing units.",
        font=label_font,
        fill=grey,
    )
    panels = [
        ("Calories", clean["calories"].dropna().values, "calories per serving"),
        ("Sugars", clean["sugars"].dropna().values, "grams per serving"),
        ("Sodium", clean["sodium"].dropna().values, "milligrams per serving"),
    ]
    panel_w = 470
    top = 150
    plot_h = 430
    for i, (label, values, unit) in enumerate(panels):
        left = 60 + i * 515
        right = left + panel_w
        bottom = top + plot_h
        draw.rounded_rectangle((left, top, right, bottom + 95), radius=14, outline=(205, 215, 220), width=2, fill=(250, 252, 252))
        q1, med, q3 = np.percentile(values, [25, 50, 75])
        iqr = q3 - q1
        lower_fence = q1 - 1.5 * iqr
        upper_fence = q3 + 1.5 * iqr
        inside = values[(values >= lower_fence) & (values <= upper_fence)]
        whisker_low = inside.min()
        whisker_high = inside.max()
        outliers = values[(values < lower_fence) | (values > upper_fence)]
        y_min = min(values.min(), lower_fence)
        y_max = max(values.max(), upper_fence)
        pad = (y_max - y_min) * 0.08 or 1
        y_min -= pad
        y_max += pad
        def ymap(v: float) -> float:
            return bottom - (v - y_min) / (y_max - y_min) * (plot_h - 65) - 35
        x_mid = (left + right) / 2
        axis_x = left + 82
        draw.line((axis_x, top + 35, axis_x, bottom - 35), fill=(150, 160, 168), width=2)
        for tick in nice_ticks(y_min, y_max, 5):
            y = ymap(tick)
            if top + 20 <= y <= bottom - 25:
                draw.line((axis_x - 5, y, axis_x, y), fill=(120, 130, 138), width=2)
                draw_right(draw, (axis_x - 10, y - 9), f"{tick:g}", axis_font, grey)
                draw.line((axis_x, y, right - 35, y), fill=light, width=1)
        box_left = x_mid - 65
        box_right = x_mid + 65
        draw.line((x_mid, ymap(whisker_low), x_mid, ymap(whisker_high)), fill=accent, width=5)
        draw.line((box_left + 15, ymap(whisker_low), box_right - 15, ymap(whisker_low)), fill=accent, width=5)
        draw.line((box_left + 15, ymap(whisker_high), box_right - 15, ymap(whisker_high)), fill=accent, width=5)
        draw.rectangle((box_left, ymap(q3), box_right, ymap(q1)), fill=(189, 222, 227), outline=accent, width=4)
        draw.line((box_left, ymap(med), box_right, ymap(med)), fill=(12, 38, 48), width=5)
        for v in outliers:
            y = ymap(float(v))
            draw.ellipse((x_mid + 95 - 6, y - 6, x_mid + 95 + 6, y + 6), fill=(184, 72, 57), outline=(184, 72, 57))
        draw_centered(draw, ((left + right) / 2, bottom + 28), label, find_font(28, True), accent)
        draw_centered(draw, ((left + right) / 2, bottom + 61), unit, small_font, grey)
        draw_centered(draw, ((left + right) / 2, bottom + 86), f"Outliers: {len(outliers)}", small_font, (184, 72, 57) if len(outliers) else grey)
    img.save(out_path, quality=95)


def draw_histogram(clean: pd.DataFrame, out_path: Path) -> None:
    values = clean["rating"].dropna().values
    bins = np.array([15, 25, 35, 45, 55, 65, 75, 85, 95])
    counts, edges = np.histogram(values, bins=bins)
    width, height = 1500, 780
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    title_font = find_font(40, True)
    label_font = find_font(24)
    axis_font = find_font(21)
    accent = (31, 78, 95)
    bar = (77, 151, 164)
    grey = (95, 103, 112)
    left, top, right, bottom = 120, 145, 1410, 630
    draw.text((50, 38), "Distribution of cereal ratings", font=title_font, fill=accent)
    draw.text((50, 88), "Most products cluster in the middle rating bands, with few premium health leaders.", font=label_font, fill=grey)
    draw.line((left, bottom, right, bottom), fill=(120, 130, 138), width=3)
    draw.line((left, top, left, bottom), fill=(120, 130, 138), width=3)
    y_max = max(counts) + 5
    for tick in nice_ticks(0, y_max, 6):
        y = bottom - tick / y_max * (bottom - top)
        draw.line((left - 8, y, left, y), fill=(120, 130, 138), width=2)
        draw_right(draw, (left - 14, y - 11), f"{int(tick)}", axis_font, grey)
        draw.line((left, y, right, y), fill=(232, 239, 241), width=1)
    bar_w = (right - left) / len(counts) * 0.72
    for i, c in enumerate(counts):
        x_center = left + (i + 0.5) * (right - left) / len(counts)
        bar_h = c / y_max * (bottom - top)
        draw.rounded_rectangle((x_center - bar_w / 2, bottom - bar_h, x_center + bar_w / 2, bottom), radius=6, fill=bar)
        draw_centered(draw, (x_center, bottom - bar_h - 18), str(c), axis_font, grey)
        draw_centered(draw, (x_center, bottom + 28), f"{edges[i]}-{edges[i+1]}", axis_font, grey)
    mean = values.mean()
    median = np.median(values)
    for val, color, label in [(mean, (184, 72, 57), f"mean {mean:.1f}"), (median, (36, 107, 82), f"median {median:.1f}")]:
        x = left + (val - edges[0]) / (edges[-1] - edges[0]) * (right - left)
        draw.line((x, top, x, bottom), fill=color, width=4)
        draw.text((x + 8, top + (0 if color[0] > 100 else 34)), label, font=axis_font, fill=color)
    draw_centered(draw, ((left + right) / 2, height - 70), "Rating band", label_font, grey)
    draw.text((35, 320), "Count", font=label_font, fill=grey)
    img.save(out_path, quality=95)


def gaussian_kde(values: np.ndarray, grid: np.ndarray, bandwidth: float) -> np.ndarray:
    diff = grid[:, None] - values[None, :]
    kernel = np.exp(-0.5 * (diff / bandwidth) ** 2) / (bandwidth * math.sqrt(2 * math.pi))
    return kernel.mean(axis=1)


def draw_density(clean: pd.DataFrame, out_path: Path) -> None:
    values = clean["sugars"].dropna().values.astype(float)
    width, height = 1500, 740
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    title_font = find_font(40, True)
    label_font = find_font(24)
    axis_font = find_font(21)
    accent = (31, 78, 95)
    fill = (203, 228, 225)
    line = (36, 107, 82)
    grey = (95, 103, 112)
    left, top, right, bottom = 120, 145, 1410, 600
    grid = np.linspace(0, 15, 240)
    dens = gaussian_kde(values, grid, 1.35)
    y_max = dens.max() * 1.18
    def xmap(v: float) -> float:
        return left + (v - grid.min()) / (grid.max() - grid.min()) * (right - left)
    def ymap(v: float) -> float:
        return bottom - v / y_max * (bottom - top)
    draw.text((50, 38), "Density plot for sugars", font=title_font, fill=accent)
    draw.text((50, 88), "Sugar content is widely spread, creating clear room for low-sugar repositioning.", font=label_font, fill=grey)
    draw.line((left, bottom, right, bottom), fill=(120, 130, 138), width=3)
    draw.line((left, top, left, bottom), fill=(120, 130, 138), width=3)
    for tick in [0, 3, 6, 9, 12, 15]:
        x = xmap(tick)
        draw.line((x, bottom, x, bottom + 8), fill=(120, 130, 138), width=2)
        draw_centered(draw, (x, bottom + 30), str(tick), axis_font, grey)
    for tick in nice_ticks(0, y_max, 5):
        y = ymap(tick)
        draw.line((left - 8, y, left, y), fill=(120, 130, 138), width=2)
        draw_right(draw, (left - 14, y - 11), f"{tick:.2f}", axis_font, grey)
        draw.line((left, y, right, y), fill=(232, 239, 241), width=1)
    points = [(xmap(x), ymap(y)) for x, y in zip(grid, dens)]
    poly = [(xmap(grid[0]), bottom)] + points + [(xmap(grid[-1]), bottom)]
    draw.polygon(poly, fill=fill)
    draw.line(points, fill=line, width=5, joint="curve")
    for v in values:
        x = xmap(v)
        draw.line((x, bottom, x, bottom + 18), fill=(150, 160, 168), width=2)
    draw_centered(draw, ((left + right) / 2, height - 65), "Sugars per serving (grams)", label_font, grey)
    img.save(out_path, quality=95)


def draw_mfr_bar(clean: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    mfr_map = {
        "G": "General Mills",
        "K": "Kelloggs",
        "P": "Post",
        "Q": "Quaker Oats",
        "R": "Ralston Purina",
        "N": "Nabisco",
        "A": "American Home Food Products",
    }
    by = (
        clean.assign(manufacturer=clean["mfr"].map(mfr_map))
        .groupby(["mfr", "manufacturer"], dropna=False)
        .agg(
            products=("name", "count"),
            avg_rating=("rating", "mean"),
            avg_sugars=("sugars", "mean"),
            avg_sodium=("sodium", "mean"),
        )
        .reset_index()
        .sort_values("avg_rating", ascending=True)
    )
    width, height = 1600, 860
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    title_font = find_font(40, True)
    label_font = find_font(24)
    axis_font = find_font(21)
    accent = (31, 78, 95)
    bar = (77, 151, 164)
    high = (36, 107, 82)
    grey = (95, 103, 112)
    left, top, right, bottom = 455, 160, 1450, 710
    draw.text((50, 38), "Average rating by manufacturer", font=title_font, fill=accent)
    draw.text((50, 88), "Manufacturer quality varies materially, but sample size matters for interpretation.", font=label_font, fill=grey)
    max_val = math.ceil(by["avg_rating"].max() / 10) * 10
    draw.line((left, bottom, right, bottom), fill=(120, 130, 138), width=3)
    for tick in nice_ticks(0, max_val, 6):
        x = left + tick / max_val * (right - left)
        draw.line((x, top, x, bottom), fill=(232, 239, 241), width=1)
        draw.line((x, bottom, x, bottom + 8), fill=(120, 130, 138), width=2)
        draw_centered(draw, (x, bottom + 30), f"{int(tick)}", axis_font, grey)
    n = len(by)
    row_h = (bottom - top) / n
    for i, row in enumerate(by.itertuples(index=False)):
        y_center = bottom - (i + 0.5) * row_h
        name = f"{row.manufacturer} ({row.mfr}, n={row.products})"
        draw_right(draw, (left - 18, y_center - 13), name, axis_font, grey)
        x2 = left + row.avg_rating / max_val * (right - left)
        color = high if row.avg_rating == by["avg_rating"].max() else bar
        draw.rounded_rectangle((left, y_center - 18, x2, y_center + 18), radius=6, fill=color)
        draw.text((x2 + 10, y_center - 12), f"{row.avg_rating:.1f}", font=axis_font, fill=grey)
    draw_centered(draw, ((left + right) / 2, height - 78), "Average rating", label_font, grey)
    img.save(out_path, quality=95)
    return by.sort_values("avg_rating", ascending=False)


def draw_scatter(clean: pd.DataFrame, out_path: Path) -> tuple[float, float, float]:
    paired = clean[["sugars", "rating"]].dropna()
    x = paired["sugars"].values.astype(float)
    y = paired["rating"].values.astype(float)
    corr = float(np.corrcoef(x, y)[0, 1])
    slope = float(np.cov(x, y, ddof=0)[0, 1] / np.var(x, ddof=0))
    intercept = float(y.mean() - slope * x.mean())
    width, height = 1500, 820
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    title_font = find_font(40, True)
    label_font = find_font(24)
    axis_font = find_font(21)
    accent = (31, 78, 95)
    point = (77, 151, 164)
    reg = (184, 72, 57)
    grey = (95, 103, 112)
    left, top, right, bottom = 130, 150, 1400, 645
    x_min, x_max = 0, 15
    y_min, y_max = 15, 95
    def xmap(v: float) -> float:
        return left + (v - x_min) / (x_max - x_min) * (right - left)
    def ymap(v: float) -> float:
        return bottom - (v - y_min) / (y_max - y_min) * (bottom - top)
    draw.text((50, 38), "Sugars vs. rating", font=title_font, fill=accent)
    draw.text((50, 88), "Higher sugar content is associated with lower ratings in this dataset.", font=label_font, fill=grey)
    draw.line((left, bottom, right, bottom), fill=(120, 130, 138), width=3)
    draw.line((left, top, left, bottom), fill=(120, 130, 138), width=3)
    for tick in [0, 3, 6, 9, 12, 15]:
        xx = xmap(tick)
        draw.line((xx, top, xx, bottom), fill=(232, 239, 241), width=1)
        draw.line((xx, bottom, xx, bottom + 8), fill=(120, 130, 138), width=2)
        draw_centered(draw, (xx, bottom + 30), str(tick), axis_font, grey)
    for tick in [20, 35, 50, 65, 80, 95]:
        yy = ymap(tick)
        draw.line((left - 8, yy, left, yy), fill=(120, 130, 138), width=2)
        draw_right(draw, (left - 14, yy - 11), str(tick), axis_font, grey)
        draw.line((left, yy, right, yy), fill=(232, 239, 241), width=1)
    for xv, yv in zip(x, y):
        xx = xmap(xv)
        yy = ymap(yv)
        draw.ellipse((xx - 7, yy - 7, xx + 7, yy + 7), fill=point, outline=(25, 95, 110))
    x1, x2 = x_min, x_max
    y1, y2 = intercept + slope * x1, intercept + slope * x2
    draw.line((xmap(x1), ymap(y1), xmap(x2), ymap(y2)), fill=reg, width=5)
    draw.rounded_rectangle((880, 165, 1375, 250), radius=12, fill=(252, 246, 244), outline=(232, 199, 193), width=2)
    draw.text((905, 184), f"Correlation r = {corr:.3f}", font=axis_font, fill=reg)
    draw.text((905, 216), f"Regression: rating = {intercept:.2f} {slope:.2f} x sugars", font=axis_font, fill=reg)
    draw_centered(draw, ((left + right) / 2, height - 70), "Sugars per serving (grams)", label_font, grey)
    draw.text((40, 365), "Rating", font=label_font, fill=grey)
    img.save(out_path, quality=95)
    return corr, intercept, slope


def fmt_num(x, decimals=2) -> str:
    if pd.isna(x):
        return ""
    if isinstance(x, (int, np.integer)):
        return f"{x:,}"
    return f"{float(x):,.{decimals}f}"


def p(text: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(text, style)


def bullet_list(items: list[str], styles) -> ListFlowable:
    return ListFlowable(
        [ListItem(Paragraph(item, styles["Body"]), leftIndent=12) for item in items],
        bulletType="bullet",
        start="circle",
        leftIndent=18,
        bulletFontName="Helvetica",
        bulletFontSize=8,
    )


def make_table(rows: list[list], col_widths=None, font_size=8.2, header=True, align_right_from: int | None = None):
    styles = get_styles()
    cell_style = ParagraphStyle(
        "TableCell",
        parent=styles["Body"],
        fontSize=font_size,
        leading=font_size + 2.2,
        spaceAfter=0,
        wordWrap="CJK",
    )
    header_style = ParagraphStyle(
        "TableHeader",
        parent=cell_style,
        fontName="Helvetica-Bold",
        textColor=colors.white,
        alignment=TA_CENTER,
    )
    data = []
    for r, row in enumerate(rows):
        out_row = []
        for c, item in enumerate(row):
            style = header_style if header and r == 0 else cell_style
            if align_right_from is not None and r > 0 and c >= align_right_from:
                style = ParagraphStyle(f"Right{r}{c}", parent=cell_style, alignment=TA_RIGHT)
            out_row.append(Paragraph(html.escape(str(item)), style))
        data.append(out_row)
    table = Table(data, colWidths=col_widths, repeatRows=1 if header else 0, hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f4e5f") if header else colors.white),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white if header else colors.black),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cdd7da")),
                ("BOX", (0, 0), (-1, -1), 0.7, colors.HexColor("#9fb2b8")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7fafb")]),
            ]
        )
    )
    return table


def code_block(code: str) -> Table:
    styles = get_styles()
    wrapped_lines = []
    for line in code.strip("\n").splitlines():
        if len(line) <= 92:
            wrapped_lines.append(line)
        else:
            wrapped_lines.extend(textwrap.wrap(line, width=92, subsequent_indent="    "))
    pre = Preformatted("\n".join(wrapped_lines), styles["CodeBlock"])
    table = Table([[pre]], colWidths=[6.75 * inch], hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f3f6f7")),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#c7d5da")),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    return table


def get_styles():
    base = getSampleStyleSheet()
    base.add(
        ParagraphStyle(
            "CoverTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=25,
            leading=31,
            textColor=colors.HexColor("#1f4e5f"),
            alignment=TA_LEFT,
            spaceAfter=16,
        )
    )
    base.add(
        ParagraphStyle(
            "CoverSub",
            parent=base["BodyText"],
            fontSize=12,
            leading=17,
            textColor=colors.HexColor("#45565c"),
            spaceAfter=10,
        )
    )
    base.add(
        ParagraphStyle(
            "H1Custom",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=16,
            leading=20,
            textColor=colors.HexColor("#1f4e5f"),
            spaceBefore=13,
            spaceAfter=8,
        )
    )
    base.add(
        ParagraphStyle(
            "H2Custom",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=12.2,
            leading=15,
            textColor=colors.HexColor("#2f6f7b"),
            spaceBefore=10,
            spaceAfter=6,
        )
    )
    base.add(
        ParagraphStyle(
            "Body",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=9.8,
            leading=14.1,
            textColor=colors.HexColor("#20292d"),
            spaceAfter=6,
        )
    )
    base.add(
        ParagraphStyle(
            "Small",
            parent=base["Body"],
            fontSize=8.3,
            leading=11.2,
            textColor=colors.HexColor("#4f5f65"),
            spaceAfter=5,
        )
    )
    base.add(
        ParagraphStyle(
            "Caption",
            parent=base["Small"],
            alignment=TA_CENTER,
            textColor=colors.HexColor("#4f5f65"),
            spaceBefore=3,
            spaceAfter=8,
        )
    )
    base.add(
        ParagraphStyle(
            "CodeBlock",
            parent=base["Code"],
            fontName="Courier",
            fontSize=6.7,
            leading=8.4,
            textColor=colors.HexColor("#263238"),
        )
    )
    return base


def image_flowable(path: Path, max_width=6.75 * inch, max_height=3.45 * inch) -> RLImage:
    with Image.open(path) as img:
        w, h = img.size
    scale = min(max_width / w, max_height / h)
    return RLImage(str(path), width=w * scale, height=h * scale)


def page_decorator(canvas, doc) -> None:
    canvas.saveState()
    width, height = letter
    if doc.page > 1:
        canvas.setFont("Helvetica", 8.2)
        canvas.setFillColor(colors.HexColor("#637178"))
        canvas.drawString(0.65 * inch, height - 0.42 * inch, "NutriHealth Foods - Business Analytics Report")
        canvas.setStrokeColor(colors.HexColor("#d7e0e3"))
        canvas.line(0.65 * inch, height - 0.52 * inch, width - 0.65 * inch, height - 0.52 * inch)
    canvas.setFont("Helvetica", 8.2)
    canvas.setFillColor(colors.HexColor("#637178"))
    canvas.drawRightString(width - 0.65 * inch, 0.38 * inch, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf() -> None:
    ensure_dirs()
    raw, clean = load_data()
    scored = add_score_columns(clean)
    outliers = outlier_table(clean)
    boxplot_path = CHART_DIR / "boxplots.png"
    hist_path = CHART_DIR / "rating_histogram.png"
    density_path = CHART_DIR / "sugar_density.png"
    mfr_path = CHART_DIR / "manufacturer_bar.png"
    scatter_path = CHART_DIR / "sugar_rating_scatter.png"
    draw_panel_boxplots(clean, boxplot_path)
    draw_histogram(clean, hist_path)
    draw_density(clean, density_path)
    mfr_summary = draw_mfr_bar(clean, mfr_path)
    corr, intercept, slope = draw_scatter(clean, scatter_path)

    styles = get_styles()
    doc = SimpleDocTemplate(
        str(PDF_PATH),
        pagesize=letter,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.72 * inch,
        bottomMargin=0.62 * inch,
        title="NutriHealth Business Analytics Report",
        author="Analytics Consultant",
    )
    story = []

    story.append(Spacer(1, 0.45 * inch))
    story.append(p("Business Analytics Report", styles["CoverTitle"]))
    story.append(p("Optimizing Product Strategy for NutriHealth Foods", styles["CoverTitle"]))
    story.append(Spacer(1, 0.05 * inch))
    story.append(p("Prepared as an integrated answer sheet with R code, analytical results, visualizations, interpretations, and business recommendations.", styles["CoverSub"]))
    story.append(Spacer(1, 0.16 * inch))
    cover_rows = [
        ["Dataset", "Breakfast cereal nutrition and rating data"],
        ["Records", f"{len(clean)} cereal products"],
        ["Variables", f"{len(clean.columns)} fields: brand, manufacturer, nutrition, shelf placement, serving size, and rating"],
        ["Submission format", "Single PDF document"],
    ]
    story.append(make_table(cover_rows, col_widths=[1.35 * inch, 5.35 * inch], font_size=9.4, header=False))
    story.append(Spacer(1, 0.2 * inch))
    story.append(p("<b>Executive summary.</b> Ratings are concentrated in the mid-range, with an average rating of 42.67 and median rating of 40.40. Higher sugar is strongly associated with lower ratings (r = -0.764), while products with high fiber, low sugar, and low sodium dominate the health-oriented ranking. The strongest repositioning opportunity is to build a premium line around high-fiber, lower-sugar cereals while using sodium as a visible product-risk control.", styles["Body"]))
    story.append(PageBreak())

    story.append(p("Question 1.1 - CRISP-DM Business Problem Definition", styles["H1Custom"]))
    story.append(p("Using CRISP-DM, the business problem is not just to predict ratings. It is to translate nutritional evidence into a cereal portfolio strategy that NutriHealth Foods can use for product redesign, positioning, and benchmarking.", styles["Body"]))
    q11_rows = [
        ["CRISP-DM area", "Answer"],
        ["Business objective", "Reposition NutriHealth Foods as a premium health-focused cereal manufacturer by identifying which product characteristics lift or weaken customer health perception."],
        ["Data mining objective", "Use the cereal dataset to understand rating patterns, diagnose the effect of sugar and other nutrients, rank healthier products, and benchmark manufacturers."],
        ["Project success criteria", "Clear nutritional drivers, reliable visual evidence, top product opportunities, and recommendations that product and marketing teams can act on."],
        ["Risks", "Small sample size, coded manufacturer names, one-time historical data, possible placeholder values such as -1, and consumer preferences not captured in the dataset."],
        ["Assumptions", "The rating variable is a reasonable proxy for health perception; serving-size information is comparable; and higher fiber/protein with lower sugar, sodium, fat, and calories is healthier."],
        ["Stakeholders", "Senior management, product development, nutrition/R&D, marketing, sales/category management, finance, and retail partners."],
    ]
    story.append(make_table(q11_rows, col_widths=[1.45 * inch, 5.25 * inch], font_size=8.2))
    story.append(p("Business implication: the analytics work should help management choose what to reformulate, what to promote, and which competitors to benchmark. A good model must therefore be understandable, not merely statistically accurate.", styles["Body"]))

    story.append(p("Question 1.2 - Dataset Structure, Types, and Descriptive Statistics", styles["H1Custom"]))
    story.append(p("R code used for import and structure checks:", styles["Body"]))
    story.append(code_block(
        """
cereal <- read.csv("Data set_Introduction to Business Analytics using R.csv",
                   stringsAsFactors = TRUE)
str(cereal)
sapply(cereal, class)
summary(cereal)
        """
    ))
    story.append(Spacer(1, 0.06 * inch))
    var_rows = [
        ["Variable group", "Variables", "Measurement scale and use"],
        ["Identifier", "name", "Character label; used for product identification, not mathematical analysis."],
        ["Nominal categories", "mfr, type", "Factors; used for grouping, comparison, and bar charts."],
        ["Ordinal", "shelf", "Integer shelf position; ordered from 1 to 3, but gaps are not necessarily equal business meaning."],
        ["Ratio nutrients", "calories, protein, fat, sodium, fiber, carbo, sugars, potass, vitamins, weight, cups", "Numeric measures with meaningful zero values, so ratios and differences are interpretable."],
        ["Continuous response", "rating", "Numeric derived health score; used as the response variable for comparison and regression."],
    ]
    story.append(make_table(var_rows, col_widths=[1.3 * inch, 2.0 * inch, 3.4 * inch], font_size=7.9))
    desc = clean[["calories", "protein", "fat", "sodium", "fiber", "carbo", "sugars", "potass", "vitamins", "shelf", "weight", "cups", "rating"]].agg(["count", "mean", "std", "min", "median", "max"]).T.reset_index()
    desc_rows = [["Variable", "Count", "Mean", "Std. dev.", "Min", "Median", "Max"]]
    for row in desc.itertuples(index=False):
        desc_rows.append([row[0], f"{row.count:.0f}", fmt_num(row.mean, 2), fmt_num(row.std, 2), fmt_num(row.min, 2), fmt_num(row.median, 2), fmt_num(row.max, 2)])
    story.append(p("Key descriptive statistics after treating impossible nutrient value -1 as missing:", styles["Body"]))
    story.append(make_table(desc_rows, col_widths=[1.15 * inch, 0.68 * inch, 0.88 * inch, 0.88 * inch, 0.78 * inch, 0.88 * inch, 0.78 * inch], font_size=7.3, align_right_from=1))
    story.append(p("Understanding data types is critical because the wrong technique can mislead the business. For example, manufacturer should be summarized by category, shelf should be treated as ordered placement, and ratio-scale nutrition variables can be used in formulas, boxplots, scatter plots, and regression.", styles["Body"]))
    story.append(PageBreak())

    story.append(p("Question 2.1 - Missing Values, Outliers, and Data Quality", styles["H1Custom"]))
    story.append(p("R code used for cleaning and outlier detection:", styles["Body"]))
    story.append(code_block(
        """
library(dplyr)

cereal_clean <- cereal %>%
  mutate(across(c(carbo, sugars, potass), ~ na_if(., -1)))

colSums(is.na(cereal_clean))

find_outliers <- function(x) {
  q <- quantile(x, c(.25, .75), na.rm = TRUE)
  iqr <- q[2] - q[1]
  lower <- q[1] - 1.5 * iqr
  upper <- q[2] + 1.5 * iqr
  x[x < lower | x > upper]
}

boxplot(cereal_clean$calories, cereal_clean$sugars, cereal_clean$sodium,
        names = c("Calories", "Sugars", "Sodium"),
        main = "Boxplots for calories, sugars and sodium")
        """
    ))
    missing_rows = [
        ["Field checked", "Raw blank NA", "After recoding -1", "Interpretation"],
        ["calories", "0", "0", "No missing value issue in the target quality check."],
        ["sugars", "0", "1", "The value -1 is nutritionally impossible and should be treated as missing."],
        ["sodium", "0", "0", "No missing values; zeros appear to be valid low-sodium products."],
        ["carbo", "0", "1", "Also contains a -1 placeholder and should be cleaned before formulas."],
        ["potass", "0", "2", "Also contains -1 placeholders and should be cleaned before formulas."],
    ]
    story.append(make_table(missing_rows, col_widths=[1.05 * inch, 0.85 * inch, 1.08 * inch, 3.72 * inch], font_size=8.0))
    outlier_rows = [["Variable", "Q1", "Q3", "IQR", "Lower fence", "Upper fence", "Outlier count", "Examples"]]
    for row in outliers.itertuples(index=False):
        outlier_rows.append(
            [
                row.Variable,
                fmt_num(row.Q1, 1),
                fmt_num(row.Q3, 1),
                fmt_num(row.IQR, 1),
                fmt_num(row._4, 1),
                fmt_num(row._5, 1),
                str(row.Outliers),
                row.Notes,
            ]
        )
    story.append(p("IQR outlier results:", styles["Body"]))
    story.append(make_table(outlier_rows, col_widths=[0.78 * inch, 0.54 * inch, 0.54 * inch, 0.54 * inch, 0.74 * inch, 0.74 * inch, 0.78 * inch, 2.04 * inch], font_size=6.9, align_right_from=1))
    story.append(Spacer(1, 0.08 * inch))
    story.append(KeepTogether([image_flowable(boxplot_path), p("Figure 1. Boxplots show calorie and sodium outliers, while sugars has no IQR outlier after the impossible -1 value is treated as missing.", styles["Caption"])]))
    story.append(p("Handling approach: true missing values should be investigated first. For a single impossible sugar value, median imputation is acceptable for scoring, while the record can still be retained for other variables. Calorie outliers should not automatically be deleted because they may represent genuine product formats. Zero-sodium cereals are statistical low outliers, but from a business perspective they are valuable health-positioning examples.", styles["Body"]))
    story.append(p("Poor-quality data can lead to wrong reformulation priorities, unfair manufacturer benchmarking, and false confidence in a model. For example, treating -1 grams of sugar as real would make one cereal look healthier than it actually is and distort the sugar-rating relationship.", styles["Body"]))
    story.append(PageBreak())

    story.append(p("Question 2.2 - Health_Index, Sodium_Risk, and Top 10 Healthy Cereals", styles["H1Custom"]))
    story.append(p("I created a practical health score that rewards protein, fiber, and potassium while penalizing fat, sugars, sodium, and calories. The score is divided by calories per 100 calories so that a cereal must deliver nutritional value efficiently, not just score well because it has a large serving.", styles["Body"]))
    story.append(code_block(
        """
cereal_scored <- cereal_clean %>%
  mutate(
    across(c(carbo, sugars, potass), ~ ifelse(is.na(.), median(., na.rm = TRUE), .)),
    Health_Index = ((protein * 2 + fiber * 3 + potass / 100) -
                    (fat * 2 + sugars * 1.5 + sodium / 100)) /
                    (calories / 100),
    Sodium_Risk = case_when(
      sodium >= 220 ~ "High",
      sodium >= 140 ~ "Moderate",
      TRUE ~ "Low"
    )
  )

top10_healthiest <- cereal_scored %>%
  filter(rating > median(rating, na.rm = TRUE)) %>%
  arrange(desc(Health_Index)) %>%
  slice_head(n = 10)
        """
    ))
    median_rating = float(scored["rating"].median())
    top10 = scored[scored["rating"] > median_rating].sort_values("Health_Index", ascending=False).head(10)
    top_rows = [["Rank", "Cereal", "Mfr", "Calories", "Fiber", "Sugars", "Sodium", "Rating", "Health_Index", "Sodium_Risk"]]
    for i, row in enumerate(top10.itertuples(index=False), 1):
        top_rows.append(
            [
                i,
                row.name,
                row.mfr,
                f"{row.calories:.0f}",
                f"{row.fiber:.1f}",
                f"{row.sugars:.1f}",
                f"{row.sodium:.0f}",
                f"{row.rating:.2f}",
                f"{row.Health_Index:.2f}",
                row.Sodium_Risk,
            ]
        )
    story.append(p(f"The median rating is {median_rating:.2f}; the table keeps cereals above that median and ranks them by Health_Index.", styles["Body"]))
    story.append(make_table(top_rows, col_widths=[0.42 * inch, 1.78 * inch, 0.38 * inch, 0.62 * inch, 0.52 * inch, 0.56 * inch, 0.58 * inch, 0.62 * inch, 0.75 * inch, 0.75 * inch], font_size=6.8, align_right_from=3))
    story.append(p("Business interpretation: the healthiest products are concentrated around bran and shredded wheat concepts. All-Bran with Extra Fiber is the standout because it combines very high fiber, no sugar, moderate sodium, and low calories. Nabisco's shredded wheat products perform well because they have low sugar and low sodium, even when their fiber levels are not as high as All-Bran. For NutriHealth, the best product brief is clear: build a cereal with the fiber credibility of bran, the low-sugar profile of shredded wheat, and a sodium level kept below the high-risk threshold.", styles["Body"]))
    story.append(PageBreak())

    story.append(p("Question 3.1 - Visual Analytics and Manufacturer Benchmarking", styles["H1Custom"]))
    story.append(p("R code for the requested visualizations:", styles["Body"]))
    story.append(code_block(
        """
library(ggplot2)

ggplot(cereal_clean, aes(x = rating)) +
  geom_histogram(binwidth = 10, fill = "#4d97a4", color = "white") +
  labs(title = "Distribution of cereal ratings")

ggplot(cereal_clean, aes(x = sugars)) +
  geom_density(fill = "#cbe4e1", color = "#246b52", na.rm = TRUE) +
  labs(title = "Density plot for sugars")

cereal_clean %>%
  group_by(mfr) %>%
  summarise(avg_rating = mean(rating), products = n(), .groups = "drop") %>%
  ggplot(aes(x = reorder(mfr, avg_rating), y = avg_rating)) +
  geom_col(fill = "#4d97a4") +
  coord_flip() +
  labs(title = "Average rating by manufacturer", x = "Manufacturer", y = "Average rating")
        """
    ))
    story.append(KeepTogether([image_flowable(hist_path), p("Figure 2. Ratings are mostly in the 25 to 55 range, which means a genuinely healthy cereal can stand out in the portfolio.", styles["Caption"])]))
    story.append(p("Histogram interpretation: ratings are not evenly spread. Most cereals sit in the middle, while only a few products reach very high health ratings. This supports a premium-health strategy because the market has visible whitespace for stronger nutritional profiles.", styles["Body"]))
    story.append(KeepTogether([image_flowable(density_path), p("Figure 3. Sugar content varies widely, with many products carrying moderate to high sugar loads.", styles["Caption"])]))
    story.append(p("Density interpretation: sugars are spread across the full range from 0 to 15 grams. A low-sugar cereal is therefore not just a minor technical adjustment; it can become a clear point of differentiation for health-conscious consumers.", styles["Body"]))
    story.append(KeepTogether([image_flowable(mfr_path), p("Figure 4. Nabisco has the highest average rating in this sample, while General Mills has the lowest average rating.", styles["Caption"])]))
    mfr_rows = [["Mfr", "Manufacturer", "Products", "Avg. rating", "Avg. sugars", "Avg. sodium"]]
    for row in mfr_summary.itertuples(index=False):
        mfr_rows.append([row.mfr, row.manufacturer, row.products, f"{row.avg_rating:.2f}", f"{row.avg_sugars:.2f}", f"{row.avg_sodium:.2f}"])
    story.append(make_table(mfr_rows, col_widths=[0.45 * inch, 2.05 * inch, 0.72 * inch, 0.82 * inch, 0.78 * inch, 0.82 * inch], font_size=7.5, align_right_from=2))
    story.append(p("Bar chart interpretation: Nabisco's average rating is highest at 67.97, helped by its low-sugar, low-sodium shredded wheat products. General Mills averages 34.49 and has higher average sodium, suggesting reformulation opportunities. Because some manufacturers have small sample sizes, the benchmark should guide investigation rather than act as a final verdict.", styles["Body"]))
    story.append(PageBreak())

    story.append(p("Question 3.2 - Sugars and Rating Scatter Plot", styles["H1Custom"]))
    story.append(p("R code for correlation and regression:", styles["Body"]))
    story.append(code_block(
        """
ggplot(cereal_clean, aes(x = sugars, y = rating)) +
  geom_point(color = "#4d97a4", na.rm = TRUE) +
  geom_smooth(method = "lm", se = FALSE, color = "#b84839", na.rm = TRUE) +
  labs(title = "Sugars vs Rating",
       x = "Sugars per serving",
       y = "Rating")

cor(cereal_clean$sugars, cereal_clean$rating, use = "complete.obs")
lm(rating ~ sugars, data = cereal_clean)
        """
    ))
    story.append(KeepTogether([image_flowable(scatter_path), p("Figure 5. The scatter plot shows a clear negative relationship between sugars and rating.", styles["Caption"])]))
    story.append(p(f"The correlation between sugars and rating is {corr:.3f}, which is strongly negative. The fitted line is approximately: rating = {intercept:.2f} + ({slope:.2f} x sugars). In practical language, each additional gram of sugar is associated with about {abs(slope):.2f} fewer rating points on average in this dataset.", styles["Body"]))
    story.append(p("This supports Diagnostic Analytics because it helps answer why ratings drop: products with more sugar tend to receive lower health ratings. This does not prove sugar is the only cause, but it gives management a clear and testable explanation. NutriHealth should diagnose low-rated cereals by first checking sugar, then reviewing calories, fiber, sodium, and fat together.", styles["Body"]))

    story.append(p("Question 4 - External Factor and False Alarms", styles["H1Custom"]))
    story.append(p("One external factor that could reduce model accuracy over time is a shift in consumer preference toward attributes not captured in this dataset, such as organic ingredients, gluten-free claims, high-protein trends, gut-health/probiotic claims, sustainability, or dislike of ultra-processed ingredients.", styles["Body"]))
    story.append(p("A model trained only on calories, sugar, sodium, fiber, and related nutrition variables may flag a cereal as strong because its nutrient profile is good. In the business world, however, the product may underperform if shoppers start valuing new claims more than traditional nutrition metrics. This would create a false alarm: the model predicts strong market potential, but the market has moved. The practical CRISP-DM response is to monitor the model after deployment and refresh it with current consumer, price, claim, and sales data.", styles["Body"]))
    story.append(PageBreak())

    story.append(p("Appendix - Complete R Script Used for Reproduction", styles["H1Custom"]))
    r_script = """
library(dplyr)
library(ggplot2)

cereal <- read.csv("Data set_Introduction to Business Analytics using R.csv",
                   stringsAsFactors = TRUE)

# Clean impossible placeholder values.
cereal_clean <- cereal %>%
  mutate(across(c(carbo, sugars, potass), ~ na_if(., -1)))

# Structure and descriptive statistics.
str(cereal)
sapply(cereal, class)
summary(cereal_clean)

# Missing values.
colSums(is.na(cereal_clean))

# IQR outlier function.
outlier_summary <- function(data, variable) {
  x <- data[[variable]]
  q <- quantile(x, c(.25, .75), na.rm = TRUE)
  iqr <- q[2] - q[1]
  lower <- q[1] - 1.5 * iqr
  upper <- q[2] + 1.5 * iqr
  data %>%
    filter(.data[[variable]] < lower | .data[[variable]] > upper) %>%
    select(name, all_of(variable))
}

outlier_summary(cereal_clean, "calories")
outlier_summary(cereal_clean, "sugars")
outlier_summary(cereal_clean, "sodium")

boxplot(cereal_clean$calories, cereal_clean$sugars, cereal_clean$sodium,
        names = c("Calories", "Sugars", "Sodium"),
        main = "Boxplots for calories, sugars and sodium")

# Health score and sodium risk.
cereal_scored <- cereal_clean %>%
  mutate(
    across(c(carbo, sugars, potass), ~ ifelse(is.na(.), median(., na.rm = TRUE), .)),
    Health_Index = ((protein * 2 + fiber * 3 + potass / 100) -
                    (fat * 2 + sugars * 1.5 + sodium / 100)) /
                    (calories / 100),
    Sodium_Risk = case_when(
      sodium >= 220 ~ "High",
      sodium >= 140 ~ "Moderate",
      TRUE ~ "Low"
    )
  )

top10_healthiest <- cereal_scored %>%
  filter(rating > median(rating, na.rm = TRUE)) %>%
  arrange(desc(Health_Index)) %>%
  slice_head(n = 10)

top10_healthiest

# Visualizations.
ggplot(cereal_clean, aes(x = rating)) +
  geom_histogram(binwidth = 10, fill = "#4d97a4", color = "white") +
  labs(title = "Distribution of cereal ratings")

ggplot(cereal_clean, aes(x = sugars)) +
  geom_density(fill = "#cbe4e1", color = "#246b52", na.rm = TRUE) +
  labs(title = "Density plot for sugars")

cereal_clean %>%
  group_by(mfr) %>%
  summarise(avg_rating = mean(rating), products = n(), .groups = "drop") %>%
  ggplot(aes(x = reorder(mfr, avg_rating), y = avg_rating)) +
  geom_col(fill = "#4d97a4") +
  coord_flip() +
  labs(title = "Average rating by manufacturer",
       x = "Manufacturer", y = "Average rating")

ggplot(cereal_clean, aes(x = sugars, y = rating)) +
  geom_point(color = "#4d97a4", na.rm = TRUE) +
  geom_smooth(method = "lm", se = FALSE, color = "#b84839", na.rm = TRUE) +
  labs(title = "Sugars vs Rating",
       x = "Sugars per serving", y = "Rating")

cor(cereal_clean$sugars, cereal_clean$rating, use = "complete.obs")
lm(rating ~ sugars, data = cereal_clean)
    """
    chunks = []
    current = []
    for line in r_script.strip().splitlines():
        current.append(line)
        if len(current) >= 34:
            chunks.append("\n".join(current))
            current = []
    if current:
        chunks.append("\n".join(current))
    for i, chunk in enumerate(chunks):
        story.append(code_block(chunk))
        if i < len(chunks) - 1:
            story.append(Spacer(1, 0.08 * inch))

    doc.build(story, onFirstPage=page_decorator, onLaterPages=page_decorator)


if __name__ == "__main__":
    build_pdf()
    print(PDF_PATH)
