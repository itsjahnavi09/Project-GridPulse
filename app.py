"""GridPulse: interactive electricity consumption analytics.

Run with: python app.py
Dependencies: gradio, pandas, numpy, matplotlib (existing requirements.txt).
"""

import html
import math
import os
import shutil
import zipfile
from datetime import date
from pathlib import Path
from urllib.request import urlretrieve

import matplotlib.dates as mdates
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


DATA_URL = (
    "https://archive.ics.uci.edu/static/public/235/"
    "individual+household+electric+power+consumption.zip"
)
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ZIP_PATH = BASE_DIR / "individual_household_power_consumption.zip"
TXT_PATH = DATA_DIR / "household_power_consumption.txt"

BG = "#111c2c"
GRID = "#2c3d51"
TEXT = "#e8f1f6"
MUTED = "#a8b6c6"
TEAL = "#36d8b1"
BLUE = "#75a7ff"
AMBER = "#f4b860"

CSS = """
.gradio-container {
    max-width: 1320px !important;
    margin: 0 auto !important;
    padding: 24px 28px 32px !important;
    background: #0b1422 !important;
    color: #e8f1f6 !important;
    --body-background-fill: #0b1422;
    --body-text-color: #e8f1f6;
    --body-text-color-subdued: #a8b6c6;
    --background-fill-primary: #111c2c;
    --background-fill-secondary: #0e1928;
    --block-background-fill: #111c2c;
    --block-border-color: #25364a;
    --block-label-background-fill: #17273a;
    --block-label-text-color: #c4d1df;
    --block-info-text-color: #a8b6c6;
    --border-color-primary: #25364a;
    --input-background-fill: #0e1928;
    --input-border-color: #36485d;
    --input-text-color: #e8f1f6;
    --button-primary-background-fill: #36d8b1;
    --button-primary-background-fill-hover: #59e4c4;
    --button-primary-text-color: #07291f;
}
#gp-header, #gp-metrics { border: 0 !important; background: transparent !important; padding: 0 !important; }
.gp-hero { border: 1px solid #2a4253; border-radius: 18px; padding: 24px 28px;
  background: linear-gradient(115deg, #15283b 0%, #102131 65%, #11372f 100%);
  display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 18px;
  color: #e8f1f6; }
.gp-hero h1 { color: #e8f1f6 !important; font-size: clamp(30px, 4vw, 42px) !important;
  font-weight: 750 !important; letter-spacing: -1.4px; line-height: 1.06; margin: 0 0 8px !important; }
.gp-hero h1 span { color: #36d8b1; }
.gp-hero p { color: #b6c9d9 !important; margin: 0 !important; font-size: 14px; }
.gp-source { color: #9ce7d6; background: #102f2c; border: 1px solid #286152;
  padding: 9px 13px; border-radius: 10px; font-size: 12px; }
.gp-grid { display: grid; grid-template-columns: repeat(3, minmax(0,1fr)); gap: 12px; }
.gp-card { border: 1px solid #293e52; border-radius: 14px; background: #132135;
  padding: 15px 17px; min-width: 0; color: #e8f1f6; }
.gp-label { color: #a8b6c6; font-size: 12px; font-weight: 600; }
.gp-value { color: #f1f7fa; font-weight: 750; font-size: clamp(22px,3vw,29px);
  line-height: 1.2; margin-top: 7px; font-variant-numeric: tabular-nums; }
.gp-note { color: #a8b6c6; font-size: 12px; line-height: 1.5; margin-top: 6px; }
.gp-accent .gp-value { color: #36d8b1; }
.gp-cost { border: 1px solid #2f4b52; background: #102b30; border-radius: 16px; padding: 20px;
  color: #e8f1f6; margin-top: 12px; display: grid; grid-template-columns: minmax(200px, .8fr) minmax(260px, 1.2fr); gap: 24px; }
.gp-cost h3 { margin: 0 0 6px !important; color: #e8f1f6 !important; font-size: 16px !important; }
.gp-cost .gp-value { color: #36d8b1; font-size: clamp(26px, 4vw, 38px); }
.gp-bar-label { color: #e8f1f6; display: flex; justify-content: space-between; gap: 10px; font-size: 13px; margin: 8px 0 6px; }
.gp-track { background: #28474a; height: 10px; border-radius: 99px; overflow: hidden; }
.gp-bar { height: 100%; border-radius: 99px; }
.gp-summary { margin: 12px 0 0; color: #b6c9d9; font-size: 13px; line-height: 1.5; }
.gp-link { color: #36d8b1 !important; }
#gp-filter { border-radius: 14px !important; }
#gp-apply { min-height: 43px; font-weight: 700 !important; }
@media(max-width: 730px) { .gradio-container { padding: 14px !important; } .gp-grid { grid-template-columns: repeat(2,minmax(0,1fr)); } .gp-cost { grid-template-columns: 1fr; } .gp-hero { padding: 20px; } }
@media(max-width: 380px) { .gp-grid { grid-template-columns: 1fr; } }
"""


def ensure_dataset():
    """Fetch the original UCI dataset if necessary, keeping TLS verification on."""
    if TXT_PATH.is_file():
        return
    DATA_DIR.mkdir(exist_ok=True)
    if not ZIP_PATH.is_file():
        print("Downloading dataset from UCI...", flush=True)
        temp = ZIP_PATH.with_suffix(".zip.part")
        try:
            urlretrieve(DATA_URL, temp)
            temp.replace(ZIP_PATH)
        finally:
            temp.unlink(missing_ok=True)
    print("Extracting dataset...", flush=True)
    with zipfile.ZipFile(ZIP_PATH) as archive:
        # Copy only the expected file, so no arbitrary archive paths are extracted.
        member = next((n for n in archive.namelist()
                       if n.rstrip('/').split('/')[-1] == TXT_PATH.name), None)
        if member is None:
            raise RuntimeError("The dataset archive does not contain the expected text file.")
        temp = TXT_PATH.with_suffix(".txt.part")
        try:
            with archive.open(member) as source, temp.open("wb") as destination:
                shutil.copyfileobj(source, destination)
            temp.replace(TXT_PATH)
        finally:
            temp.unlink(missing_ok=True)


def load_and_prepare_data():
    """Preserve the original missing-value, duplicate and time-feature logic."""
    ensure_dataset()
    df = pd.read_csv(TXT_PATH, sep=";", na_values="?", low_memory=False)
    df = df.dropna(subset=["Date", "Time", "Global_active_power"]).copy()
    numeric = ["Global_active_power", "Global_reactive_power", "Voltage",
               "Global_intensity", "Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]
    for column in numeric:
        df[column] = pd.to_numeric(df[column], errors="coerce")
        df[column] = df[column].fillna(df[column].median())
    df = df.drop_duplicates().drop_duplicates(subset=["Date", "Time"], keep="first")
    df = df[(df["Global_active_power"] >= 0) & (df["Global_intensity"] >= 0)
            & (df["Voltage"] > 0)].copy()
    df["datetime"] = pd.to_datetime(df["Date"] + " " + df["Time"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["datetime"]).sort_values("datetime").reset_index(drop=True)
    df["date_only"] = df["datetime"].dt.date
    df["hour"] = df["datetime"].dt.hour
    df["day_name"] = df["datetime"].dt.day_name()
    df["weekday"] = df["datetime"].dt.weekday
    df["is_weekend"] = df["weekday"].isin([5, 6])
    df["Power_Category"] = pd.Categorical(np.where(df["Global_active_power"] < 1, "Low",
                                      np.where(df["Global_active_power"] < 3, "Medium", "High")),
                                      categories=["Low", "Medium", "High"], ordered=True)
    if df.empty:
        raise RuntimeError("No valid electricity records were found in the dataset.")
    return df


def parse_date(value, label):
    try:
        return pd.Timestamp(date.fromisoformat(str(value).strip()))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Enter {label} in YYYY-MM-DD format, for example 2008-01-01.") from exc


def analyze(df, start, end, peak_rate, offpeak_rate, shift_pct):
    """Analyze a selected inclusive date range using the original peak-window formula."""
    start = parse_date(start, "a start date")
    end = parse_date(end, "an end date")
    if start > end:
        raise ValueError("Start date must be on or before end date.")
    try:
        peak_rate, offpeak_rate, shift_pct = map(float, (peak_rate, offpeak_rate, shift_pct))
    except (TypeError, ValueError) as exc:
        raise ValueError("Please enter valid numeric tariffs and a shift percentage.") from exc
    if not all(math.isfinite(x) for x in (peak_rate, offpeak_rate, shift_pct)):
        raise ValueError("Tariffs and shift percentage must be finite numbers.")
    if peak_rate < 0 or offpeak_rate < 0 or not 0 <= shift_pct <= 100:
        raise ValueError("Tariffs must be non-negative and the usage shift must be 0–100%.")
    selected = df[(df["datetime"] >= start) & (df["datetime"] < end + pd.Timedelta(days=1))]
    if selected.empty:
        raise ValueError("No records match this date range. Choose dates within the available dataset.")
    daily = selected.groupby("date_only")["Global_active_power"].sum() / 60
    hourly = selected.groupby("hour")["Global_active_power"].mean().sort_index()
    peak = int(hourly.idxmax())
    offpeak = int(hourly.idxmin())
    weekday = selected.loc[~selected["is_weekend"], "Global_active_power"].mean()
    weekend = selected.loc[selected["is_weekend"], "Global_active_power"].mean()
    categories = selected["Power_Category"].value_counts().reindex(["Low", "Medium", "High"], fill_value=0)
    peak_window = [(peak - 1) % 24, peak, (peak + 1) % 24]
    usage = selected.loc[selected["hour"].isin(peak_window), "Global_active_power"].sum() / 60
    shifted = usage * shift_pct / 100
    baseline = usage * peak_rate
    scenario = (usage - shifted) * peak_rate + shifted * offpeak_rate
    preview_cols = ["datetime", "Global_active_power", "Voltage", "Global_intensity", "Power_Category"]
    preview = selected[preview_cols].head(10).copy()
    preview["datetime"] = preview["datetime"].dt.strftime("%Y-%m-%d %H:%M:%S")
    preview["Power_Category"] = preview["Power_Category"].astype(str)
    preview = preview.rename(columns={"datetime": "Timestamp", "Global_active_power": "Active power (kW)",
                         "Voltage": "Voltage (V)", "Global_intensity": "Current (A)", "Power_Category": "Category"})
    return {"count": len(selected), "features": df.shape[1], "start": selected["datetime"].min(),
        "end": selected["datetime"].max(), "daily": daily, "hourly": hourly, "peak": peak, "offpeak": offpeak,
        "weekday": weekday, "weekend": weekend, "categories": categories, "peak_window": peak_window,
        "usage": float(usage), "baseline": float(baseline), "scenario": float(scenario),
        "saving": float(baseline - scenario), "shift_pct": shift_pct, "shifted": float(shifted),
        "peak_rate": peak_rate, "offpeak_rate": offpeak_rate, "preview": preview}


def hour_label(hour):
    return f"{hour % 12 or 12}:00 {'AM' if hour < 12 else 'PM'}"


def number_or_na(value):
    return f"{value:.2f} kW" if pd.notna(value) else "N/A"


def money(value):
    return f"{'−' if value < 0 else ''}₹{abs(value):,.2f}"


def card(label, value, note, accent=False):
    return (f'<div class="gp-card{" gp-accent" if accent else ""}">'
            f'<div class="gp-label">{html.escape(label)}</div><div class="gp-value">{html.escape(value)}</div>'
            f'<div class="gp-note">{html.escape(note)}</div></div>')


def metrics_html(a):
    start = a["start"].strftime("%d %b %Y")
    end = a["end"].strftime("%d %b %Y")
    cards = [card("Valid records", f'{a["count"]:,}', f'{a["features"]} processed features', True),
             card("Peak hour", hour_label(a["peak"]), "Highest average active power"),
             card("Off-peak hour", hour_label(a["offpeak"]), "Lowest average active power"),
             card("Weekday average", number_or_na(a["weekday"]), "Monday–Friday"),
             card("Weekend average", number_or_na(a["weekend"]), "Saturday–Sunday"),
             card("Most common category", str(a["categories"].idxmax()), "Low < 1 kW • Medium < 3 kW • High ≥ 3 kW")]
    largest = max(a["baseline"], a["scenario"], 1e-9)
    bars = []
    for name, value, color in [("All peak usage at peak rate", a["baseline"], AMBER),
                                 ("Simulated cost after shift", a["scenario"], TEAL)]:
        bars.append(f'<div class="gp-bar-label"><span>{name}</span><strong>{money(value)}</strong></div>'
                    f'<div class="gp-track"><div class="gp-bar" style="background:{color};width:{100 * value/largest:.2f}%"></div></div>')
    cost_title = "Estimated cost increase" if a["saving"] < 0 else "Illustrative potential savings"
    saving_display = money(abs(a["saving"]))
    summary = f"Analyzed {start} – {end}."
    if pd.notna(a["weekday"]) and pd.notna(a["weekend"]) and a["weekday"] > 0:
        diff = (a["weekend"] - a["weekday"]) / a["weekday"] * 100
        if abs(diff) >= .05:
            summary += f" Weekend average power is {abs(diff):.1f}% {'higher' if diff > 0 else 'lower'} than weekday average power."
        else:
            summary += " Weekday and weekend average power are approximately equal."
    return (f'<div class="gp-grid">{"".join(cards)}</div><div class="gp-cost"><div>'
            f'<h3>{cost_title}</h3><div class="gp-value">{saving_display}</div>'
            f'<div class="gp-note">At {a["shift_pct"]:g}% shift of {a["usage"]:,.2f} kWh in the three-hour peak window. '
            f'Rates: {money(a["peak_rate"])}/kWh peak · {money(a["offpeak_rate"])}/kWh off-peak.</div>'
            f'<div class="gp-note">Scenario only; assumes shifted usage can be moved without changing total energy. '
            f'Not actual or guaranteed bill savings.</div></div><div>{"".join(bars)}</div></div>'
            f'<p class="gp-summary">{html.escape(summary)}</p>')


def figure(ylabel=None):
    fig = Figure(figsize=(7.1, 3.6), facecolor=BG, layout="constrained")
    ax = fig.add_subplot(111)
    ax.set_facecolor(BG)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=.8)
    if ylabel:
        ax.set_ylabel(ylabel)
    return fig, ax


def make_charts(a):
    fig1, ax1 = figure("Recorded energy (kWh)")
    x = pd.to_datetime(a["daily"].index)
    y = a["daily"].values
    ax1.plot(x, y, color=TEAL, linewidth=1.5, marker="o" if len(x) == 1 else None)
    ax1.fill_between(x, y, color=TEAL, alpha=.12)
    locator = mdates.AutoDateLocator(minticks=3, maxticks=7)
    ax1.xaxis.set_major_locator(locator)
    ax1.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax1.set_ylim(bottom=0)
    ax1.margins(x=.025)

    fig2, ax2 = figure("Average active power (kW)")
    hourly = a["hourly"].reindex(range(24))
    ax2.plot(hourly.index, hourly.values, color=BLUE, linewidth=2, marker="o", markersize=3.8)
    for hour in a["peak_window"]:
        ax2.axvspan(hour-.5, hour+.5, color=AMBER, alpha=.13, linewidth=0)
    ax2.scatter([a["peak"]], [hourly.loc[a["peak"]]], color=AMBER, s=60, zorder=5, label="Peak")
    ax2.scatter([a["offpeak"]], [hourly.loc[a["offpeak"]]], color=TEAL, s=50, zorder=4, label="Off-peak")
    ax2.set_xlim(-.35, 23.35)
    ax2.set_xticks(range(0, 24, 3))
    ax2.set_xlabel("Hour of day (00–23)")
    ax2.set_ylim(bottom=0)
    ax2.legend(frameon=False, labelcolor=TEXT, fontsize=9, loc="best")

    fig3, ax3 = figure()
    ax3.grid(False)
    cats = a["categories"]
    nonzero = cats[cats > 0]
    colors = {"Low": TEAL, "Medium": BLUE, "High": AMBER}
    wedges, _ = ax3.pie(nonzero.values, colors=[colors[c] for c in nonzero.index], startangle=90,
                         wedgeprops={"width": .32, "edgecolor": BG, "linewidth": 2}, radius=1)
    ax3.text(0, .08, f'{a["count"]:,}', color=TEXT, ha="center", fontsize=13, fontweight="bold")
    ax3.text(0, -.13, "Records", color=MUTED, ha="center", fontsize=9)
    labels = [f"{c}  {100 * v / a['count']:.1f}%" for c, v in nonzero.items()]
    ax3.legend(wedges, labels, loc="center left", bbox_to_anchor=(.93,.5), frameon=False, labelcolor=TEXT, fontsize=10)

    fig4, ax4 = figure()
    names = ["Weekday", "Weekend"]
    values = [a["weekday"], a["weekend"]]
    finite = [v for v in values if pd.notna(v)]
    xmax = max(finite + [1])
    for i, (value, color) in enumerate(zip(values, [BLUE, TEAL])):
        if pd.notna(value):
            ax4.barh(i, value, height=.46, color=color)
            ax4.text(value + xmax*.045, i, f"{value:.2f} kW", va="center", color=TEXT, fontsize=10)
        else:
            ax4.text(xmax*.03, i, "No records", va="center", color=MUTED, fontsize=10)
    ax4.set_yticks([0, 1], names)
    ax4.invert_yaxis()
    ax4.set_xlim(0, xmax*1.36)
    ax4.set_xlabel("Average active power (kW)")
    ax4.grid(False)
    ax4.xaxis.grid(True, color=GRID, linewidth=.8)
    ax4.xaxis.set_major_locator(MaxNLocator(nbins=5))
    return fig1, fig2, fig3, fig4


def build_dashboard(df):
    import gradio as gr

    start = df["datetime"].min().date().isoformat()
    end = df["datetime"].max().date().isoformat()
    theme = gr.themes.Soft(primary_hue="teal", neutral_hue="slate")
    major = int(gr.__version__.split(".")[0])
    # Gradio 6 moved app-level CSS and theme from Blocks to launch().
    style = {"theme": theme, "css": CSS}
    blocks_style = {} if major >= 6 else style
    launch_style = style if major >= 6 else {}

    def update(from_date, to_date, peak_cost, offpeak_cost, shift):
        try:
            a = analyze(df, from_date, to_date, peak_cost, offpeak_cost, shift)
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc
        return (metrics_html(a), *make_charts(a), a["preview"])

    with gr.Blocks(title="GridPulse | Electricity Consumption Analytics", **blocks_style) as demo:
        gr.HTML(f"""<header class="gp-hero"><div><h1><span>⚡</span> GridPulse</h1>
            <p>Electricity consumption analytics · Explore usage, peak demand and tariff scenarios.</p></div>
            <div class="gp-source">UCI household electricity dataset<br>{start} — {end}</div></header>""", elem_id="gp-header")
        gr.Markdown("### Analysis settings\nSelect a date range and adjust the assumed electricity tariffs. Dates use YYYY-MM-DD.")
        with gr.Group(elem_id="gp-filter"):
            with gr.Row():
                from_date = gr.Textbox(value=start, label="Start date", scale=1)
                to_date = gr.Textbox(value=end, label="End date", scale=1)
                peak_cost = gr.Number(value=8, label="Peak tariff (₹/kWh)", scale=1)
                offpeak_cost = gr.Number(value=5, label="Off-peak tariff (₹/kWh)", scale=1)
            with gr.Row():
                shift = gr.Slider(minimum=0, maximum=100, step=5, value=100,
                                label="Simulated peak-window usage shifted (%)", scale=4)
                apply = gr.Button("Apply filters", variant="primary", elem_id="gp-apply", scale=1)
        summary = gr.HTML(elem_id="gp-metrics")
        gr.Markdown("## Consumption patterns\nThe daily trend sums observed one-minute records; hourly comparisons report average active power.")
        with gr.Row():
         with gr.Column():
          gr.Markdown("### Daily electricity consumption")
          daily = gr.Plot(show_label=False)

         with gr.Column():
          gr.Markdown("### Average consumption by hour")
          hourly = gr.Plot(show_label=False)

        with gr.Row():
         with gr.Column():
          gr.Markdown("### Power category distribution")
          distribution = gr.Plot(show_label=False)

          with gr.Column():
           gr.Markdown("### Weekday vs weekend")
           weekday = gr.Plot(show_label=False)
        gr.Markdown("## Processed data preview\nFirst ten valid records in the selected date range.")
        preview = gr.Dataframe(interactive=False, label="Data preview", wrap=True)
        gr.Markdown("Data: [UCI Individual Household Electric Power Consumption dataset](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption). "
                    "This educational dashboard uses historical data from one household; costs are simulated using configurable rates, not verified local tariffs.")
        inputs = [from_date, to_date, peak_cost, offpeak_cost, shift]
        outputs = [summary, daily, hourly, distribution, weekday, preview]
        apply.click(fn=update, inputs=inputs, outputs=outputs)
        demo.load(fn=update, inputs=inputs, outputs=outputs)
    return demo, launch_style


if __name__ == "__main__":
    print("Preparing electricity data...", flush=True)
    data = load_and_prepare_data()
    application, options = build_dashboard(data)
    application.launch(server_name=os.environ.get("HOST", "127.0.0.1"),
                       server_port=int(os.environ.get("PORT", "7860")), **options)
