"""Rainfall Data Analyser (single file).

Install once:  python -m pip install pandas matplotlib
Run:           python rainfall_app.py
"""
import io
import json
import random
import re
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
import numpy as np
import pandas as pd


# ==================== CALCULATIONS ====================
MONSOON_MONTHS = [6, 7, 8, 9]  # June to September (south-west monsoon)
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def load_csv(text):
    """Read CSV text with columns: district, year, month, rainfall_mm."""
    df = pd.read_csv(io.StringIO(text.lstrip("﻿")))
    df.columns = [c.strip().lower() for c in df.columns]
    needed = ["district", "year", "month", "rainfall_mm"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError("Missing column(s): " + ", ".join(missing))
    df = df[needed].copy()
    if df.empty:
        raise ValueError("The file has no data rows.")

    def month_number(value):
        key = str(value).strip().lower()
        for number, name in enumerate(MONTHS, start=1):
            if key.startswith(name.lower()):
                return number
        return pd.to_numeric(key, errors="coerce")

    df["month"] = df["month"].map(month_number)
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df["rainfall_mm"] = pd.to_numeric(df["rainfall_mm"], errors="coerce")

    bad = (df.isna().any(axis=1)
           | ~df["month"].isin(range(1, 13))
           | (df["year"] % 1 != 0)
           | ~np.isfinite(df["rainfall_mm"])
           | (df["rainfall_mm"] < 0))
    if bad.any():
        rows = ", ".join(str(i + 2) for i in df.index[bad][:5])
        raise ValueError(f"Blank or invalid values on line(s): {rows}")

    df["district"] = df["district"].astype(str).str.strip()
    df["district"] = df["district"].map(lambda s: re.sub(r"\s+", " ", s).title())
    df[["year", "month"]] = df[["year", "month"]].astype(int)
    if df.duplicated(["district", "year", "month"]).any():
        raise ValueError("Some district/year/month rows appear more than once.")
    return df


def complete_years(df):
    """Keep only district-years that have all 12 months."""
    count = df.groupby(["district", "year"])["month"].transform("count")
    return df[count == 12]


def analyse(df, district="All"):
    full = complete_years(df)
    if full.empty:
        raise ValueError("Need at least one district with all 12 months of a year.")

    # District ranking: average yearly rainfall
    totals = full.groupby(["district", "year"])["rainfall_mm"].sum()
    ranking = totals.groupby("district").mean().sort_values(ascending=False)

    chosen = full if district == "All" else full[full["district"] == district]
    if chosen.empty:
        raise ValueError(f"{district} has no complete year of data.")

    # For "All", each value is the average across districts
    per_year = chosen.groupby(["district", "year"])["rainfall_mm"].sum()
    yearly = per_year.groupby("year").mean()
    monthly = (chosen.groupby("month")["rainfall_mm"].mean()
               .reindex(range(1, 13), fill_value=0))

    total = chosen["rainfall_mm"].sum()
    monsoon = chosen[chosen["month"].isin(MONSOON_MONTHS)]["rainfall_mm"].sum()

    slope = None
    if len(yearly) >= 3:
        slope = float(np.polyfit(yearly.index, yearly.values, 1)[0])

    return {
        "yearly": yearly,
        "monthly": monthly,
        "ranking": ranking,
        "average": float(yearly.mean()),
        "monsoon_share": float(100 * monsoon / total) if total else 0.0,
        "slope": slope,
        "skipped_rows": len(df) - len(full),
    }

# ==================== DISTRICT LOCATIONS ====================
COORDS = {
    "Adilabad": (19.67, 78.53), "Bhadradri Kothagudem": (17.55, 80.62),
    "Hanumakonda": (18.01, 79.56), "Hyderabad": (17.39, 78.49),
    "Jagtial": (18.79, 78.91), "Jangaon": (17.72, 79.15),
    "Jayashankar Bhupalpally": (18.43, 79.86), "Jogulamba Gadwal": (16.23, 77.80),
    "Kamareddy": (18.32, 78.34), "Karimnagar": (18.44, 79.13),
    "Khammam": (17.25, 80.15), "Kumuram Bheem Asifabad": (19.36, 79.28),
    "Mahabubabad": (17.60, 80.00), "Mahabubnagar": (16.74, 77.99),
    "Mancherial": (18.87, 79.46), "Medak": (18.05, 78.26),
    "Medchal-Malkajgiri": (17.54, 78.57), "Mulugu": (18.19, 79.94),
    "Nagarkurnool": (16.48, 78.31), "Nalgonda": (17.05, 79.27),
    "Narayanpet": (16.74, 77.50), "Nirmal": (19.10, 78.34),
    "Nizamabad": (18.67, 78.09), "Peddapalli": (18.61, 79.37),
    "Rajanna Sircilla": (18.39, 78.81), "Rangareddy": (17.25, 78.39),
    "Sangareddy": (17.62, 78.09), "Siddipet": (18.10, 78.85),
    "Suryapet": (17.14, 79.62), "Vikarabad": (17.34, 77.90),
    "Wanaparthy": (16.36, 78.06), "Warangal": (17.97, 79.60),
    "Yadadri Bhuvanagiri": (17.51, 78.89),
}


def _key(name):
    return "".join(ch for ch in name.lower() if ch.isalnum())


_LOOKUP = {_key(name): position for name, position in COORDS.items()}


def find_district(name):
    """Return (lat, lon) ignoring spaces, hyphens and capitals, else None."""
    return _LOOKUP.get(_key(name))

# ==================== SAMPLE DATA ====================
def make_sample():
    """MADE-UP rainfall numbers, only for testing the app."""
    base_mm = [6, 7, 12, 22, 30, 150, 260, 230, 170, 95, 20, 5]
    rng = random.Random(7)
    lines = ["district,year,month,rainfall_mm"]
    for district, (lat, lon) in COORDS.items():
        local = 1 + 0.12 * (lat - 17.8) + 0.07 * (lon - 78.9)
        for year in range(2015, 2025):
            wet = rng.uniform(0.75, 1.3)
            for month, base in enumerate(base_mm, start=1):
                value = base * local * wet * rng.uniform(0.6, 1.4)
                lines.append(f"{district},{year},{month},{value:.1f}")
    return "\n".join(lines)

# ==================== WEB PAGE ====================
PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Rainfall Data Analyser</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
 * { box-sizing: border-box; }
 body { margin:0; font-family: system-ui, "Segoe UI", sans-serif; background:#f2f5f8; color:#1c2b39; }
 header { background:#14486f; color:#fff; padding:18px 24px; }
 header h1 { margin:0; font-size:22px; } header p { margin:4px 0 0; opacity:.8; }
 main { max-width:1150px; margin:auto; padding:18px; }
 .box { background:#fff; border-radius:10px; padding:16px; box-shadow:0 1px 4px #0001; min-width:0; }
 .controls { display:flex; flex-wrap:wrap; gap:16px; align-items:center; }
 select, button, input { font:inherit; } button { padding:6px 12px; cursor:pointer; }
 .cards { display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:12px; margin:14px 0; }
 .card small { color:#617587; } .card b { display:block; font-size:22px; margin-top:4px; }
 .two { display:grid; grid-template-columns:repeat(auto-fit,minmax(330px,1fr)); gap:14px; margin-bottom:14px; }
 h2 { font-size:15px; margin:0 0 10px; } svg { max-width:100%; height:auto; }
 #map { height:430px; background:#eef3f7; }
 .scroll { max-height:430px; overflow:auto; }
 table { width:100%; border-collapse:collapse; } td, th { padding:5px 8px; border-bottom:1px solid #e5ebf0; text-align:left; }
 #message { color:#a12a1d; margin:10px 0 0; } #note { color:#8a5a00; }
</style>
</head>
<body>
<header><h1>Rainfall Data Analyser</h1><p>Rainfall trends in Telangana districts</p></header>
<main>
 <div class="box">
  <div class="controls">
   <label>Load CSV <input type="file" id="file" accept=".csv"></label>
   <button id="sample">Use sample data</button>
   <label>District <select id="district"><option value="All">All districts (average)</option></select></label>
  </div>
  <p id="message"></p><div id="note"></div>
 </div>
 <div id="results" hidden>
  <div class="cards">
   <div class="box card"><small>Average yearly rainfall</small><b id="average"></b></div>
   <div class="box card"><small>Monsoon share (Jun-Sep)</small><b id="monsoon"></b></div>
   <div class="box card"><small>Trend per year</small><b id="slope"></b></div>
   <div class="box card"><small>Wettest district</small><b id="wettest"></b></div>
   <div class="box card"><small>Driest district</small><b id="driest"></b></div>
  </div>
  <div class="two">
   <div class="box"><h2>Yearly totals and trend</h2><div id="trend"></div></div>
   <div class="box"><h2>Average by month (dark = monsoon)</h2><div id="monthly"></div></div>
  </div>
  <div class="two">
   <div class="box"><h2>District map (bigger, darker circle = more rain)</h2><div id="map"></div></div>
   <div class="box"><h2>District ranking</h2><div class="scroll"><table id="ranking"></table></div></div>
  </div>
  <div class="box"><h2>Yearly totals</h2><table id="yearly"></table></div>
 </div>
</main>
<script>
const $ = id => document.getElementById(id);
let csvText = "", isSample = false, map, layer;

$("file").onchange = async e => {
  const file = e.target.files[0];
  if (!file) return;
  csvText = await file.text(); isSample = false; $("district").value = "All"; update();
};
$("sample").onclick = async () => {
  csvText = await (await fetch("/sample")).text(); isSample = true;
  $("file").value = ""; $("district").value = "All"; update();
};
$("district").onchange = update;

async function update() {
  if (!csvText) return;
  const district = $("district").value;
  const response = await fetch("/analyse", {method:"POST", body:JSON.stringify({csv:csvText, district})});
  const d = await response.json();
  $("message").textContent = d.error || "";
  if (d.error) { $("results").hidden = true; $("note").textContent = ""; return; }
  $("results").hidden = false;

  $("district").replaceChildren(new Option("All districts (average)", "All"),
                                ...d.districts.map(n => new Option(n, n)));
  $("district").value = district;
  let note = isSample ? "SAMPLE DATA: these numbers are made up for testing." : "";
  if (d.skipped) note += ` ${d.skipped} rows from incomplete years were left out.`;
  $("note").textContent = note;

  $("average").textContent = d.average + " mm";
  $("monsoon").textContent = d.monsoon + " %";
  $("slope").textContent = d.slope === null ? "Need 3+ years" : (d.slope > 0 ? "+" : "") + d.slope + " mm";
  $("wettest").textContent = `${d.wettest.name} (${d.wettest.mm} mm)`;
  $("driest").textContent = `${d.driest.name} (${d.driest.mm} mm)`;
  $("trend").innerHTML = d.trend_svg;
  $("monthly").innerHTML = d.monthly_svg;
  fillTable($("ranking"), ["Rank", "District", "Avg mm/year"], d.ranking.map((r, i) => [i + 1, r.name, r.mm]));
  fillTable($("yearly"), ["Year", "Total (mm)"], d.yearly);
  drawMap(d.ranking, district);
}

function fillTable(table, head, rows) {
  table.replaceChildren();
  [head, ...rows].forEach((row, i) => {
    const tr = table.insertRow();
    row.forEach(value => {
      const cell = document.createElement(i ? "td" : "th");
      cell.textContent = value; tr.appendChild(cell);
    });
  });
}

function drawMap(ranking, selected) {
  const points = ranking.filter(r => r.lat !== null);
  const max = Math.max(...points.map(r => r.mm)), min = Math.min(...points.map(r => r.mm));
  const scale = r => max === min ? 0.5 : (r.mm - min) / (max - min);
  const style = r => ({radius: 5 + 11 * scale(r), color: r.name === selected ? "#d9741e" : "#14486f",
    weight: r.name === selected ? 4 : 1, fillColor: `hsl(208,70%,${82 - 55 * scale(r)}%)`, fillOpacity: .9});
  const label = r => `${r.name}: ${r.mm} mm`;

  if (!window.L) return drawOfflineMap(points, style, label);
  if (!map) {
    map = L.map("map").setView([17.9, 79.0], 7);
    L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png",
                {attribution: "&copy; OpenStreetMap contributors"}).addTo(map);
    layer = L.layerGroup().addTo(map);
  }
  map.invalidateSize();
  layer.clearLayers();
  points.forEach(r => {
    const text = document.createElement("span"); text.textContent = label(r);
    L.circleMarker([r.lat, r.lon], style(r)).bindTooltip(text).addTo(layer);
  });
}

// Used when there is no internet: plots the districts by latitude and longitude
function drawOfflineMap(points, style, label) {
  const NS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", "0 0 450 430");
  svg.style.cssText = "width:100%;height:100%";
  points.forEach(r => {
    const s = style(r), dot = document.createElementNS(NS, "circle");
    const values = {cx: 25 + (r.lon - 77.2) * 108, cy: 405 - (r.lat - 16) * 102, r: s.radius,
                    fill: s.fillColor, stroke: s.color, "stroke-width": s.weight};
    for (const [k, v] of Object.entries(values)) dot.setAttribute(k, v);
    const title = document.createElementNS(NS, "title"); title.textContent = label(r);
    dot.appendChild(title); svg.appendChild(dot);
  });
  $("map").replaceChildren(svg);
}
</script>
</body>
</html>
"""

# ==================== CHARTS AND SERVER ====================
PORT = 8000
BLUE, LIGHT, ORANGE = "#1f6fb2", "#a9cbe8", "#d9741e"


def to_svg(fig):
    buffer = io.StringIO()
    fig.savefig(buffer, format="svg", bbox_inches="tight")
    svg = buffer.getvalue()
    return svg[svg.index("<svg"):]


def new_chart():
    fig = Figure(figsize=(6.4, 3.4))
    ax = fig.subplots()
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylabel("Rainfall (mm)")
    return fig, ax


def trend_chart(result):
    fig, ax = new_chart()
    yearly = result["yearly"]
    years = list(yearly.index)
    ax.bar(years, yearly.values, color=LIGHT, label="Yearly total")
    ax.plot(years, yearly.values, color=BLUE, marker="o")
    if result["slope"] is not None:
        line = result["average"] + result["slope"] * (yearly.index - yearly.index.to_series().mean())
        ax.plot(years, line, color=ORANGE, linestyle="--", label="Trend line")
    ax.set_xticks(years)
    ax.tick_params(axis="x", rotation=45)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2)
    return to_svg(fig)


def monthly_chart(result):
    fig, ax = new_chart()
    colors = [BLUE if m in MONSOON_MONTHS else LIGHT for m in range(1, 13)]
    ax.bar(MONTHS, result["monthly"].values, color=colors)
    return to_svg(fig)


def build_report(csv_text, district):
    df = load_csv(csv_text)
    r = analyse(df, district)
    ranking = []
    for name, mm in r["ranking"].items():
        position = find_district(name)
        ranking.append({"name": name, "mm": round(float(mm)),
                        "lat": position[0] if position else None,
                        "lon": position[1] if position else None})
    return {
        "districts": sorted(df["district"].unique()),
        "average": round(r["average"]),
        "monsoon": round(r["monsoon_share"], 1),
        "slope": None if r["slope"] is None else round(r["slope"], 1),
        "wettest": ranking[0],
        "driest": ranking[-1],
        "ranking": ranking,
        "yearly": [[int(y), round(float(v))] for y, v in r["yearly"].items()],
        "skipped": r["skipped_rows"],
        "trend_svg": trend_chart(r),
        "monthly_svg": monthly_chart(r),
    }


class Handler(BaseHTTPRequestHandler):
    def send(self, status, body, kind):
        self.send_response(status)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            self.send(200, PAGE.encode(), "text/html")
        elif self.path == "/sample":
            self.send(200, make_sample().encode(), "text/csv")
        else:
            self.send(404, b"Not found", "text/plain")

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(length))
            reply, status = build_report(data["csv"], data.get("district", "All")), 200
        except Exception as error:  # show the problem on the page
            reply, status = {"error": str(error)}, 400
        self.send(status, json.dumps(reply).encode(), "application/json")

    def log_message(self, *args):
        pass  # keep the terminal quiet


if __name__ == "__main__":
    url = f"http://127.0.0.1:{PORT}"
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Rainfall Data Analyser running at {url}  (Ctrl+C to stop)")
    threading.Timer(1, webbrowser.open, [url]).start()
    server.serve_forever()
