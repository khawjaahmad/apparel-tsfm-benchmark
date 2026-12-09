"""Build monthly export series (read in US$ thousand, saved in US$ million) from Pakistan Bureau of Statistics monthly export statements.

Each PBS statement reports a month, the previous month (revised) and the same month a year earlier.
We keep, for every month, the most final figure available: previous-month (revised) > current (provisional) > year-ago.
If PBS changes its website, `--snapshot` uses the copy shipped in data/snapshot/.
"""
import os, re, sys, glob, shutil, subprocess, requests, pdfplumber, numpy as np, pandas as pd
from config import RAW, PROCESSED, SNAPSHOT

PAGE = "https://www.pbs.gov.pk/external-trade-statistics/"
MONTHS = {m: i for i, m in enumerate(["JANUARY", "FEBRUARY", "MARCH", "APRIL", "MAY", "JUNE", "JULY", "AUGUST",
                                      "SEPTEMBER", "OCTOBER", "NOVEMBER", "DECEMBER"], 1)}
ITEMS = {"Total exports": (r"G\s*R\s*A\s*N\s*D", False), "Textile group": (r"TEXTILE GROUP", False),
         "Knitwear": (r"KNITWEAR", True), "Readymade garments": (r"READYMADE GARMENTS", True),
         "Bed wear": (r"BED WEAR", True), "Towels": (r"TOWELS", True),
         "Cotton cloth": (r"COTTON CLOTH", True), "Cotton yarn": (r"COTTON YARN", True)}
out_csv = PROCESSED / "pbs_monthly.csv"
if "--snapshot" in sys.argv:
    pd.read_csv(SNAPSHOT / "pbs_monthly.csv").to_csv(out_csv, index=False); print("copied snapshot"); sys.exit()

raw_dir = RAW / "pbs"; raw_dir.mkdir(parents=True, exist_ok=True)
html = requests.get(PAGE, timeout=60).text
links = sorted(set(re.findall(r'href="([^"]+/(?:EXPORT|Export)[_-][^"]+\.(?:pdf|xlsx))"', html)))
links = [u for u in links if "countries" not in u.lower()]
for u in links:
    f = raw_dir / u.rsplit("/", 1)[1]
    if not f.exists():
        r = requests.get(u, timeout=120)
        if r.ok and r.content[:4] in (b"%PDF", b"PK\x03\x04"): f.write_bytes(r.content)
print("files:", len(list(raw_dir.iterdir())))

rows = []
def add(src, y, m, item, vals):
    p = pd.Period(year=y, month=m, freq="M")
    for per, v, kind in zip((p, p - 1, p - 12), vals, ("current", "previous", "last_year")):
        if v is not None and not pd.isna(v):
            rows.append(dict(series=item, month=str(per), usd_thousand=float(v), kind=kind, src=src))
nums = lambda s: [float(t.replace(",", "")) for t in re.findall(r"-?\d[\d,]*\.?\d*", s)]
for f in sorted(raw_dir.glob("*.pdf")):
    if shutil.which("pdftotext") and not os.environ.get("FORCE_PDFPLUMBER"):  # poppler gives the cleanest layout
        txt = subprocess.run(["pdftotext", "-layout", str(f), "-"], capture_output=True, text=True).stdout
    else:
        with pdfplumber.open(f) as pdf:
            txt = "\n".join(p.extract_text(layout=True) or "" for p in pdf.pages[:3])
    mt = re.search(r"DURING THE MONTH OF\s+([A-Z]+),\s*(\d{4})", txt)
    if not mt: print("skip", f.name); continue
    y, m = int(mt.group(2)), MONTHS[mt.group(1)]
    for item, (rx, hasq) in ITEMS.items():
        line = next((l for l in txt.splitlines() if re.search(rx, l)), None)
        if line is None: print("missing", item, f.name); continue
        body = re.sub(r"^\D*?(?=\s\d)", "", line[re.search(rx, line).end():])
        if not hasq:  # pdfplumber sometimes splits a leading digit off a value ("6 42,273" -> "642,273")
            body = re.sub(r"(?<![\d,.])(\d{1,2}) (\d{1,2},\d{3})", lambda mm: mm.group(1) + mm.group(2) if len(mm.group(1) + mm.group(2).split(",")[0]) <= 3 else mm.group(0), body)
        n = nums(body)
        add(f.name, y, m, item, [n[2], n[5], n[8]] if hasq else [n[1], n[3], n[5]])
for f in sorted(raw_dir.glob("*.xlsx")):
    df = pd.read_excel(f, header=None)
    mt = re.search(r"MONTH OF\s+([A-Z]+)\s*,?\s*(\d{4})", str(df.iloc[0, 0]).upper())
    if not mt: print("skip", f.name); continue
    y, m = int(mt.group(2)), MONTHS[mt.group(1)]
    lab = df[1].astype(str)
    for item, (rx, _) in ITEMS.items():
        idx = lab[lab.str.contains(rx, regex=True)].index
        if len(idx): add(f.name, y, m, item, [pd.to_numeric(df.loc[idx[0], c], errors="coerce") for c in (5, 8, 11)])
raw = pd.DataFrame(rows)
raw["pri"] = raw["kind"].map({"previous": 0, "current": 1, "last_year": 2})
best = raw.sort_values(["series", "month", "pri"]).groupby(["series", "month"]).first().reset_index()
wide = best.pivot(index="month", columns="series", values="usd_thousand").sort_index()
assert not wide.isna().any().any(), "gaps in the monthly series"
long = wide.reset_index().melt("month", var_name="id", value_name="usd_thousand")
long["timestamp"] = pd.PeriodIndex(long["month"], freq="M").to_timestamp()
long["target"] = long["usd_thousand"] / 1000.0   # US$ million
long[["id", "timestamp", "target"]].sort_values(["id", "timestamp"]).to_csv(out_csv, index=False)
raw.drop(columns="pri").to_csv(PROCESSED / "pbs_extraction_log.csv", index=False)
print("months:", wide.index.min(), "to", wide.index.max(), "| series:", list(wide.columns))
