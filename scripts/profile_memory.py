"""
profile_memory.py (25 September 2026)

Memory profiling harness for the TrustLens expansion pipeline, written for
the Performance Testing assignment. It runs the real pipeline scripts, one
lifecycle stage at a time, while measuring memory. It never writes into the
repo's artifacts or databases: every output goes to perf_sandbox/, which
ignores itself in git.

Lifecycle stages
    labels       build_labels.py on one archive file (2022 Q1, about 137 MB)
                 for all 854 expansion tickers, into a scratch database
    signals      expansion_signals.py, as committed, all 16 quarters, reading
                 trustlens_expansion.db
    signals_lean the same stage with the memory fix: compact column types and
                 no per-group Python function (see LEAN below)
    grid         expansion_grid.py for logistic and random forest, Quiet 554,
                 20 days

Controls (nothing is believed until these pass)
    signals       output must equal the committed expansion_signals.csv.gz
    signals_lean  output must equal the committed file too (same rows, values
                  within 1e-9)
    grid          AUC per round must equal the committed expansion_grid.csv

Measurement
    - psutil samples the process memory (RSS) every 0.05 s in a background
      thread; the timeline goes to perf_sandbox/<stage>_rss.csv and the
      peak to perf_sandbox/perf_summary.csv
    - run the same command under mprof for the profiler's own graph:
          python -m mprof run -o perf_sandbox/mprof_signals.dat scripts/profile_memory.py --stage signals
          python -m mprof plot perf_sandbox/mprof_signals.dat -o perf_sandbox/mprof_signals.png
    - --lines wraps the stage's heaviest function with memory_profiler's
      line-by-line report (slow, so use it with --cutoffs 1)
    - --plot draws the before and after comparison from the saved timelines

Setup once:  pip install memory_profiler psutil
"""
import argparse
import shutil
import sqlite3
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
SCRIPTS = REPO / "scripts"
ART = REPO / "artifacts"
EXP_DB = REPO / "trustlens_expansion.db"
ARCHIVE = REPO / "data" / "symbol_sentiments"
SANDBOX = REPO / "perf_sandbox"
SB_ART = SANDBOX / "artifacts"
sys.path.insert(0, str(SCRIPTS))


# ---------------------------------------------------------------- measuring

class Sampler:
    """Samples this process's resident memory (RSS) in a background thread."""

    def __init__(self, stage, every=0.05):
        import psutil
        self.proc = psutil.Process()
        self.stage, self.every = stage, every
        self.rows, self.marks = [], []
        self._stop = threading.Event()
        self.t0 = time.time()

    def mark(self, label):
        self.marks.append((round(time.time() - self.t0, 2), label))

    def _run(self):
        while not self._stop.is_set():
            self.rows.append((round(time.time() - self.t0, 3),
                              self.proc.memory_info().rss / 2**20))
            time.sleep(self.every)

    def __enter__(self):
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self.th.join()
        tl = pd.DataFrame(self.rows, columns=["secs", "rss_mb"])
        tl.to_csv(SANDBOX / f"{self.stage}_rss.csv", index=False)
        pd.DataFrame(self.marks, columns=["secs", "label"]).to_csv(
            SANDBOX / f"{self.stage}_marks.csv", index=False)
        self.peak = tl.rss_mb.max()
        self.start = tl.rss_mb.iloc[0]
        self.secs = tl.secs.iloc[-1]


def record(stage, s, note):
    path = SANDBOX / "perf_summary.csv"
    row = pd.DataFrame([dict(stage=stage, when=time.strftime("%Y-%m-%d %H:%M"),
                             start_mb=round(s.start), peak_mb=round(s.peak),
                             added_mb=round(s.peak - s.start),
                             secs=round(s.secs, 1), note=note)])
    old = pd.read_csv(path) if path.exists() else None
    pd.concat([old, row] if old is not None else [row]).to_csv(path, index=False)
    print(f"\n[{stage}] start {s.start:,.0f} MB, peak {s.peak:,.0f} MB, "
          f"added {s.peak - s.start:,.0f} MB, {s.secs:,.0f} s. {note}")


LINE_STREAM = None


def line_profile(fn):
    """memory_profiler's line-by-line report, printed and also saved to
    perf_sandbox/<stage>_lines.txt"""
    from memory_profiler import profile

    class Tee:
        def write(self, text):
            sys.stdout.write(text)
            LINE_STREAM.write(text)
            LINE_STREAM.flush()

        def flush(self):
            sys.stdout.flush()
    return profile(fn, stream=Tee(), precision=1)


def run_main(module, argv):
    old = sys.argv
    sys.argv = argv
    try:
        module.main()
    finally:
        sys.argv = old


def sandbox():
    SANDBOX.mkdir(exist_ok=True)
    SB_ART.mkdir(exist_ok=True)
    (SANDBOX / ".gitignore").write_text("*\n")
    try:
        import platform
        vers = [f"python {platform.python_version()}", f"pandas {pd.__version__}",
                f"numpy {np.__version__}", f"sqlite {sqlite3.sqlite_version}",
                f"os {platform.platform()}"]
        for mod in ("sklearn", "psutil", "memory_profiler", "pyarrow"):
            try:
                vers.append(f"{mod} {__import__(mod).__version__}")
            except Exception:
                pass
        (SANDBOX / "env.txt").write_text("\n".join(vers) + "\n")
    except Exception:
        pass


# ---------------------------------------------------------------- the fix

def one_cutoff_lean(conn, cutoff, es):
    """Same numbers as expansion_signals.one_cutoff, less memory.

    What changed, and why:
      1. sentiment is turned into a 0/1 flag inside SQLite, so the text
         column 'Bullish'/'Bearish' is never loaded into Python
      2. the quarter is read in chunks of 500,000 rows, and ticker and date
         become category columns (a small integer per row plus one lookup
         table) as each chunk arrives, so the text is never held all at once
      3. the weighted bullish share is computed with column sums, not a
         Python function called once per ticker-day
    """
    from pandas.api.types import union_categoricals
    t0 = time.time()
    trust = pd.read_sql_query(
        "SELECT user_id, SUM(hit) s, COUNT(*) n FROM message_labels "
        "WHERE target_date < ? GROUP BY user_id HAVING n >= ?",
        conn, params=[cutoff, es.MIN_CALLS])
    trust["score"] = trust.s / trust.n
    lo, hi = trust.score.quantile([1 / 3, 2 / 3])
    smap = trust.set_index("user_id").score

    parts = []
    for ch in pd.read_sql_query(
            "SELECT ticker, reference_date d, user_id, "
            "CASE WHEN sentiment = 'Bullish' THEN 1 ELSE 0 END bull "
            "FROM message_labels WHERE reference_date >= ? AND reference_date < ?",
            conn, params=[cutoff, es.END[cutoff]], chunksize=500_000):
        parts.append(pd.DataFrame({
            "ticker": ch.ticker.astype("category"),
            "d": ch.d.astype("category"),
            "user_id": ch.user_id.to_numpy(np.int64),
            "bull": ch.bull.to_numpy(np.int8)}))
    q = pd.DataFrame({
        "ticker": union_categoricals([p.ticker for p in parts]),
        "d": union_categoricals([p.d for p in parts]),
        "user_id": np.concatenate([p.user_id.to_numpy() for p in parts]),
        "bull": np.concatenate([p.bull.to_numpy() for p in parts])})
    del parts
    q["score"] = q.user_id.map(smap)
    q["w"] = q.score.fillna(0.5)
    q["wb"] = q.w * q.bull
    q["top"] = q.score > hi
    q["bot"] = q.score <= lo

    g = q.groupby(["ticker", "d"], sort=False, observed=True)
    day = g.agg(post_count=("bull", "size"), bull_share=("bull", "mean"),
                scored_count=("score", "count"),
                top_n=("top", "sum"), bot_n=("bot", "sum"),
                wb=("wb", "sum"), wsum=("w", "sum"))
    day["scored_share"] = day.scored_count / day.post_count
    day["w_share"] = np.where(day.wsum > 0, day.wb / day.wsum.where(day.wsum > 0),
                              day.bull_share)
    day = day.drop(columns=["wb", "wsum"])
    day["top_share"] = q[q.top].groupby(["ticker", "d"], observed=True).bull.mean()
    day["bot_share"] = q[q.bot].groupby(["ticker", "d"], observed=True).bull.mean()
    day = day.reset_index()
    day["ticker"] = day.ticker.astype(str)
    day["d"] = day.d.astype(str)
    day["cutoff"] = cutoff
    cols = ["ticker", "d", "post_count", "bull_share", "scored_count", "top_n",
            "bot_n", "scored_share", "w_share", "top_share", "bot_share", "cutoff"]
    print(f"  {cutoff}: {len(trust)} scored authors, tercile edges "
          f"{lo:.3f}/{hi:.3f}, {len(day)} ticker-days, {time.time()-t0:.0f}s", flush=True)
    return day[cols]


def compare_signals(path, cutoffs):
    new = pd.read_csv(path)
    ref = pd.read_csv(ART / "expansion_signals.csv.gz")
    ref = ref[ref.cutoff.isin(cutoffs)]
    key = ["cutoff", "ticker", "d"]
    if len(new) != len(ref):
        return f"CONTROL FAILED: {len(new)} rows vs {len(ref)} committed"
    m = new.merge(ref, on=key, suffixes=("", "_ref"), how="outer", indicator=True)
    if (m._merge != "both").any():
        return f"CONTROL FAILED: {(m._merge != 'both').sum()} rows do not line up"
    worst = 0.0
    for c in ["post_count", "bull_share", "scored_count", "top_n", "bot_n",
              "scored_share", "w_share", "top_share", "bot_share"]:
        a, b = m[c].to_numpy(float), m[c + "_ref"].to_numpy(float)
        if not np.array_equal(np.isnan(a), np.isnan(b)):
            return f"CONTROL FAILED: missing values differ in {c}"
        ok = ~np.isnan(a)
        worst = max(worst, float(np.abs(a[ok] - b[ok]).max()) if ok.any() else 0.0)
    if worst > 1e-9:
        return f"CONTROL FAILED: largest difference {worst:.2e}"
    return f"control passed: {len(new):,} rows match the committed file (largest difference {worst:.1e})"


# ---------------------------------------------------------------- stages

def stage_labels(args, s):
    import build_labels as bl
    tick_file = ART / "expansion_tickers.txt"
    tickers = [t.strip().upper() for t in open(tick_file) if t.strip()]
    db = SANDBOX / "labels_scratch.db"
    for p in (db, Path(str(db) + "-wal"), Path(str(db) + "-shm")):
        if p.exists():
            p.unlink()
    s.mark("copy prices")
    c = sqlite3.connect(db)
    c.execute("ATTACH DATABASE ? AS src", (str(EXP_DB),))
    c.execute("CREATE TABLE technical_features AS SELECT * FROM src.technical_features "
              "WHERE ticker IN (%s)" % ",".join("?" * len(tickers)), tickers)
    c.execute("CREATE INDEX ix_tf ON technical_features(ticker, date)")
    c.commit()
    c.execute("DETACH DATABASE src")
    c.close()
    arch = SANDBOX / "archive"
    arch.mkdir(exist_ok=True)
    src = ARCHIVE / args.archive_file
    if not (arch / src.name).exists():
        shutil.copy2(src, arch / src.name)
    s.mark("label build")
    if args.lines:
        bl.process_file = line_profile(bl.process_file)
    run_main(bl, ["build_labels.py", "--tickers-file", str(tick_file),
                  "--start", "2018-01-01", "--end", "2022-12-31",
                  "--db-path", str(db), "--archive-dir", str(arch), "--limit-files", "1"])
    n = sqlite3.connect(db).execute("SELECT COUNT(*) FROM message_labels").fetchone()[0]
    return f"{args.archive_file}: {n:,} labels written to the scratch database"


def stage_signals(args, s, lean=False):
    import expansion_signals as es
    if args.quarter:
        cutoffs = [args.quarter]
    else:
        cutoffs = es.CUTOFFS[-args.cutoffs:] if args.cutoffs else list(es.CUTOFFS)
    es.CUTOFFS = cutoffs
    out = SB_ART / ("expansion_signals_lean.csv.gz" if lean else "expansion_signals.csv.gz")
    es.OUT = out
    if lean:
        fn = line_profile(one_cutoff_lean) if args.lines else one_cutoff_lean
        base = lambda conn, c: fn(conn, c, es)
    else:
        base = line_profile(es.one_cutoff) if args.lines else es.one_cutoff

    def marked(conn, c):
        s.mark(c)
        return base(conn, c)
    es.one_cutoff = marked
    s.mark("controls")
    run_main(es, ["expansion_signals.py", "--db-path", str(EXP_DB)])
    s.mark("done")
    return compare_signals(out, cutoffs)


def stage_grid(args, s):
    import expansion_grid as eg
    for f in ("expansion_signals.csv.gz", "expansion_power300.txt", "expansion_thin_band.txt"):
        shutil.copy2(ART / f, SB_ART / f)
    eg.ART = SB_ART
    if args.lines:
        eg.build_panel = line_profile(eg.build_panel)
    real_run_cell = eg.run_cell

    def marked(p, name, *a):
        s.mark(f"train {name}")
        return real_run_cell(p, name, *a)
    eg.run_cell = marked
    s.mark("load panel")
    run_main(eg, ["expansion_grid.py", "--models", args.models, "--cells", args.cells,
                  "--horizons", args.horizons])
    new = pd.read_csv(SB_ART / "expansion_grid.csv")
    ref = pd.read_csv(ART / "expansion_grid.csv")
    key = ["cell", "horizon", "arm", "model", "round"]
    m = new.merge(ref, on=key, suffixes=("", "_ref"))
    if len(m) != len(new):
        return f"CONTROL FAILED: only {len(m)} of {len(new)} rows found in the committed grid"
    worst = float((m.auc - m.auc_ref).abs().max())
    status = "control passed" if worst < 1e-9 else "CONTROL FAILED"
    return f"{status}: {len(new)} model fits, AUC equals the committed grid (largest difference {worst:.1e})"


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pairs = [("signals", "Signal build, as committed"),
             ("signals_lean", "Signal build, after the fix")]
    have = [(k, t) for k, t in pairs if (SANDBOX / f"{k}_rss.csv").exists()]
    if not have:
        sys.exit("run --stage signals and --stage signals_lean first")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for (k, title), col in zip(have, ["#b5523b", "#2e6f95"]):
        tl = pd.read_csv(SANDBOX / f"{k}_rss.csv")
        ax.plot(tl.secs / 60, tl.rss_mb / 1024, color=col, lw=1.4,
                label=f"{title}: peak {tl.rss_mb.max()/1024:.2f} GB")
    ax.set_xlabel("minutes since start")
    ax.set_ylabel("process memory (GB)")
    ax.set_title("expansion_signals.py memory over the run, 16 quarters")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    out = SANDBOX / "signals_before_after.png"
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["labels", "signals", "signals_lean", "grid"])
    ap.add_argument("--plot", action="store_true", help="draw the before and after chart")
    ap.add_argument("--lines", action="store_true",
                    help="line-by-line memory report for the stage's main function")
    ap.add_argument("--cutoffs", type=int, default=0,
                    help="signals stages: only the last N quarters (0 = all 16)")
    ap.add_argument("--quarter", default="",
                    help="signals stages: run one quarter only, e.g. 2021-01-01 (the peak)")
    ap.add_argument("--archive-file", default="symbol_sentiments_25.csv")
    ap.add_argument("--models", default="logistic,rf")
    ap.add_argument("--cells", default="thin")
    ap.add_argument("--horizons", default="20")
    args = ap.parse_args()
    sandbox()
    if args.plot:
        plot()
        return
    if not args.stage:
        ap.error("give --stage or --plot")
    name = args.stage + ("_lines" if args.lines else "") + (f"_{args.quarter}" if args.quarter else "")
    global LINE_STREAM
    if args.lines:
        LINE_STREAM = open(SANDBOX / f"{name}.txt", "w", encoding="utf-8")
    with Sampler(name) as s:
        if args.stage == "labels":
            note = stage_labels(args, s)
        elif args.stage == "grid":
            note = stage_grid(args, s)
        else:
            note = stage_signals(args, s, lean=args.stage == "signals_lean")
    record(name, s, note)


if __name__ == "__main__":
    main()
