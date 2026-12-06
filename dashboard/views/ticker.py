"""Ticker view: what the crowd and the trusted authors said, the model's
probability against its confidence band, the price, and what happened next,
for one ticker at one 2022 date. The model selector switches every number on
the page between the logistic regression (the thesis trust model, default)
and the random forest. Model inputs use only data before the replay date;
everything after it is explicitly labeled as revealed by the replay."""

import datetime as dt

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import common as c

H_MAIN = 20   # the project's main horizon; everything except the model box uses it
DEFAULT_TICKER = "AAPL"
DEFAULT_DATE = dt.date(2022, 6, 23)


def _rgba(hex_color, alpha):
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"


def _default_call_date(sd, tick, prefix):
    if tick == DEFAULT_TICKER:
        return DEFAULT_DATE
    tc = sd[(sd.ticker == tick) & (sd[f"{prefix}call_20"] != 0)]
    if len(tc):
        return tc.loc[tc.post_count.idxmax()].date.date()
    return dt.date(2022, 7, 1)


def _mark_replay(fig, day):
    # dashed viewing-date line only; the revealed region carries no fill
    fig.add_vline(x=day, line=dict(color=c.C["ice"], width=1.4, dash="dash"))
    fig.add_annotation(x=day, y=0.97, yref="paper", text="replay date ",
                       showarrow=False, xanchor="right",
                       font=dict(size=12, color=c.C["ice"]))


def render():
    px = c.prices()
    sig = c.series()
    sd = c.stockdays()
    bands = c.bands()

    with st.sidebar:
        group = st.selectbox("Group", ["Busy 300", "Quiet 554"])
        pool = sorted(sig[sig.group == group].ticker.unique())
        if DEFAULT_TICKER in pool:
            default = DEFAULT_TICKER
        else:
            counts = sig[sig.group == group].groupby("ticker").post_count.sum()
            default = counts.idxmax() if len(counts) else pool[0]
        tick = st.selectbox("Ticker", pool, index=pool.index(default))
        mname, M = c.model_picker()
        picked = st.date_input("Replay date (2022)",
                               value=_default_call_date(sd, default, M["prefix"]),
                               min_value=dt.date(2022, 1, 1),
                               max_value=dt.date(2022, 12, 30))
        back = st.selectbox("Window: trading days back (forward is 30)",
                            [30, 60, 90], index=1)
    P, NT = M["prefix"], M["nt_prefix"]
    cell = "power300" if group == "Busy 300" else "thin"

    tpx = px[px.ticker == tick].sort_values("date").reset_index(drop=True)
    days2022 = tpx[(tpx.date >= "2022-01-01") & (tpx.date < "2023-01-01")].date
    picked_ts = pd.Timestamp(picked)
    valid = days2022[days2022 <= picked_ts]
    day = (valid.max() if len(valid) else days2022.min())
    snapped = day != picked_ts
    quarter = f"{day.year} Q{(day.month + 2) // 3}"

    c.page_setup("Ticker view", f"{tick} &middot; {day.date()} &middot; {mname}")
    c.title(f"{tick} · {group}")
    if snapped:
        c.note(f"{picked} is not a trading day for {tick}; snapped to the "
               f"previous trading day, <em>{day.date()}</em>.")
    c.note(f"Replay date <em>{day.date()}</em>. Model on screen: "
           f"<em>{M['label']}</em>. Everything left of the replay date was "
           "available to the model; everything after it is revealed by the "
           "replay and labeled as such.")

    row = sd[(sd.ticker == tick) & (sd.date == day)]
    row = row.iloc[0] if len(row) else None
    tsig = sig[(sig.ticker == tick) & (sig.date <= day)]
    dsig = tsig[tsig.date == day]
    dsig = dsig.iloc[0] if len(dsig) else None

    # the back/30-after window every chart shares
    i = int(tpx.index[tpx.date == day][0])
    lo_i, hi_i = max(0, i - (back - 1)), min(len(tpx), i + 31)
    win2 = tpx.iloc[lo_i:hi_i]
    after_end = win2.date.max()
    wtxt = f"{back} trading days before the replay date and 30 after"

    # ---- four tiles ---------------------------------------------------------
    posts = int(dsig.post_count) if dsig is not None else 0
    med = tsig.post_count.tail(60).median() if len(tsig) else np.nan
    ratio = posts / med if pd.notna(med) and med > 0 else np.nan
    call = int(row[f"{P}call_20"]) if row is not None else 0
    call_val, call_tone = (("Yes, UP", "up") if call == 1 else
                           ("Yes, DOWN", "down") if call == -1 else
                           ("No call", "dim"))
    c.stat_row([
        c.stat(f"{posts:,}", "Posts today",
               (f"{ratio:.1f}x normal (trailing 60-post-day median {med:,.0f})"
                if pd.notna(ratio) else "no posting history yet")),
        c.stat(c.fmt_pct(dsig.bull_share) if dsig is not None else "n/a",
               "Crowd bullish share", "all posts, equal weight, this day"),
        c.stat((f"{100 * dsig.spread:+.1f} pts" if dsig is not None
                and pd.notna(dsig.spread) else "n/a"),
               "Trust spread", "trusted minus untrusted bullish share"
               + ("" if dsig is not None and pd.notna(dsig.spread)
                  else " &middot; not an active day"), "amber"),
        c.stat(call_val, "Confident call today?",
               f"20 days, {mname.lower()}, top-10% band, {group} &middot; "
               "see Call cards", f"{call_tone} txt"),
    ])

    # ---- chart 1: sentiment -------------------------------------------------
    c.head("What the crowd and the trusted authors said")
    wsig = sig[(sig.ticker == tick) & (sig.date >= win2.date.min())
               & (sig.date <= after_end)]
    fig = go.Figure()
    fig.add_scatter(x=wsig.date, y=wsig.bull_share, name="Everyone  ",
                    line=dict(color=c.C["crowd"], width=1.9))
    fig.add_scatter(x=wsig.date, y=wsig.top_share, name="Most accurate third  ",
                    line=dict(color=c.C["trusted"], width=1.6), connectgaps=False)
    fig.add_scatter(x=wsig.date, y=wsig.bot_share, name="Least accurate third  ",
                    line=dict(color=c.C["untrusted"], width=1.6, dash="dash"),
                    connectgaps=False)
    _mark_replay(fig, day)
    fig.update_yaxes(tickformat=".0%", title_text="bullish share",
                     title_font=dict(size=12))
    c.show(fig, height=340)
    c.note("The crowd and trusted lines sit almost on top of each other: the "
           "most accurate third is mostly the same people as the crowd. The "
           "information is the gap to the least accurate third, on active days; "
           f"tier lines break where the day is not active. {wtxt}; everything "
           f"after {day.date()} is revealed by the replay. Tier lines are "
           "per-day averages over that tier's posts and can touch 0% or 100% "
           "on days when the tier posted only a handful of times.")
    c.definition(c.ACTIVE_DAY_DEF)

    # ---- probability vs band series (used by the panel or the merged chart) -
    tsd = sd[sd.ticker == tick].set_index("date").sort_index()
    wdates = win2.date
    probs = tsd[f"{P}prob_20"].reindex(wdates)
    calls20 = tsd[f"{P}call_20"].reindex(wdates).fillna(0).astype(int)
    up20 = tsd["up_20"].reindex(wdates)
    bq = bands[(bands.cell == cell) & (bands.horizon == 20)
               & (bands.arm == M["band_arm"])].set_index("round")
    qkey = wdates.dt.year.astype(str) + "-" + \
        ((wdates.dt.month - 1) // 3 * 3 + 1).astype(str).str.zfill(2) + "-01"
    blo = qkey.map(bq.lo).to_numpy()
    bhi = qkey.map(bq.hi).to_numpy()
    band_caption = (
        "The model speaks only when its probability leaves the band. The "
        "band is set from the previous quarter's probabilities. "
        f"{mname}, 20-day horizon, {group}, {wtxt}; the probability line "
        "breaks where the day is not active. Days before January 2022 have "
        "no band: the replay covers 2022.")

    def band_traces(fig, row=None, markers=True):
        kw = dict(row=row, col=1) if row else {}
        edge = dict(width=1, shape="hv", color=_rgba(c.C["amber"], 0.55),
                    dash="dot")
        fig.add_scatter(x=wdates, y=bhi, mode="lines", line=edge,
                        showlegend=False, hoverinfo="skip", **kw)
        fig.add_scatter(x=wdates, y=blo, mode="lines", line=edge,
                        fill="tonexty",
                        fillcolor=_rgba(c.C["amber"], 0.10), showlegend=False,
                        hoverinfo="skip", **kw)
        # the daily probability; only days that leave the band become calls,
        # and those carry the bold triangles
        fig.add_scatter(x=wdates, y=probs,
                        line=dict(color=c.C["amber"], width=1.5),
                        connectgaps=False, showlegend=False,
                        customdata=win2.close.to_numpy(),
                        hovertemplate=("%{x|%b %d, %Y}<br>chance of UP in 20 "
                                       "days: %{y:.1%}<br>close: "
                                       "%{customdata:.2f}<extra></extra>"),
                        **kw)
        mcall = calls20 != 0
        if markers and mcall.any():
            ok = (calls20[mcall] == 1) == (up20[mcall] == 1)
            fig.add_scatter(
                x=wdates[mcall.to_numpy()], y=probs[mcall.to_numpy()],
                mode="markers", showlegend=False,
                marker=dict(symbol=np.where(calls20[mcall] == 1, "triangle-up",
                                            "triangle-down"),
                            size=11, color=np.where(ok, c.C["up"], c.C["down"]),
                            line=dict(width=1, color=c.C["surface"])),
                hovertext=[
                    f"{d.date()}: confident {'UP' if cl == 1 else 'DOWN'} call"
                    f"<br>close {cp:.2f}; resolved {pd.Timestamp(rd).date()} "
                    f"({c.fmt_ret(fr)}): {'correct' if o else 'wrong'}"
                    for d, cl, o, cp, rd, fr in zip(
                        wdates[mcall.to_numpy()], calls20[mcall], ok,
                        win2.close.to_numpy()[mcall.to_numpy()],
                        tsd["res_date_20"].reindex(wdates)[mcall.to_numpy()],
                        tsd["fwd_ret_20"].reindex(wdates)[mcall.to_numpy()])],
                hoverinfo="text", **kw)

    # ---- price chart with the probability and its band merged in ------------
    c.head("Model probability and confident calls")
    # two panels on one date axis: the model's probability with its no-call
    # band, and posts. The price is in the hover and in the replay card below.
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        row_heights=[0.78, 0.22], vertical_spacing=0.05)
    band_traces(fig, row=1, markers=True)
    fig.update_yaxes(tickformat=".0%", title_text="P(up), 20 days",
                     title_font=dict(size=12), row=1, col=1)
    calls = sd[(sd.ticker == tick) & (sd[f"{P}call_20"] != 0)
               & (sd.date >= win2.date.min()) & (sd.date <= after_end)]
    wp = sig[(sig.ticker == tick) & (sig.date >= win2.date.min())
             & (sig.date <= after_end)]
    fig.add_bar(x=wp.date, y=wp.post_count, marker=dict(color=c.C["rule"]),
                showlegend=False, row=2, col=1)
    _mark_replay(fig, day)   # after all traces, so the line spans every axis
    fig.add_annotation(
        x=0, y=1.13, xref="paper", yref="paper", xanchor="left", showarrow=False,
        text=(f"<span style='color:{c.C['up']}'>&#9650;</span> UP call &nbsp; "
              f"<span style='color:{c.C['up']}'>&#9660;</span> DOWN call  ·  "
              f"<span style='color:{c.C['up']}'>green</span> right, "
              f"<span style='color:{c.C['down']}'>red</span> wrong  ·  "
              "line = the model's daily chance of UP, "
              "shaded band = no-call zone  ·  hover for the price"),
        font=dict(size=11.5, color=c.C["dim"]))
    if after_end > day:
        fig.add_annotation(x=after_end, y=1.05, yref="paper",
                           text="Revealed by the replay; the model never saw this.",
                           showarrow=False, font=dict(size=11.5, color=c.C["dim"]),
                           xanchor="right")
    fig.update_yaxes(title_text="posts", title_font=dict(size=12), row=2, col=1)
    fig.update_layout(margin=dict(t=68))
    c.show(fig, height=430)
    n_scored = int(sd[(sd.ticker == tick) & (sd.date >= win2.date.min())
                      & (sd.date <= after_end)
                      & sd[f"{P}prob_20"].notna()].shape[0])
    c.note("The line is the model's daily probability that the stock is "
           "higher in 20 trading days, with the shaded no-call band. Most days "
           "the line stays inside the band and the model says nothing; a "
           "triangle appears only on a day the line leaves the band. Hover any "
           "day for its closing price, and any triangle for how the call "
           "resolved. Bottom panel: posts per day.")
    c.note("Each triangle sits on the day a confident 20-day call was made: "
           "pointing up for an UP call, down for a DOWN call. Green means the "
           "price proved that call right 20 trading days after it was made; "
           "red means it proved wrong. Hover a triangle for its resolution "
           f"date. Window: {wtxt}. "
           f"The {mname.lower()} scored {n_scored} active days of {tick} in "
           f"this window but called only the {len(calls)} whose probability "
           "crossed the top-10% band; being choosy is what the headline "
           "accuracy is conditioned on. The replay covers 2022, so days "
           "before January 2022 can carry no calls.")
    c.note("The dashed line marks the viewing date, not a training split: "
           "models train once per quarter, on data resolved before that "
           "quarter.")
    c.note(band_caption)

    # ---- what happened next -------------------------------------------------
    j = i + H_MAIN
    if j < len(tpx):
        p0, p1 = tpx.close.iloc[i], tpx.close.iloc[j]
        rd = tpx.date.iloc[j].date()
        ret = p1 / p0 - 1
        word, wcls = ("rose", "up-word") if ret >= 0 else ("fell", "down-word")
        if call:
            ok = (call == 1) == (ret > 0)
            call_txt = (f" The confident <b>{'UP' if call == 1 else 'DOWN'}</b> "
                        f"call the {mname.lower()} made on this day was "
                        f"<b>{'right' if ok else 'wrong'}</b>.")
        else:
            call_txt = (f" The {mname.lower()} made no confident call on "
                        "this day.")
        st.markdown(
            f'<div class="tl-reveal"><span class="tag">Revealed by the replay</span>'
            f'From <span class="num">{p0:,.2f}</span> on {day.date()}, the price '
            f'<span class="{wcls}">{word} {abs(ret):.1%}</span> to '
            f'<span class="num">{p1:,.2f}</span> by {rd}, 20 trading days later.'
            f'{call_txt}</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="tl-reveal"><span class="tag">Revealed by the replay'
                    '</span>The 20-day horizon for this date resolves beyond the '
                    'price data in the extract.</div>', unsafe_allow_html=True)

    # ---- model box ----------------------------------------------------------
    c.head("Model probability of a rise (replayed, not live)")
    hz = st.radio("Horizon", [20, 3, 1], key="hz",
                  horizontal=True, format_func=lambda h: f"{h} day" + ("s" if h > 1 else ""))
    p_sys = row.get(f"{P}prob_{hz}") if row is not None else np.nan
    p_nt = row.get(f"{NT}prob_{hz}") if row is not None else np.nan
    if pd.notna(p_sys):
        rnd = str(row.cutoff.date())

        def band_of(arm):
            m = bands[(bands.cell == cell) & (bands.horizon == hz)
                      & (bands.arm == arm) & (bands["round"] == rnd)]
            return m.iloc[0] if len(m) else None

        def verdict(p, b):
            if b is None or pd.isna(p):
                return "No call: no band for this quarter", "dim"
            if p > b.hi:
                return "Call UP", "up"
            if p < b.lo:
                return "Call DOWN", "down"
            return "No call: inside the band", "dim"

        b_sys, b_nt = band_of(M["band_arm"]), band_of(M["nt_band_arm"])
        v_sys, t_sys = verdict(p_sys, b_sys)
        v_nt, t_nt = verdict(p_nt, b_nt)
        if b_sys is not None:
            nt_part = (f"; the no-trust twin has its own band "
                       f"({b_nt.lo:.1%} / {b_nt.hi:.1%})." if b_nt is not None
                       else ".")
            c.note(f"Confidence band this quarter (set by last quarter's "
                   f"probabilities): call DOWN below <em>{b_sys.lo:.1%}</em>, "
                   f"call UP above <em>{b_sys.hi:.1%}</em>. {group}, "
                   f"{hz}-day horizon, {mname.lower()}{nt_part}")
        c.stat_row([
            c.stat(c.fmt_pct(p_sys) +
                   f'<div class="verdict {t_sys}">{v_sys}</div>',
                   "System, with trust",
                   f"{M['label']}; all inputs, {group}, trained on data "
                   f"resolved before {quarter}", "amber"),
            c.stat(c.fmt_pct(p_nt) +
                   f'<div class="verdict {t_nt}">{v_nt}</div>',
                   "Same day, no trust",
                   "same model, trust inputs removed; judged against its own band",
                   "dim"),
        ])
        c.note(f"The same model with the trust inputs removed said "
               f"<em>{c.fmt_pct(p_nt)}</em>. The crowd bullish share this day was "
               f"{c.fmt_pct(dsig.bull_share) if dsig is not None else 'n/a'}. "
               "The tiles, charts and the panel above stay at 20 days, the "
               "project's main horizon; this toggle changes only this box.")
    else:
        c.note(f"No model output for {tick} on {day.date()}: not an active day "
               "(or missing features), so the evaluation made no call here.")

    # ---- base rate, one sentence -------------------------------------------
    base = tpx.close.shift(-H_MAIN) / tpx.close - 1
    res = tpx.date.shift(-H_MAIN)
    start120 = tpx[tpx.date <= day].date.tail(120).min()
    mbase = (tpx.date <= day) & (tpx.date >= start120) & (res <= day)
    if mbase.sum():
        r = (base[mbase] > 0).mean()
        c.note(f"Over the past 120 sessions this stock was higher 20 trading "
               f"days later <em>{r:.0%}</em> of the time (the {int(mbase.sum())} "
               f"days whose horizon resolved before {day.date()}). Historical "
               "base rate, not a prediction.")

    c.footline(f"{tick} &middot; {group} &middot; {M['label']} &middot; "
               "20-day horizon except where the model box says otherwise")
