"""Self-contained HTML summary (tables + embedded PNGs)."""

import base64
import datetime
import html
import os

import numpy as np
import pandas as pd

from . import config as C

CSS = """
body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;color:#191919;max-width:1180px;
     margin:24px auto;padding:0 18px;font-size:14px;line-height:1.45}
h1{font-size:22px;margin-bottom:2px} h2{font-size:18px;margin-top:36px;border-bottom:1px solid #e3e3e3;
padding-bottom:4px} h3{font-size:15px;margin-top:22px} .muted{color:#666}
table{border-collapse:collapse;font-size:12px;margin:8px 0 14px 0;font-variant-numeric:tabular-nums}
th,td{padding:3px 8px;border-bottom:1px solid #eee;text-align:right;white-space:nowrap}
th{background:#f6f6f6;text-align:center} td:first-child,th:first-child{text-align:left}
td.flag{background:#fde7d9;font-weight:600} td.sig{background:#dbe9fa}
.scroll{overflow-x:auto} img{max-width:100%;margin:6px 0 16px 0;border:1px solid #f0f0f0}
.note{margin:2px 0} .warning{color:#a34700} nav a{margin-right:12px}
details{margin:6px 0} summary{cursor:pointer;color:#257de0}
"""


def _fmt(v):
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return "" if np.isnan(v) else ("inf" if v > 0 else "-inf")
        if v != 0 and (abs(v) < 0.001 or abs(v) >= 1e5):
            return f"{v:.2e}"
        if float(v).is_integer() and abs(v) < 1e5:
            return f"{int(v)}"
        return f"{v:.3f}"
    return html.escape(str(v))


def table(df, max_rows=60, smd_cols=None, p_cols=None):
    if df is None or len(df) == 0:
        return "<p class='muted'>(empty)</p>"
    df = df.head(max_rows)
    smd_cols = smd_cols if smd_cols is not None else [c for c in df.columns if "smd" in str(c).lower()]
    p_cols = p_cols if p_cols is not None else [c for c in df.columns if str(c).endswith("_p")]
    out = ["<div class='scroll'><table><thead><tr>"]
    out += [f"<th>{html.escape(str(c))}</th>" for c in df.columns]
    out.append("</tr></thead><tbody>")
    for _, r in df.iterrows():
        out.append("<tr>")
        for c in df.columns:
            v = r[c]
            cls = ""
            try:
                fv = float(v)
                if c in smd_cols and np.isfinite(fv) and abs(fv) > C.SMD_THRESHOLD:
                    cls = " class='flag'"
                elif c in p_cols and np.isfinite(fv) and fv < 0.05:
                    cls = " class='sig'"
            except (TypeError, ValueError):
                pass
            out.append(f"<td{cls}>{_fmt(v)}</td>")
        out.append("</tr>")
    out.append("</tbody></table></div>")
    return "".join(out)


def img(path):
    if not path or not os.path.exists(path):
        return ""
    with open(path, "rb") as f:
        b = base64.b64encode(f.read()).decode()
    return f"<img src='data:image/png;base64,{b}' alt='{html.escape(os.path.basename(path))}'>"


def overview(tables):
    pool, m = tables["pool"], tables["matched"]
    rows = []
    for split in C.SPLITS:
        p = pool if split == "all" else pool[pool[C.SPLIT] == split]
        mm = m if split == "all" else m[m[C.SPLIT] == split]
        rows.append({"split": split,
                     "pool subjects": len(p),
                     "pool: cases": int((p["is_case"] == 1).sum()),
                     "pool: potential controls": int((p["is_case"] == 0).sum()),
                     "pool: from unmatched file": int((p["source"] == "unmatched").sum()),
                     "matched sets": mm[C.SET].nunique(),
                     "control rows": int((mm[C.CASE] == 0).sum()),
                     "distinct controls": mm.loc[mm[C.CASE] == 0, C.PID].nunique(),
                     "control rows with PD": int(((mm[C.CASE] == 0) & (mm[C.PD] == 1)).sum()),
                     "at_least control rows": int(((mm[C.CASE] == 0) & (mm[C.AT_LEAST] == 1)).sum())})
    return pd.DataFrame(rows)


def build(tables, res, out_dir, paths):
    b, a, pdv, ob, it = res["balance"], res["balance"]["age"], res["pd"], res["obs"], res["integrity"]
    cf = res.get("cohort")
    h = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Matching EDA</title><style>{CSS}</style>"
         "</head><body>",
         "<h1>PD case-control matching: exploratory data analysis</h1>",
         f"<p class='muted'><b>Time axis: {html.escape(tables.get('time_axis', 'case_dt'))}</b>. "
         f"Generated {datetime.datetime.now():%Y-%m-%d %H:%M}. Inputs: "
         + ", ".join(html.escape(os.path.basename(str(v))) for v in paths.values() if v) + "</p>",
         "<nav><a href='#notes'>Notes</a><a href='#cohort'>Cohort</a><a href='#integrity'>Integrity</a><a href='#balance'>Covariates</a>"
         "<a href='#age'>Age per q</a><a href='#pd'>PD development</a><a href='#obs'>Observation pattern</a></nav>",
         "<p class='muted'>Conventions: <b>before matching</b> = cases vs every other subject of the matched + "
         "unmatched pool (one row per subject). <b>After matching</b> = cases vs matched controls, controls "
         f"weighted 1/k within their set so each set counts once. SMD cells with |SMD| &gt; {C.SMD_THRESHOLD} "
         "are shaded orange; p &lt; 0.05 shaded blue. Within-set tests: CMH stratified by set (binary), paired "
         "case minus mean-of-controls differences with Wilcoxon signed-rank (continuous). "
         "Pre-diagnosis = wave dated before the case's diagnosis.</p>",
         "<h2 id='notes'>Data notes</h2>"]
    for level, msg in tables["notes"]:
        h.append(f"<p class='note {level}'>[{level}] {html.escape(msg)}</p>")
    h += ["<h3>Overview</h3>", table(overview(tables))]

    if cf is not None:
        h += ["<h2 id='cohort'>0. Cohort selection</h2>",
              f"<p class='muted'>From final_table_with_all_info; PD status from {html.escape(cf['pd_source'])}. "
              "Step 4 applies to the subjects left after step 2; rempli_seulq11 / q12 NaN count as 9.</p>",
              table(cf["flow"]), "<h3>aexclure vs prevalent cases (cas_prev_dg1)</h3>",
              table(cf["aexclure_vs_prevalent"]), "<h3>Consistency with the matched / unmatched files</h3>",
              table(cf["checks"])]
    h += ["<h2 id='integrity'>1. Integrity and matching quality</h2>", table(it["checks"]),
          "<h3>Matching ratio</h3>", table(it["ratio"]), img(it["figures"]["ratio"]),
          "<h3>Agreement with the case on the matching rules (control rows)</h3>",
          "<p class='muted'>Expected: etudegp/profq2 'same' = 1, relative_age within tolerance = 1 "
          "(lateralite is not a matching variable: its agreement is shown for information); "
          "strict controls (at_least=0) have an identical pre-diagnosis rempli pattern, at_least controls a "
          "superset.</p>", table(it["exactness"])]

    smd_view = b["summary"]
    h += ["<h2 id='balance'>2. Covariate balance before vs after matching</h2>", img(b["figures"]["love"]),
          table(smd_view, max_rows=200),
          "<details><summary>Per-split balance (all views)</summary>",
          table(b["table"][b["table"]["split"] != "all"].drop(columns=["imbalanced"]), max_rows=1000),
          "</details>", img(b["figures"].get("categorical")), img(b["figures"].get("continuous"))]

    at = a["table"].pivot_table(index="q", columns=["scope", "view"], values="smd", aggfunc="first")
    order = [(s_, v) for s_ in ("all", "pre_dx", "post_dx")
             for v in ("pre", "post", "post_observed", "post_grid", "post_usable") if (s_, v) in at.columns]
    at = at[order]
    at.columns = [f"smd {s_}: {v}" for s_, v in at.columns]
    at = at.reset_index()
    h += ["<h2 id='age'>3. Age at each questionnaire</h2>", img(a["figures"]["smd"]), table(at),
          "<p class='muted'>Columns: scope (all waves / waves before / after the case's diagnosis) and "
          "view (pre = before matching; post = after matching; observed / grid / usable = only waves "
          "with a filled questionnaire / grid file / usable image). 'Before matching' exists only for "
          "all waves: potential controls have no diagnosis date.</p>",
          img(a["figures"]["box"]), "<h3>Within-set age difference (case - mean of its controls)</h3>",
          img(a["figures"]["within"]), table(a["within"], max_rows=120),
          "<h3>Timing relative to the case's diagnosis</h3>", img(b["tbd"]["figures"]["tbd"]),
          table(b["tbd"]["table"], max_rows=40)]

    s = pdv["summary"]
    cov = pdv["coverage"].pivot_table(index="measure", columns="years_before_dx", values="share_cases",
                                      aggfunc="first", observed=False).reset_index()
    h += ["<h2 id='pd'>4. PD development (cases)</h2>", img(pdv["figures"]["hist"]),
          table(s[s["split"] == "all"].drop(columns="split"), max_rows=60),
          "<details><summary>Same, per split</summary>", table(s[s["split"] != "all"], max_rows=300),
          "</details>", img(pdv["figures"]["interval"]),
          "<h3>Prodromal coverage (share of cases with at least one observation in the window)</h3>",
          img(pdv["figures"]["coverage"]), table(cov),
          "<h3>PD subjects used as controls (diagnosed after the case)</h3>",
          table(pd.DataFrame([pdv["future"]]).T.reset_index().set_axis(["statistic", "value"], axis=1)),
          img(pdv["figures"].get("future"))]

    f = ob["funnel"]
    fp = f[f["scope"] == "pre_dx"]
    fdiff = fp.pivot_table(index="q", columns="measure", values="diff", aggfunc="first").reset_index()
    fpv = fp.pivot_table(index="q", columns="measure", values="cmh_p", aggfunc="first").reset_index()
    fpv.columns = ["q"] + [f"{c}_p" for c in fpv.columns[1:]]
    h += ["<h2 id='obs'>5. Observation pattern</h2>", img(ob["figures"]["funnel"]),
          "<h3>Case minus control proportion per q (pre-diagnosis waves)</h3>", table(fdiff),
          "<details><summary>CMH p-values (stratified by matched set)</summary>", table(fpv), "</details>",
          "<h3>Per-subject counts: cases vs matched controls</h3>",
          "<p class='muted'>n_*_pre = waves before the case's diagnosis; helped_q12 = q12 not filled alone. "
          "Strict controls (at_least=0) share the case's pre-diagnosis rempli pattern; at_least controls may "
          "have filled more waves. Grid / usable counts and chunks are not controlled by the matching.</p>", table(ob["counts"]),
          img(ob["figures"]["heatmap"]), img(ob["figures"]["classes"]), table(ob["classes"])]
    for k, t in ob["top"].items():
        h += [f"<h3>Most frequent {k.replace('_', ' ')}s (q1 ... q13)</h3>", table(t)]
    if ob.get("chunks") is not None:
        h += ["<h3>Text chunks per usable image</h3>", img(ob["figures"]["chunks"]), table(ob["chunks"])]
    h += ["<h2 id='columns'>Columns used</h2>",
          "<p class='muted'>Also saved as columns_used.log / columns_used.csv next to this report.</p>",
          table(tables["provenance"].frame(), max_rows=500)]
    h += ["<p class='muted'>All tables are also saved as CSV in the <code>tables/</code> folder and all "
          "figures as PNG in <code>figures/</code>.</p></body></html>"]
    path = os.path.join(out_dir, "matching_eda_summary.html")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(x for x in h if x))
    return path
