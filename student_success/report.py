"""Self-contained, printable HTML report (open in a browser and choose Print, Save as PDF)."""

from __future__ import annotations

import html
from datetime import datetime

import pandas as pd

from . import config
from .i18n import RTL


def build_html(out: pd.DataFrame, week: int, tr, lang: str, course: str | None = None, top_n: int = 25) -> str:
    rtl = lang in RTL
    colors = {"Low": "#16a34a", "Medium": "#f59e0b", "High": "#dc2626"}
    counts = out["risk_level"].value_counts()
    kpi = "".join(f'<div class="k"><b>{v}</b><span>{html.escape(str(l))}</span></div>' for l, v in [
        (tr("cl_students"), len(out)), (tr("cl_high"), int(counts.get("High", 0))),
        (tr("cl_medium"), int(counts.get("Medium", 0))), (tr("cl_low"), int(counts.get("Low", 0))),
        (tr("cl_mean"), f"{out['risk_pct'].mean():.0f}%")])
    id_col = next((c for c in ("student_name", "student_id") if c in out.columns), None)
    rows = ""
    for _, r in out.head(top_n).iterrows():
        rows += (f"<tr><td>{html.escape(str(r[id_col])) if id_col else ''}</td>"
                 f"<td>{html.escape(str(r.get('course_id', '')))}</td><td>{r['risk_pct']:.0f}%</td>"
                 f'<td style="color:{colors[r["risk_level"]]};font-weight:700">{tr("tier_" + r["risk_level"].lower())}</td></tr>')
    sub = tr("week_n", n=week) + (f" · {html.escape(course)}" if course else "")
    return f"""<!doctype html><html lang="{lang}" dir="{'rtl' if rtl else 'ltr'}"><head><meta charset="utf-8">
<title>{html.escape(tr('rep_title'))}</title><style>
body{{font-family:'Noto Naskh Arabic','Segoe UI',Arial,sans-serif;margin:32px;color:#0f172a}}
h1{{margin:0;color:#1d4ed8}}.sub{{color:#64748b;margin:4px 0 18px}}
.kpis{{display:flex;gap:12px;flex-wrap:wrap;margin-bottom:18px}}
.k{{border:1px solid #e2e8f0;border-radius:10px;padding:10px 16px;background:#f8fafc;min-width:110px}}
.k b{{display:block;font-size:24px}}.k span{{color:#64748b;font-size:13px}}
table{{border-collapse:collapse;width:100%}}th,td{{border-bottom:1px solid #e2e8f0;padding:8px;text-align:start}}
th{{background:#1d4ed8;color:#fff}}.note{{margin-top:22px;font-size:12px;color:#64748b}}
</style></head><body>
<h1>🎓 {html.escape(tr('rep_title'))}</h1>
<div class="sub">{sub} · {html.escape(tr('rep_generated', date=datetime.now().strftime('%Y-%m-%d %H:%M')))}</div>
<div class="kpis">{kpi}</div>
<h3>{html.escape(tr('cl_priority'))}</h3>
<table><tr><th>{html.escape(tr('col_id'))}</th><th>course</th><th>{html.escape(tr('col_risk_pct'))}</th>
<th>{html.escape(tr('col_level'))}</th></tr>{rows}</table>
<p class="note">{html.escape(tr('rai_intended'))}<br>{html.escape(tr('rai_l4'))}<br>
{html.escape(tr('credit', author=config.AUTHOR))} · {html.escape(config.APP_NAME)} v{config.VERSION}</p>
</body></html>"""
