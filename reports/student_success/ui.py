"""Visual styling helpers: fonts, right-to-left layout, banner and colours."""

from __future__ import annotations

import streamlit as st

from .i18n import RTL

TIER_COLORS = {"Low": "#16a34a", "Medium": "#f59e0b", "High": "#dc2626"}
FONT_STACK = "'Noto Naskh Arabic', 'Segoe UI', Tahoma, Arial, sans-serif"


def inject_css(lang: str) -> None:
    rtl = lang in RTL
    direction = "rtl" if rtl else "ltr"
    align = "right" if rtl else "left"
    font = f"font-family: {FONT_STACK} !important;" if rtl else ""
    st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Naskh+Arabic:wght@400;600;700&display=swap');
#MainMenu, footer {{visibility: hidden;}}
.block-container {{padding-top: 1.4rem; max-width: 1250px;}}
.stApp [data-testid="stAppViewContainer"], .stApp [data-testid="stSidebar"] {{ {font} }}
.main .block-container, [data-testid="stSidebarContent"] {{direction: {direction}; text-align: {align};}}
.main p, .main li, .main label, .main h1, .main h2, .main h3, .main h4, .main .stAlert,
[data-testid="stSidebarContent"] p, [data-testid="stSidebarContent"] label, [data-testid="stSidebarContent"] span,
[data-testid="stMetric"], [data-testid="stCaptionContainer"], .stTabs button, details summary
{{ {font} direction: {direction}; text-align: {align}; }}
.stNumberInput input, .stTextInput input, [data-testid="stDataFrame"], .js-plotly-plot, .stSlider, [data-baseweb="slider"],
code {{ direction: ltr; text-align: left; }}
.hero {{
  background: linear-gradient(120deg, #0f2a5f 0%, #1d4ed8 55%, #0ea5e9 100%);
  color: #fff; padding: 1.4rem 1.6rem; border-radius: 16px; margin-bottom: 1rem;
  direction: {direction}; text-align: {align}; box-shadow: 0 6px 22px rgba(29,78,216,.25);
}}
.hero h1 {{margin: 0 0 .25rem 0; font-size: 1.85rem; color: #fff; {font}}}
.hero p {{margin: 0; opacity: .92; font-size: 1.02rem; {font}}}
.badge {{
  display: inline-block; margin-top: .7rem; padding: .22rem .75rem; border-radius: 999px;
  background: rgba(255,255,255,.18); border: 1px solid rgba(255,255,255,.35); font-size: .85rem; {font}
}}
.tier {{
  border-radius: 12px; padding: .85rem 1rem; font-weight: 600; margin: .4rem 0 .8rem 0;
  color: #fff; direction: {direction}; text-align: {align}; {font}
}}
.kpi {{background:#fff;border:1px solid #e2e8f0;border-radius:14px;padding:.9rem 1rem;
  box-shadow:0 2px 10px rgba(15,23,42,.06);margin-bottom:.6rem;direction:{direction};text-align:{align};{font}}}
.kpi .kv {{font-size:2rem;font-weight:700;line-height:1.1;color:#0f172a}}
.kpi .kl {{color:#334155;font-weight:600;margin-top:.15rem}} .kpi .ks {{color:#94a3b8;font-size:.82rem}}
.stTabs [data-baseweb="tab-list"] {{gap:.25rem;flex-wrap:wrap}}
.stTabs [data-baseweb="tab"] {{border-radius:10px 10px 0 0;padding:.5rem .9rem}}
.footer {{
  margin-top: 2rem; padding-top: .8rem; border-top: 1px solid #e2e8f0; color: #64748b; font-size: .85rem;
  text-align: center; {font}
}}
[data-testid="stMetric"] {{background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 12px; padding: .6rem .9rem;}}
</style>""", unsafe_allow_html=True)


def hero(title: str, subtitle: str, credit: str) -> None:
    st.markdown(f"""<div class="hero"><h1>🎓 {title}</h1><p>{subtitle}</p>
<span class="badge">{credit}</span></div>""", unsafe_allow_html=True)


def tier_banner(tier: str, text: str) -> None:
    st.markdown(f'<div class="tier" style="background:{TIER_COLORS[tier]}">{text}</div>', unsafe_allow_html=True)


def footer(text: str) -> None:
    st.markdown(f'<div class="footer">{text}</div>', unsafe_allow_html=True)


def plot_layout(fig, lang: str, height: int = 320):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10),
                      font=dict(family=FONT_STACK if lang in RTL else "Segoe UI, Arial, sans-serif"))
    return fig


def kpi(label: str, value, sub: str = "", color: str = "#1d4ed8") -> None:
    st.markdown(f"""<div class="kpi" style="border-top:4px solid {color}"><div class="kv">{value}</div>
<div class="kl">{label}</div><div class="ks">{sub}</div></div>""", unsafe_allow_html=True)
