"""Shared dark navy and purple dashboard theme."""
import plotly.io as pio


def apply_dashboard_theme(st):
    pio.templates.default = "plotly_dark"
    st.markdown("""
    <style>
    :root { color-scheme: dark; }
    .stApp { background: #0B1020; color: #F8FAFC; }
    [data-testid="stHeader"] { background: rgba(11,16,32,.92); }
    [data-testid="stSidebar"] { background: #111A33; border-right: 1px solid #26345a; }
    .block-container { max-width: 1500px; padding-top: 1.2rem; padding-bottom: 2rem; }
    [data-testid="stMetric"] { background: linear-gradient(145deg,#172342,#111A33); border: 1px solid #33446e; padding: 16px 18px; border-radius: 14px; }
    [data-testid="stMetricValue"] { color: #F8FAFC; }
    [data-testid="stMetricLabel"], .stCaption { color: #94A3B8; }
    .stButton button, .stDownloadButton button { border-radius: 10px; border: 1px solid #45588a; }
    .stButton button[kind="primary"] { background: linear-gradient(110deg,#2563EB,#7C3AED); border: 0; color: white; }
    [data-testid="stDataFrame"] { border: 1px solid #33446e; border-radius: 10px; }
    div[data-testid="stRadio"] > div { gap: .35rem; }
    div[data-testid="stRadio"] label { background:#111A33; border:1px solid #26345a; border-radius:10px; padding:.45rem .8rem; }
    </style>
    """, unsafe_allow_html=True)
