"""Shared dark navy and purple dashboard theme."""
import plotly.io as pio


def apply_dashboard_theme(st):
    pio.templates.default = "plotly_dark"
    pio.templates["plotly_dark"].layout.font.family = '"Segoe UI", Inter, system-ui, sans-serif'
    pio.templates["plotly_dark"].layout.font.color = "#E2E8F0"
    st.markdown("""
    <style>
    :root { color-scheme: dark; }
    html, body, .stApp {
        font-family: "Segoe UI", Inter, system-ui, -apple-system, sans-serif !important;
        font-size: 16px;
        color: #F8FAFC !important;
    }
    .stApp { background: #0B1020; }
    .stApp p, .stApp li, .stApp label, .stApp [data-testid="stMarkdownContainer"] {
        color: #F1F5F9;
        line-height: 1.55;
    }
    .stApp h1, .stApp h2, .stApp h3, .stApp h4 {
        color: #FFFFFF !important;
        font-weight: 700 !important;
        letter-spacing: .01em;
    }
    [data-testid="stHeader"] { background: rgba(11,16,32,.92); }
    [data-testid="stSidebar"] { background: #111A33; border-right: 1px solid #26345a; }
    [data-testid="stSidebar"] p, [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
        color: #F1F5F9 !important;
    }
    .block-container { max-width: 1500px; padding-top: 1.2rem; padding-bottom: 2rem; }
    [data-testid="stMetric"] { background: linear-gradient(145deg,#172342,#111A33); border: 1px solid #33446e; padding: 16px 18px; border-radius: 14px; }
    [data-testid="stMetricValue"] { color: #FFFFFF !important; font-weight: 700; }
    [data-testid="stMetricLabel"] { color: #CBD5E1 !important; font-size: .95rem !important; font-weight: 600; }
    .stCaption, [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {
        color: #CBD5E1 !important;
        font-size: .92rem !important;
        line-height: 1.5;
        opacity: 1 !important;
    }
    .stButton button, .stDownloadButton button {
        border-radius: 10px;
        border: 1px solid #6478A8;
        color: #F8FAFC !important;
        font-weight: 600;
    }
    .stButton button[kind="primary"] { background: linear-gradient(110deg,#2563EB,#7C3AED); border: 0; color: white; }
    [data-baseweb="select"] *, [data-baseweb="input"] *,
    [data-baseweb="textarea"] *, [data-testid="stDataFrame"] * {
        color: #F1F5F9 !important;
    }
    [data-testid="stWidgetLabel"] p { color: #E2E8F0 !important; font-weight: 600; }
    [data-testid="stDataFrame"] { border: 1px solid #33446e; border-radius: 10px; }
    div[data-testid="stRadio"] > div { gap: .35rem; }
    div[data-testid="stRadio"] label { background:#111A33; border:1px solid #3B4D78; border-radius:10px; padding:.45rem .8rem; color:#F8FAFC !important; font-weight:600; }
    </style>
    """, unsafe_allow_html=True)
