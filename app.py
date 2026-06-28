"""
TiffinBox Dubai — Interactive Survey Analysis Dashboard
Entry point: streamlit run app.py
"""
import streamlit as st

st.set_page_config(
    page_title="TiffinBox Dubai Analytics",
    page_icon="🍱",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS ──────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');

  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

  /* Dark background overrides */
  .stApp { background-color: #0F1117; }

  /* Sidebar */
  section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1A1D27 0%, #111318 100%);
    border-right: 1px solid #2E3250;
  }
  section[data-testid="stSidebar"] * { color: #E8EAF0 !important; }

  /* KPI metric cards */
  div[data-testid="metric-container"] {
    background: #1A1D27;
    border: 1px solid #2E3250;
    border-radius: 12px;
    padding: 16px 20px;
    transition: border-color 0.2s;
  }
  div[data-testid="metric-container"]:hover { border-color: #F4845F; }
  div[data-testid="metric-container"] label { color: #7A7F99 !important; font-size: 0.78rem !important; letter-spacing: 0.05em; }
  div[data-testid="metric-container"] [data-testid="stMetricValue"] { color: #E8EAF0 !important; font-family: 'Space Grotesk', sans-serif; font-size: 1.7rem !important; }
  div[data-testid="metric-container"] [data-testid="stMetricDelta"] { font-size: 0.75rem !important; }

  /* Section headings */
  .section-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.15rem;
    font-weight: 600;
    color: #E8EAF0;
    border-left: 3px solid #F4845F;
    padding-left: 12px;
    margin: 24px 0 16px 0;
    letter-spacing: 0.01em;
  }
  .page-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.9rem;
    font-weight: 700;
    color: #E8EAF0;
    margin-bottom: 4px;
  }
  .page-subtitle {
    color: #7A7F99;
    font-size: 0.92rem;
    margin-bottom: 28px;
  }

  /* Tab styling */
  .stTabs [data-baseweb="tab-list"] {
    background: #1A1D27;
    border-radius: 10px;
    padding: 4px;
    gap: 4px;
    border: 1px solid #2E3250;
  }
  .stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    color: #7A7F99;
    font-weight: 500;
    font-size: 0.88rem;
  }
  .stTabs [aria-selected="true"] {
    background: #F4845F !important;
    color: #0F1117 !important;
    font-weight: 600;
  }

  /* Info / insight boxes */
  .insight-box {
    background: #1A1D27;
    border: 1px solid #2E3250;
    border-radius: 10px;
    padding: 14px 18px;
    margin: 10px 0;
    font-size: 0.86rem;
    color: #B0B4CC;
    line-height: 1.6;
  }
  .insight-box strong { color: #F4845F; }

  /* Scrollbar */
  ::-webkit-scrollbar { width: 6px; }
  ::-webkit-scrollbar-track { background: #0F1117; }
  ::-webkit-scrollbar-thumb { background: #2E3250; border-radius: 3px; }

  /* Plotly chart wrapper */
  .js-plotly-plot { border-radius: 12px; }

  /* Divider */
  hr { border-color: #2E3250 !important; }
</style>
""", unsafe_allow_html=True)

# ── Navigation via sidebar ──────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 20px 0 28px 0;">
      <div style="font-size:2.4rem;">🍱</div>
      <div style="font-family:'Space Grotesk',sans-serif; font-size:1.1rem;
                  font-weight:700; color:#E8EAF0; margin-top:8px;">TiffinBox Dubai</div>
      <div style="color:#7A7F99; font-size:0.75rem; margin-top:4px;">Survey Analytics Platform</div>
    </div>
    <hr style="border-color:#2E3250; margin:0 0 20px 0;">
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigate",
        ["🏠  Overview",
         "📊  Descriptive Analysis",
         "🔁  Cross-Tab & Diagnostics",
         "⚙️  Feature Engineering",
         "🤖  ML Classification",
         "🎯  Confusion Matrices",
         "📈  Model Comparison"],
        label_visibility="collapsed"
    )

    st.markdown("""
    <hr style="border-color:#2E3250; margin:20px 0 16px 0;">
    <div style="color:#7A7F99; font-size:0.72rem; text-align:center; line-height:1.7;">
      <strong style="color:#E8EAF0;">Dataset</strong><br>n = 1,000 respondents<br>
      4 customer segments<br>25 survey variables<br>38 engineered features
    </div>
    """, unsafe_allow_html=True)

# ── Route pages ─────────────────────────────────────────────────────
page_key = page.split("  ", 1)[-1].strip()

if page_key == "Overview":
    from pages import overview
    overview.render()
elif page_key == "Descriptive Analysis":
    from pages import descriptive
    descriptive.render()
elif page_key == "Cross-Tab & Diagnostics":
    from pages import crosstab
    crosstab.render()
elif page_key == "Feature Engineering":
    from pages import feature_eng
    feature_eng.render()
elif page_key == "ML Classification":
    from pages import ml_models
    ml_models.render()
elif page_key == "Confusion Matrices":
    from pages import confusion
    confusion.render()
elif page_key == "Model Comparison":
    from pages import model_compare
    model_compare.render()
