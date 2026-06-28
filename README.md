# 🍱 TiffinBox Dubai — Interactive Analytics Dashboard

> A full-stack Streamlit analytics dashboard for the TiffinBox Dubai customer survey — covering descriptive statistics, cross-tabulation, feature engineering, and 4 classification algorithms (KNN, Decision Tree, Random Forest, Gradient Boosting).

---

## 📸 Dashboard Pages

| Page | Description |
|------|-------------|
| 🏠 Overview | KPI cards, segment donut, engagement vs churn scatter |
| 📊 Descriptive Analysis | Stats table, distributions, Q-Q plots, correlation matrix |
| 🔁 Cross-Tab & Diagnostics | Cramér's V, Chi-square, Kruskal-Wallis, OLS regression |
| ⚙️ Feature Engineering | 25 → 38 features across 6 transformation categories |
| 🤖 ML Classification | PCA 2D/3D, KMeans elbow, KNN k-selection, learning curves |
| 🎯 Confusion Matrices | Interactive confusion matrices for all 4 algorithms |
| 📈 Model Comparison | Radar chart, ROC curves, feature importance, business strategy |

---

## 🚀 Deploy to Streamlit Cloud

### Step 1 — Fork / Upload to GitHub
1. Create a new GitHub repository (e.g. `tiffinbox-dashboard`)
2. Upload all files from this folder maintaining the structure:
   ```
   tiffinbox-dashboard/
   ├── app.py
   ├── utils.py
   ├── requirements.txt
   ├── tiffin_survey_data.csv
   ├── .streamlit/
   │   └── config.toml
   └── pages/
       ├── __init__.py
       ├── overview.py
       ├── descriptive.py
       ├── crosstab.py
       ├── feature_eng.py
       ├── ml_models.py
       ├── confusion.py
       └── model_compare.py
   ```

### Step 2 — Deploy on Streamlit Cloud
1. Go to [share.streamlit.io](https://share.streamlit.io)
2. Sign in with GitHub
3. Click **"New app"**
4. Select your repository, branch (`main`), and set **Main file path** to `app.py`
5. Click **Deploy** — Streamlit will install dependencies from `requirements.txt` automatically

### Step 3 — Done!
Your app will be live at: `https://<your-app-name>.streamlit.app`

---

## 🖥️ Run Locally

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/tiffinbox-dashboard.git
cd tiffinbox-dashboard

# 2. Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the app
streamlit run app.py
```

App opens at: `http://localhost:8501`

---

## 📦 Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| streamlit | 1.35.0 | Dashboard framework |
| pandas | 2.2.2 | Data manipulation |
| numpy | 1.26.4 | Numerical computing |
| plotly | 5.22.0 | Interactive charts |
| scikit-learn | 1.5.0 | ML algorithms |
| xgboost | 2.0.3 | Gradient Boosting |
| scipy | 1.13.1 | Statistical tests |

---

## 📊 Dataset

`tiffin_survey_data.csv` — 1,000 synthetic survey respondents with realistic noise, outliers, and skewness:

- **4 segments:** Budget Students, Health Pros, Convenience Seekers, Occasional Users
- **25 variables:** demographics, Likert scores, behavioural preferences, composite scores
- **Noise injected:** 3% random responses, 2% extreme budget outliers, Gaussian noise σ=0.3

---

## 🏗️ Architecture

```
app.py              ← Entry point + sidebar navigation + global CSS
utils.py            ← @st.cache_data: data loading, feature engineering, model training
pages/
  overview.py       ← KPI cards, donut, box plots, scatter
  descriptive.py    ← Stats table, distributions, Q-Q, correlations, skewness
  crosstab.py       ← Cramér's V, Chi-square, cross-tab explorer, Kruskal-Wallis
  feature_eng.py    ← Feature catalogue, correlation, scatter plots
  ml_models.py      ← PCA 2D/3D, elbow, silhouette, k-selection, learning curves
  confusion.py      ← Interactive confusion matrices (count + %) for all 4 models
  model_compare.py  ← Multi-metric bar, radar, ROC curves, feature importance, strategy
```

---

## 📝 Key Findings

| Model | Accuracy | F1 Macro | AUC-ROC |
|-------|----------|----------|---------|
| KNN (k=7) | 94.0% | 0.931 | 0.985 |
| Decision Tree | 90.5% | 0.897 | 0.984 |
| Random Forest | 97.0% | 0.964 | 0.999 |
| **Gradient Boosting** | **99.5%** | **0.995** | **1.000** |

**Cross-tab insights:**
- Area in Dubai (Cramér's V = 0.964) and Cuisine (V = 0.673) are the strongest segment differentiators
- Gender and Nationality are statistically non-significant (p > 0.05)
- Price sensitivity negatively correlates with engagement (β ≈ -0.28)

---

## 👤 Author

Built for TiffinBox Dubai startup market research — GMBA Analytics Project
