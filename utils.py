"""
Shared data loading, feature engineering, and constants.
Cached so it runs once per session.
"""
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, RobustScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                              confusion_matrix, classification_report)
import xgboost as xgb
import warnings
warnings.filterwarnings("ignore")

# ── Palette & constants ──────────────────────────────────────────────
PALETTE = {
    "Student_Budget":  "#F4845F",
    "HealthPro":       "#3DBFB8",
    "ConveniencePro":  "#7B61FF",
    "Occasional":      "#F4C95D",
}
SEG_ORDER  = ["Student_Budget", "HealthPro", "ConveniencePro", "Occasional"]
SEG_LABELS = {
    "Student_Budget":  "Budget Students",
    "HealthPro":       "Health Pros",
    "ConveniencePro":  "Convenience Seekers",
    "Occasional":      "Occasional Users",
}
COLORS = [PALETTE[s] for s in SEG_ORDER]
CLASS_NAMES = [SEG_LABELS[s] for s in SEG_ORDER]

BG    = "#0F1117"
PANEL = "#1A1D27"
TEXT  = "#E8EAF0"
MUTED = "#7A7F99"
GRID  = "#2E3250"

PLOTLY_LAYOUT = dict(
    paper_bgcolor=BG,
    plot_bgcolor=PANEL,
    font=dict(color=TEXT, family="Inter"),
    xaxis=dict(gridcolor=GRID, zerolinecolor=GRID),
    yaxis=dict(gridcolor=GRID, zerolinecolor=GRID),
    margin=dict(l=50, r=30, t=50, b=50),
    legend=dict(bgcolor=PANEL, bordercolor=GRID, borderwidth=1, font=dict(size=12)),
)

LIKERT_COLS = [
    "price_sensitivity", "willingness_to_subscribe", "health_importance",
    "convenience_importance", "current_satisfaction", "likelihood_to_recommend",
    "variety_importance", "delivery_time_importance",
]
NUM_COLS = [
    "age", "monthly_food_budget_aed", "meals_per_week",
    *LIKERT_COLS,
    "engagement_score", "churn_risk_score",
]
CAT_COLS = [
    "gender", "occupation", "nationality", "area_in_dubai",
    "preferred_cuisine", "dietary_preference", "preferred_meal_time",
    "preferred_plan", "preferred_payment", "discovery_channel",
]


@st.cache_data
def load_data():
    df = pd.read_csv("tiffin_survey_data.csv")
    df["segment_label"] = df["segment"].map(SEG_LABELS)
    return df


@st.cache_data
def engineer_features(df_raw):
    fe = df_raw.copy()
    plan_order = {"Daily": 1, "Weekly": 2, "Monthly": 3}
    meal_order = {"Lunch": 1, "Dinner": 2, "Both": 3}
    diet_order = {"Vegan": 1, "Veg": 2, "Keto": 3, "Non-Veg": 4}
    fe["plan_ord"] = fe["preferred_plan"].map(plan_order)
    fe["meal_ord"] = fe["preferred_meal_time"].map(meal_order)
    fe["diet_ord"] = fe["dietary_preference"].map(diet_order)
    fe["is_student"]        = (fe["occupation"] == "Student").astype(int)
    fe["is_working_pro"]    = (fe["occupation"] == "Working Professional").astype(int)
    fe["is_indian"]         = (fe["nationality"] == "Indian").astype(int)
    fe["is_digital_pay"]    = (fe["preferred_payment"] == "Digital Wallet").astype(int)
    fe["is_social_disc"]    = fe["discovery_channel"].isin(["Instagram", "WhatsApp Group"]).astype(int)
    fe["is_academic_area"]  = (fe["area_in_dubai"] == "Academic City").astype(int)
    fe["is_cbd_area"]       = fe["area_in_dubai"].isin(["Downtown Dubai", "Business Bay", "DIFC", "Sheikh Zayed Rd", "JLT", "Media City"]).astype(int)
    fe["is_healthy_cuisine"]= fe["preferred_cuisine"].isin(["Salads/Bowls", "Keto", "Mediterranean"]).astype(int)
    fe["budget_per_meal"]   = (fe["monthly_food_budget_aed"] / (fe["meals_per_week"] * 4.33 + 1)).round(2)
    fe["engagement_x_budget"]= (fe["engagement_score"] * fe["monthly_food_budget_aed"] / 1000).round(4)
    fe["health_x_variety"]  = (fe["health_importance"] * fe["variety_importance"]).round(2)
    fe["price_x_churn"]     = (fe["price_sensitivity"] * fe["churn_risk_score"]).round(3)
    fe["willingness_x_convenience"] = (fe["willingness_to_subscribe"] * fe["convenience_importance"]).round(2)
    fe["net_value_score"]   = (fe["engagement_score"] - fe["churn_risk_score"]).round(3)
    fe["age_group"]         = pd.cut(fe["age"], bins=[17,24,30,40,100], labels=[0,1,2,3]).astype(int)
    fe["budget_tier"]       = pd.cut(fe["monthly_food_budget_aed"], bins=[0,300,500,800,9999], labels=[0,1,2,3]).astype(int)
    fe["engagement_tier"]   = pd.cut(fe["engagement_score"], bins=[0,2.5,3.5,4.5,5.1], labels=[0,1,2,3]).astype(int)
    fe["churn_tier"]        = pd.cut(fe["churn_risk_score"], bins=[0,2.0,3.0,4.0,5.1], labels=[0,1,2,3]).astype(int)
    fe["service_expectation"]= (fe["health_importance"] + fe["variety_importance"] + fe["delivery_time_importance"]).round(2)
    fe["loyalty_index"]     = (fe["willingness_to_subscribe"]*0.5 + fe["likelihood_to_recommend"]*0.3 + (5 - fe["current_satisfaction"])*0.2).round(3)
    fe["friction_score"]    = (fe["price_sensitivity"]*0.4 + fe["current_satisfaction"]*0.3 + fe["churn_risk_score"]*0.3).round(3)
    fe["gender_enc"]        = LabelEncoder().fit_transform(fe["gender"])
    return fe


FEATURES = [
    "age","monthly_food_budget_aed","meals_per_week",
    "price_sensitivity","willingness_to_subscribe","health_importance",
    "convenience_importance","current_satisfaction","likelihood_to_recommend",
    "variety_importance","delivery_time_importance","engagement_score","churn_risk_score",
    "plan_ord","meal_ord","diet_ord",
    "is_student","is_working_pro","is_indian","is_digital_pay",
    "is_social_disc","is_academic_area","is_cbd_area","is_healthy_cuisine",
    "budget_per_meal","engagement_x_budget","health_x_variety",
    "price_x_churn","willingness_x_convenience","net_value_score",
    "age_group","budget_tier","engagement_tier","churn_tier",
    "service_expectation","loyalty_index","friction_score","gender_enc",
]


@st.cache_data
def train_all_models(df_raw):
    fe = engineer_features(df_raw)
    le = LabelEncoder()
    le.fit(SEG_ORDER)
    X = fe[FEATURES].values
    y = le.transform(fe["segment"].values)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42)
    scaler = RobustScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)
    X_s    = scaler.transform(X)
    cv     = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    models_def = {
        "KNN": KNeighborsClassifier(n_neighbors=7, metric="minkowski", weights="distance"),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, min_samples_split=20,
                                                 min_samples_leaf=10, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=12,
                                                 min_samples_split=10, max_features="sqrt",
                                                 class_weight="balanced", random_state=42, n_jobs=-1),
        "Gradient Boosting": xgb.XGBClassifier(n_estimators=200, max_depth=6,
                                                 learning_rate=0.08, subsample=0.8,
                                                 colsample_bytree=0.8,
                                                 eval_metric="mlogloss", random_state=42, verbosity=0),
    }
    results = {}
    for name, clf in models_def.items():
        clf.fit(X_tr_s, y_tr)
        y_pred = clf.predict(X_te_s)
        y_prob = clf.predict_proba(X_te_s)
        cv_scores = cross_val_score(clf, X_s, y, cv=cv, scoring="accuracy", n_jobs=-1)
        results[name] = {
            "clf": clf,
            "y_pred": y_pred,
            "y_prob": y_prob,
            "cm": confusion_matrix(y_te, y_pred),
            "acc": accuracy_score(y_te, y_pred),
            "f1_macro": f1_score(y_te, y_pred, average="macro"),
            "f1_weighted": f1_score(y_te, y_pred, average="weighted"),
            "auc": roc_auc_score(y_te, y_prob, multi_class="ovr", average="macro"),
            "cv_mean": cv_scores.mean(),
            "cv_std": cv_scores.std(),
            "report": classification_report(y_te, y_pred, target_names=CLASS_NAMES, output_dict=True),
        }
    return results, y_te, le, scaler, X_s, y, X_te_s
