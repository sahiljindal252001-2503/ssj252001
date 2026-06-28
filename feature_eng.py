"""Page 4 — Feature Engineering"""
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from utils import (load_data, engineer_features, FEATURES, PALETTE, SEG_ORDER, SEG_LABELS,
                   COLORS, PLOTLY_LAYOUT, BG, PANEL, TEXT, MUTED, GRID)


def render():
    df = load_data()
    fe = engineer_features(df)

    st.markdown('<div class="page-title">⚙️ Feature Engineering</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Raw 25-column dataset → 38 engineered features across 6 transformation categories</div>', unsafe_allow_html=True)

    # ── Feature category donut + table ───────────────────────────────
    col1, col2 = st.columns([1, 1.5])

    with col1:
        st.markdown('<div class="section-title">Feature Category Breakdown</div>', unsafe_allow_html=True)
        fe_cats = {
            "Raw Numerics": 13, "Ordinal Encoded": 3, "Binary Flags": 8,
            "Ratio / Interaction": 6, "Binned Tiers": 4, "Composite Scores": 4,
        }
        fe_colors = ["#F4845F","#3DBFB8","#7B61FF","#F4C95D","#FF6B9D","#A8E6CF"]
        fig_pie = go.Figure(go.Pie(
            labels=list(fe_cats.keys()), values=list(fe_cats.values()),
            hole=0.55, marker=dict(colors=fe_colors, line=dict(color=BG, width=3)),
            textinfo="label+percent", textfont=dict(size=11, color=TEXT),
            hovertemplate="<b>%{label}</b><br>Features: %{value}<extra></extra>",
        ))
        fig_pie.add_annotation(
            text=f"<b>{len(FEATURES)}</b><br>Features",
            x=0.5, y=0.5, showarrow=False, font=dict(size=20, color=TEXT),
        )
        fig_pie.update_layout(**PLOTLY_LAYOUT, height=360, showlegend=True,
                               legend=dict(orientation="h", y=-0.15, font=dict(size=10)))
        st.plotly_chart(fig_pie, use_container_width=True)

    with col2:
        st.markdown('<div class="section-title">Engineered Feature Catalogue</div>', unsafe_allow_html=True)
        catalogue = pd.DataFrame([
            ("plan_ord, meal_ord, diet_ord", "Ordinal Encoded", "Preserves order in categorical data"),
            ("is_student, is_working_pro", "Binary Flag", "Occupation type indicator"),
            ("is_academic_area, is_cbd_area", "Binary Flag", "Area cluster (student vs professional hub)"),
            ("is_digital_pay, is_social_disc", "Binary Flag", "Payment & discovery behaviour"),
            ("is_indian, is_healthy_cuisine", "Binary Flag", "Nationality & cuisine affinity"),
            ("budget_per_meal", "Ratio", "AED per meal = budget / (meals_week × 4.33)"),
            ("engagement_x_budget", "Interaction", "High engagement + high budget = premium target"),
            ("health_x_variety", "Interaction", "Compound health-conscious preference"),
            ("price_x_churn", "Interaction", "Price-driven churn signal"),
            ("net_value_score", "Ratio", "Engagement − Churn risk"),
            ("age_group, budget_tier", "Binned", "4-level ordinal bucket from continuous var"),
            ("engagement_tier, churn_tier", "Binned", "Risk & engagement level classification"),
            ("loyalty_index", "Composite", "0.5×subscribe + 0.3×recommend + 0.2×(5−satisfaction)"),
            ("friction_score", "Composite", "0.4×price_sens + 0.3×satisfaction + 0.3×churn"),
            ("service_expectation", "Composite", "health + variety + delivery_time"),
        ], columns=["Feature(s)", "Category", "Business Logic"])
        st.dataframe(catalogue, use_container_width=True, hide_index=True, height=360)

    st.markdown("---")

    # ── Correlation of engineered features with segment ──────────────
    st.markdown('<div class="section-title">Engineered Feature Correlation with Segment Label</div>', unsafe_allow_html=True)
    new_feats = ["budget_per_meal","engagement_x_budget","health_x_variety",
                 "price_x_churn","willingness_x_convenience","net_value_score",
                 "service_expectation","loyalty_index","friction_score"]
    fe["seg_num"] = LabelEncoder().fit_transform(fe["segment"])
    corrs = pd.Series({f: fe[f].corr(fe["seg_num"]) for f in new_feats}).sort_values()

    fig_corr = go.Figure(go.Bar(
        x=corrs.values,
        y=[f.replace("_"," ").title() for f in corrs.index],
        orientation="h",
        marker_color=["#3DBFB8" if v >= 0 else "#F4845F" for v in corrs.values],
        marker_line_color=BG, marker_line_width=1,
        text=[f"{v:.3f}" for v in corrs.values],
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>Correlation: %{x:.4f}<extra></extra>",
    ))
    fig_corr.add_vline(x=0, line_color=MUTED, line_dash="dash")
    fig_corr.update_layout(**PLOTLY_LAYOUT, height=380,
                            xaxis_title="Point-Biserial Correlation with Segment",
                            xaxis=dict(gridcolor=GRID))
    st.plotly_chart(fig_corr, use_container_width=True)

    # ── Three feature scatter plots ───────────────────────────────────
    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown('<div class="section-title">Net Value vs Loyalty Index</div>', unsafe_allow_html=True)
        fig_s1 = go.Figure()
        for seg in SEG_ORDER:
            d = fe[fe["segment"] == seg]
            fig_s1.add_trace(go.Scatter(
                x=d["net_value_score"], y=d["loyalty_index"],
                mode="markers", name=SEG_LABELS[seg],
                marker=dict(color=PALETTE[seg], size=5, opacity=0.55),
                hovertemplate="<b>%{fullData.name}</b><br>Net Value: %{x:.2f}<br>Loyalty: %{y:.2f}<extra></extra>",
            ))
        fig_s1.add_hline(y=fe["loyalty_index"].mean(), line_dash="dot", line_color=MUTED)
        fig_s1.add_vline(x=0, line_dash="dot", line_color=MUTED)
        fig_s1.update_layout(**PLOTLY_LAYOUT, height=320, showlegend=False,
                              xaxis_title="Net Value Score", yaxis_title="Loyalty Index")
        st.plotly_chart(fig_s1, use_container_width=True)

    with c2:
        st.markdown('<div class="section-title">Budget/Meal vs Friction Score</div>', unsafe_allow_html=True)
        fig_s2 = go.Figure()
        for seg in SEG_ORDER:
            d = fe[(fe["segment"] == seg) & (fe["budget_per_meal"] < 200)]
            fig_s2.add_trace(go.Scatter(
                x=d["budget_per_meal"], y=d["friction_score"],
                mode="markers", name=SEG_LABELS[seg],
                marker=dict(color=PALETTE[seg], size=5, opacity=0.55),
                hovertemplate="<b>%{fullData.name}</b><br>AED/meal: %{x:.1f}<br>Friction: %{y:.2f}<extra></extra>",
            ))
        fig_s2.update_layout(**PLOTLY_LAYOUT, height=320, showlegend=False,
                              xaxis_title="Budget per Meal (AED)", yaxis_title="Friction Score")
        st.plotly_chart(fig_s2, use_container_width=True)

    with c3:
        st.markdown('<div class="section-title">Engagement × Budget Signal</div>', unsafe_allow_html=True)
        fig_s3 = go.Figure()
        for seg in SEG_ORDER:
            d = fe[fe["segment"] == seg]
            fig_s3.add_trace(go.Scatter(
                x=d["engagement_x_budget"], y=d["loyalty_index"],
                mode="markers", name=SEG_LABELS[seg],
                marker=dict(color=PALETTE[seg], size=5, opacity=0.55),
                hovertemplate="<b>%{fullData.name}</b><br>Eng×Budget: %{x:.3f}<br>Loyalty: %{y:.2f}<extra></extra>",
            ))
        fig_s3.update_layout(**PLOTLY_LAYOUT, height=320, showlegend=False,
                              xaxis_title="Engagement × Budget Score", yaxis_title="Loyalty Index")
        st.plotly_chart(fig_s3, use_container_width=True)

    # ── Box plot of composite features ───────────────────────────────
    st.markdown('<div class="section-title">Engineered Composite Features — Distribution by Segment</div>', unsafe_allow_html=True)
    comp_feat = st.selectbox(
        "Select composite feature",
        ["net_value_score","loyalty_index","friction_score","service_expectation","budget_per_meal"],
        format_func=lambda x: x.replace("_"," ").title()
    )
    fig_box = go.Figure()
    for seg in SEG_ORDER:
        d = fe[fe["segment"] == seg][comp_feat].clip(-10, 20)
        fig_box.add_trace(go.Box(
            y=d, name=SEG_LABELS[seg],
            marker_color=PALETTE[seg], line_color=PALETTE[seg],
            boxmean="sd", boxpoints="outliers",
            hovertemplate="<b>%{fullData.name}</b><br>Value: %{y:.2f}<extra></extra>",
        ))
    fig_box.update_layout(**PLOTLY_LAYOUT, height=380,
                           yaxis_title=comp_feat.replace("_"," ").title(), showlegend=False)
    st.plotly_chart(fig_box, use_container_width=True)

    st.markdown("""<div class="insight-box">
    ⚙️ <strong>Feature engineering rationale:</strong> Starting from 25 raw variables, we created 38 features 
    covering ordinal encoding (preserves plan/dietary ordering), binary flags (occupation/area segments), 
    ratio features (budget efficiency per meal), interaction terms (price × churn captures at-risk price-sensitive users), 
    and three composite scores. The <strong>Loyalty Index</strong> and <strong>Net Value Score</strong> 
    are the most discriminating engineered features — both show clear separation across all 4 segments.</div>""",
    unsafe_allow_html=True)
