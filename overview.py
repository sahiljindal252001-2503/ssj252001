"""Page 1 — Overview / Executive Summary"""
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from utils import load_data, PALETTE, SEG_ORDER, SEG_LABELS, COLORS, PLOTLY_LAYOUT, BG, PANEL, TEXT, MUTED, GRID


def render():
    df = load_data()

    st.markdown('<div class="page-title">🍱 TiffinBox Dubai</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Customer Survey Analytics Dashboard · n = 1,000 respondents · 4 Segments · 25 Variables</div>', unsafe_allow_html=True)

    # ── KPI Row ──────────────────────────────────────────────────────
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Respondents", "1,000", "Survey complete")
    k2.metric("Avg Monthly Budget", f"AED {df['monthly_food_budget_aed'].mean():.0f}", f"±{df['monthly_food_budget_aed'].std():.0f}")
    k3.metric("Avg Engagement Score", f"{df['engagement_score'].mean():.2f} / 5", "")
    k4.metric("Avg Churn Risk", f"{df['churn_risk_score'].mean():.2f} / 5", "")
    k5.metric("Willingness to Subscribe", f"{df['willingness_to_subscribe'].mean():.2f} / 5", "")

    st.markdown("---")

    # ── Row 1: Segment donut + segment KPIs ─────────────────────────
    col1, col2 = st.columns([1, 1.6])

    with col1:
        st.markdown('<div class="section-title">Customer Segment Distribution</div>', unsafe_allow_html=True)
        seg_counts = df["segment"].value_counts().reindex(SEG_ORDER)
        fig_donut = go.Figure(go.Pie(
            labels=[SEG_LABELS[s] for s in SEG_ORDER],
            values=seg_counts.values,
            hole=0.58,
            marker=dict(colors=COLORS, line=dict(color=BG, width=3)),
            textinfo="label+percent",
            textfont=dict(size=12, color=TEXT),
            hovertemplate="<b>%{label}</b><br>Count: %{value}<br>Share: %{percent}<extra></extra>",
        ))
        fig_donut.add_annotation(
            text=f"<b>{len(df)}</b><br><span style='font-size:11px'>Respondents</span>",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=18, color=TEXT),
        )
        fig_donut.update_layout(**PLOTLY_LAYOUT, height=380, showlegend=True,
                                 legend=dict(orientation="h", y=-0.1))
        st.plotly_chart(fig_donut, use_container_width=True)

    with col2:
        st.markdown('<div class="section-title">Segment Snapshot</div>', unsafe_allow_html=True)
        seg_agg = df.groupby("segment").agg(
            Count=("respondent_id", "count"),
            Avg_Budget=("monthly_food_budget_aed", "mean"),
            Avg_Engagement=("engagement_score", "mean"),
            Avg_Churn=("churn_risk_score", "mean"),
            Avg_Willingness=("willingness_to_subscribe", "mean"),
        ).reindex(SEG_ORDER).round(2)
        seg_agg.index = [SEG_LABELS[s] for s in SEG_ORDER]
        seg_agg.columns = ["Count", "Avg Budget (AED)", "Avg Engagement", "Avg Churn Risk", "Willingness to Subscribe"]

        fig_seg = go.Figure()
        metrics = ["Avg Engagement", "Avg Churn Risk", "Willingness to Subscribe"]
        for i, seg in enumerate(SEG_ORDER):
            label = SEG_LABELS[seg]
            fig_seg.add_trace(go.Bar(
                name=label,
                x=metrics,
                y=[seg_agg.loc[label, m] for m in metrics],
                marker_color=PALETTE[seg],
                marker_line_color=BG,
                marker_line_width=1.5,
                hovertemplate=f"<b>{label}</b><br>%{{x}}: %{{y:.2f}}<extra></extra>",
            ))
        fig_seg.update_layout(**PLOTLY_LAYOUT, height=380, barmode="group",
                               yaxis=dict(range=[0, 5.5], gridcolor=GRID),
                               xaxis=dict(gridcolor=GRID))
        st.plotly_chart(fig_seg, use_container_width=True)

    # ── Row 2: Budget distribution + Engagement vs Churn ────────────
    col3, col4 = st.columns(2)

    with col3:
        st.markdown('<div class="section-title">Monthly Budget Distribution by Segment</div>', unsafe_allow_html=True)
        fig_box = go.Figure()
        for seg in SEG_ORDER:
            fig_box.add_trace(go.Box(
                y=df[df["segment"] == seg]["monthly_food_budget_aed"],
                name=SEG_LABELS[seg],
                marker_color=PALETTE[seg],
                line_color=PALETTE[seg],
                boxmean="sd",
                hovertemplate="<b>%{fullData.name}</b><br>AED %{y}<extra></extra>",
            ))
        fig_box.update_layout(**PLOTLY_LAYOUT, height=360,
                               yaxis_title="AED / Month",
                               showlegend=False)
        st.plotly_chart(fig_box, use_container_width=True)

    with col4:
        st.markdown('<div class="section-title">Engagement vs Churn Risk (by Segment)</div>', unsafe_allow_html=True)
        fig_scatter = go.Figure()
        for seg in SEG_ORDER:
            d = df[df["segment"] == seg]
            fig_scatter.add_trace(go.Scatter(
                x=d["engagement_score"], y=d["churn_risk_score"],
                mode="markers",
                name=SEG_LABELS[seg],
                marker=dict(color=PALETTE[seg], size=6, opacity=0.6,
                            line=dict(color=BG, width=0.5)),
                hovertemplate="<b>%{fullData.name}</b><br>Engagement: %{x:.2f}<br>Churn: %{y:.2f}<extra></extra>",
            ))
        fig_scatter.add_hline(y=df["churn_risk_score"].mean(), line_dash="dash",
                               line_color=MUTED, annotation_text="Mean Churn",
                               annotation_font_color=MUTED)
        fig_scatter.add_vline(x=df["engagement_score"].mean(), line_dash="dash",
                               line_color=MUTED, annotation_text="Mean Engagement",
                               annotation_font_color=MUTED)
        fig_scatter.update_layout(**PLOTLY_LAYOUT, height=360,
                                   xaxis_title="Engagement Score",
                                   yaxis_title="Churn Risk Score")
        st.plotly_chart(fig_scatter, use_container_width=True)

    # ── Insight callouts ─────────────────────────────────────────────
    st.markdown("---")
    i1, i2, i3 = st.columns(3)
    with i1:
        st.markdown("""<div class="insight-box">
        💡 <strong>Budget Students</strong> (36.6%) are the largest segment — 
        highly price-sensitive but willing to subscribe if pricing is right. 
        Best reached via Instagram & WhatsApp groups.</div>""", unsafe_allow_html=True)
    with i2:
        st.markdown("""<div class="insight-box">
        💡 <strong>Health Pros</strong> show the highest willingness to subscribe (4.5/5) 
        and the lowest churn risk. Monthly plans with calorie-tracked meals are their sweet spot.</div>""", unsafe_allow_html=True)
    with i3:
        st.markdown("""<div class="insight-box">
        💡 <strong>Occasional Users</strong> cluster in the high-churn / low-engagement quadrant — 
        they are acquisition targets, not retention priorities for launch phase.</div>""", unsafe_allow_html=True)
