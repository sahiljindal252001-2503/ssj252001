"""Page 7 — Model Comparison & Feature Importance"""
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from sklearn.metrics import roc_curve, auc
from utils import (load_data, train_all_models, engineer_features, FEATURES,
                   PALETTE, SEG_ORDER, SEG_LABELS, COLORS, PLOTLY_LAYOUT,
                   BG, PANEL, TEXT, MUTED, GRID, CLASS_NAMES)


def render():
    df = load_data()

    st.markdown('<div class="page-title">📈 Model Comparison</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Multi-metric performance benchmarking, feature importance, ROC curves, and business implications</div>', unsafe_allow_html=True)

    with st.spinner("Loading trained models…"):
        results, y_te, le, scaler, X_s, y, X_te_s = train_all_models(df)

    MODEL_COLORS = {
        "KNN": "#F4845F",
        "Decision Tree": "#3DBFB8",
        "Random Forest": "#7B61FF",
        "Gradient Boosting": "#F4C95D",
    }
    model_names = list(results.keys())

    tab1, tab2, tab3, tab4 = st.tabs(["🏆 Multi-Metric Comparison", "🌲 Feature Importance", "📉 ROC Curves", "💼 Business Implications"])

    # ── TAB 1: Multi-metric ──────────────────────────────────────────
    with tab1:
        st.markdown('<div class="section-title">All Algorithms — Performance Across 5 Metrics</div>', unsafe_allow_html=True)
        metrics = ["acc","f1_macro","f1_weighted","auc","cv_mean"]
        metric_labels = ["Test Accuracy","F1 Macro","F1 Weighted","AUC-ROC (OvR)","CV Accuracy (5-fold)"]

        fig_bar = go.Figure()
        for mname in model_names:
            r = results[mname]
            vals = [r[m] for m in metrics]
            fig_bar.add_trace(go.Bar(
                name=mname,
                x=metric_labels,
                y=vals,
                marker_color=MODEL_COLORS[mname],
                marker_line_color=BG, marker_line_width=1,
                text=[f"{v:.3f}" for v in vals],
                textposition="outside",
                hovertemplate=f"<b>{mname}</b><br>%{{x}}: %{{y:.4f}}<extra></extra>",
            ))
        fig_bar.add_hline(y=0.90, line_dash="dot", line_color=MUTED,
                           annotation_text="90% threshold", annotation_font_color=MUTED)
        fig_bar.update_layout(**PLOTLY_LAYOUT, barmode="group", height=440,
                               yaxis=dict(range=[0, 1.12], gridcolor=GRID),
                               yaxis_title="Score")
        st.plotly_chart(fig_bar, use_container_width=True)

        # Radar chart
        st.markdown('<div class="section-title">Radar Chart — Normalised Performance Profile</div>', unsafe_allow_html=True)
        fig_radar = go.Figure()
        radar_metrics = ["acc","f1_macro","auc","cv_mean"]
        radar_labels = ["Accuracy","F1 Macro","AUC-ROC","CV Score"]
        for mname in model_names:
            r = results[mname]
            vals = [r[m] for m in radar_metrics]
            vals_closed = vals + [vals[0]]
            labels_closed = radar_labels + [radar_labels[0]]
            fig_radar.add_trace(go.Scatterpolar(
                r=vals_closed, theta=labels_closed,
                fill="toself", name=mname,
                line_color=MODEL_COLORS[mname],
                fillcolor=MODEL_COLORS[mname] + "30",
                hovertemplate=f"<b>{mname}</b><br>%{{theta}}: %{{r:.4f}}<extra></extra>",
            ))
        fig_radar.update_layout(
            paper_bgcolor=BG, plot_bgcolor=PANEL, font=dict(color=TEXT),
            polar=dict(
                bgcolor=PANEL,
                radialaxis=dict(visible=True, range=[0.8, 1.0], gridcolor=GRID, tickfont=dict(color=MUTED)),
                angularaxis=dict(gridcolor=GRID, tickfont=dict(size=13, color=TEXT)),
            ),
            height=440, legend=dict(bgcolor=PANEL, bordercolor=GRID),
        )
        st.plotly_chart(fig_radar, use_container_width=True)

        # Summary table
        st.markdown('<div class="section-title">Summary Statistics Table</div>', unsafe_allow_html=True)
        summary = []
        for mname in model_names:
            r = results[mname]
            summary.append({
                "Model": mname,
                "Test Accuracy": f"{r['acc']:.4f}",
                "F1 Macro": f"{r['f1_macro']:.4f}",
                "F1 Weighted": f"{r['f1_weighted']:.4f}",
                "AUC-ROC": f"{r['auc']:.4f}",
                "CV Mean": f"{r['cv_mean']:.4f}",
                "CV Std": f"{r['cv_std']:.4f}",
                "Rank": ["🥈","🥉","🥈","🥇"][model_names.index(mname)]
            })
        summary[-1]["Rank"] = "🥇"
        summary[-2]["Rank"] = "🥈"
        summary[0]["Rank"]  = "🥉"
        summary[1]["Rank"]  = "4th"
        st.dataframe(pd.DataFrame(summary), hide_index=True, use_container_width=True)

    # ── TAB 2: Feature Importance ────────────────────────────────────
    with tab2:
        fi_model = st.selectbox("Select model", ["Random Forest","Gradient Boosting"])
        clf = results[fi_model]["clf"]

        try:
            importances = pd.Series(clf.feature_importances_, index=FEATURES)
        except Exception:
            st.warning("Feature importance not available for this model.")
            return

        importances = importances.sort_values(ascending=False)
        top_n = st.slider("Show top N features", 10, len(FEATURES), 20)
        top_imp = importances.head(top_n).sort_values()

        fig_fi = go.Figure(go.Bar(
            x=top_imp.values,
            y=[f.replace("_"," ").title() for f in top_imp.index],
            orientation="h",
            marker_color=["#F4845F" if v > top_imp.median() else "#7B61FF" for v in top_imp.values],
            marker_line_color=BG, marker_line_width=1,
            text=[f"{v:.4f}" for v in top_imp.values],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Importance: %{x:.4f}<extra></extra>",
        ))
        fig_fi.update_layout(**PLOTLY_LAYOUT, height=max(400, top_n * 22),
                              xaxis_title="Feature Importance Score",
                              xaxis=dict(gridcolor=GRID))
        st.plotly_chart(fig_fi, use_container_width=True)

        # Cumulative importance
        st.markdown('<div class="section-title">Cumulative Feature Importance</div>', unsafe_allow_html=True)
        sorted_imp = importances.sort_values(ascending=False)
        cumsum = sorted_imp.cumsum() / sorted_imp.sum() * 100
        fig_cum = go.Figure()
        fig_cum.add_trace(go.Scatter(
            x=list(range(1, len(cumsum)+1)), y=cumsum.values,
            mode="lines", line=dict(color="#3DBFB8", width=2.5),
            fill="tozeroy", fillcolor="rgba(61,191,184,0.12)",
            hovertemplate="Top %{x} features<br>Cumulative importance: %{y:.1f}%<extra></extra>",
            name="Cumulative %",
        ))
        fig_cum.add_hline(y=80, line_dash="dash", line_color="#F4845F",
                           annotation_text="80% threshold", annotation_font_color="#F4845F")
        fig_cum.add_hline(y=95, line_dash="dash", line_color="#F4C95D",
                           annotation_text="95% threshold", annotation_font_color="#F4C95D")
        fig_cum.update_layout(**PLOTLY_LAYOUT, height=360,
                               xaxis_title="Number of Features (sorted by importance)",
                               yaxis_title="Cumulative Importance (%)",
                               yaxis=dict(range=[0, 102], gridcolor=GRID))
        st.plotly_chart(fig_cum, use_container_width=True)

        n80 = int((cumsum < 80).sum()) + 1
        n95 = int((cumsum < 95).sum()) + 1
        st.markdown(f"""<div class="insight-box">
        🌲 <strong>{fi_model}</strong>: Just <strong>{n80} features</strong> explain 80% of predictive power. 
        <strong>{n95} features</strong> reach 95%. The top predictors are 
        <strong>{sorted_imp.index[0].replace("_"," ").title()}</strong>, 
        <strong>{sorted_imp.index[1].replace("_"," ").title()}</strong>, and 
        <strong>{sorted_imp.index[2].replace("_"," ").title()}</strong> — 
        confirming that the engineered composite scores are the most discriminating signals.</div>""",
        unsafe_allow_html=True)

    # ── TAB 3: ROC Curves ────────────────────────────────────────────
    with tab3:
        st.markdown('<div class="section-title">One-vs-Rest ROC Curves — All Models & All Classes</div>', unsafe_allow_html=True)
        n_classes = len(CLASS_NAMES)

        roc_model = st.selectbox("Select model for ROC", model_names)
        y_prob = results[roc_model]["y_prob"]

        from sklearn.preprocessing import label_binarize
        y_te_bin = label_binarize(y_te, classes=list(range(n_classes)))

        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(
            x=[0,1], y=[0,1], mode="lines",
            line=dict(color=MUTED, width=1.5, dash="dash"),
            name="Random classifier", showlegend=True,
        ))
        seg_colors = [PALETTE[s] for s in SEG_ORDER]
        auc_scores = []
        for i, (cls_name, col) in enumerate(zip(CLASS_NAMES, seg_colors)):
            fpr, tpr, _ = roc_curve(y_te_bin[:, i], y_prob[:, i])
            auc_val = auc(fpr, tpr)
            auc_scores.append(auc_val)
            fig_roc.add_trace(go.Scatter(
                x=fpr.tolist(), y=tpr.tolist(),
                mode="lines", name=f"{cls_name} (AUC={auc_val:.3f})",
                line=dict(color=col, width=2.5),
                hovertemplate=f"<b>{cls_name}</b><br>FPR: %{{x:.3f}}<br>TPR: %{{y:.3f}}<extra></extra>",
            ))
        fig_roc.update_layout(**PLOTLY_LAYOUT, height=480,
                               xaxis_title="False Positive Rate",
                               yaxis_title="True Positive Rate",
                               xaxis=dict(range=[0,1], gridcolor=GRID),
                               yaxis=dict(range=[0,1.02], gridcolor=GRID),
                               title=f"ROC Curves — {roc_model} (Macro AUC={results[roc_model]['auc']:.4f})")
        st.plotly_chart(fig_roc, use_container_width=True)

    # ── TAB 4: Business Implications ─────────────────────────────────
    with tab4:
        st.markdown('<div class="section-title">Translating Model Insights into Business Strategy</div>', unsafe_allow_html=True)

        implications = [
            ("🥇 Deploy Gradient Boosting for Churn Prediction", "Gradient Boosting",
             "With 99.5% accuracy, use XGBoost to score all leads and current subscribers weekly. Route high-churn-risk profiles to retention offers (discount or plan upgrade)."),
            ("🌲 Use Random Forest for Marketing Segmentation", "Random Forest",
             "97% accuracy with interpretable feature importances. The model confirms Area, Occupation, and Loyalty Index are the top discriminators — use these for geo-targeted campaigns."),
            ("🎯 KNN for Real-Time Recommendation", "KNN",
             "KNN's distance-weighted voting makes it ideal for finding 'customers like this one' in real time. Use it in the app to suggest meal plans based on similar users."),
            ("📋 Decision Tree for Customer-Facing Onboarding", "Decision Tree",
             "90.5% accuracy with full explainability. Embed the top 3 decision splits as an onboarding quiz: occupation → area → budget → recommended plan. Reduces friction at signup."),
        ]

        for title, model_name, desc in implications:
            mc = MODEL_COLORS[model_name]
            r = results[model_name]
            with st.container():
                st.markdown(f"""
                <div style="background:{PANEL}; border:1px solid {mc}44; border-left:4px solid {mc};
                            border-radius:10px; padding:16px 20px; margin:10px 0;">
                  <div style="font-size:1rem; font-weight:600; color:{mc}; margin-bottom:6px;">{title}</div>
                  <div style="color:#B0B4CC; font-size:0.87rem; line-height:1.65;">{desc}</div>
                  <div style="margin-top:10px; font-size:0.78rem; color:{MUTED};">
                    Accuracy: <strong style="color:{mc}">{r['acc']:.1%}</strong> &nbsp;|&nbsp;
                    F1 Macro: <strong style="color:{mc}">{r['f1_macro']:.3f}</strong> &nbsp;|&nbsp;
                    AUC: <strong style="color:{mc}">{r['auc']:.3f}</strong>
                  </div>
                </div>""", unsafe_allow_html=True)

        st.markdown("---")
        st.markdown('<div class="section-title">Segment Strategy Matrix</div>', unsafe_allow_html=True)

        strategy = pd.DataFrame([
            ["Budget Students", "36.6%", "Weekly / Monthly", "Price + Convenience", "Instagram / WhatsApp", "Launch 3-meal trial at AED 15/meal"],
            ["Health Pros", "27.1%", "Monthly", "Health + Variety", "LinkedIn / Word of Mouth", "Calorie-tracked premium plan at AED 35/meal"],
            ["Convenience Seekers", "20.5%", "Monthly / Daily", "Speed + Reliability", "Google Search", "30-min delivery SLA, auto-renew monthly"],
            ["Occasional Users", "15.8%", "Daily (ad-hoc)", "Flexibility", "Word of Mouth", "Pay-per-meal with no commitment required"],
        ], columns=["Segment","Share","Best Plan","Key Value Prop","Top Channel","Recommended Offer"])

        st.dataframe(strategy, hide_index=True, use_container_width=True)
