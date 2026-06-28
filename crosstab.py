"""Page 3 — Cross-Tabulation & Diagnostic Analysis"""
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from scipy.stats import chi2_contingency, kruskal
from utils import (load_data, PALETTE, SEG_ORDER, SEG_LABELS, COLORS,
                   PLOTLY_LAYOUT, BG, PANEL, TEXT, MUTED, GRID, CAT_COLS, NUM_COLS)


def cramers_v(x, y):
    ct = pd.crosstab(x, y)
    chi2, p, dof, _ = chi2_contingency(ct)
    n = ct.sum().sum()
    min_dim = min(ct.shape) - 1
    v = np.sqrt(chi2 / (n * min_dim)) if min_dim > 0 else 0
    return round(v, 4), round(p, 6), round(chi2, 2), dof


def render():
    df = load_data()

    st.markdown('<div class="page-title">🔁 Cross-Tabulation & Diagnostic Analysis</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Chi-square tests, Cramér\'s V association strength, Kruskal-Wallis H-tests, and relationship diagnostics</div>', unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["📐 Cramér's V (Chi-square)", "📊 Cross-Tab Explorer", "🔬 Kruskal-Wallis & Diagnostics"])

    # ── TAB 1: Cramér's V ────────────────────────────────────────────
    with tab1:
        results = []
        for col in CAT_COLS:
            v, p, chi2, dof = cramers_v(df["segment"], df[col])
            results.append({"Variable": col.replace("_"," ").title(),
                            "Cramér's V": v, "Chi² Stat": chi2,
                            "df": dof, "p-value": p, "Significant": "✓" if p < 0.05 else "✗"})
        assoc_df = pd.DataFrame(results).sort_values("Cramér's V", ascending=False)

        st.markdown('<div class="section-title">Association Strength: Categorical Variables × Customer Segment</div>', unsafe_allow_html=True)
        fig_cv = go.Figure()
        fig_cv.add_trace(go.Bar(
            x=assoc_df["Cramér's V"],
            y=assoc_df["Variable"],
            orientation="h",
            marker_color=["#F4845F" if s == "✓" else "#3DBFB8" for s in assoc_df["Significant"]],
            marker_line_color=BG, marker_line_width=1,
            text=[f"V={v:.3f}  p={p:.4f}" for v, p in zip(assoc_df["Cramér's V"], assoc_df["p-value"])],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Cramér's V: %{x:.4f}<extra></extra>",
        ))
        fig_cv.add_vline(x=0.10, line_dash="dash", line_color="#F4C95D",
                          annotation_text="Weak (0.10)", annotation_font_color="#F4C95D")
        fig_cv.add_vline(x=0.30, line_dash="dash", line_color="#F4845F",
                          annotation_text="Moderate (0.30)", annotation_font_color="#F4845F")
        fig_cv.add_vline(x=0.50, line_dash="dash", line_color="#FF4C61",
                          annotation_text="Strong (0.50)", annotation_font_color="#FF4C61")
        fig_cv.update_layout(**PLOTLY_LAYOUT, height=420,
                              xaxis_title="Cramér's V (0 = no association, 1 = perfect)",
                              xaxis=dict(range=[0, 1.15], gridcolor=GRID))
        st.plotly_chart(fig_cv, use_container_width=True)

        st.markdown('<div class="section-title">Chi-Square Test Results Table</div>', unsafe_allow_html=True)
        styled = assoc_df.copy()
        styled["Cramér's V"] = styled["Cramér's V"].map("{:.4f}".format)
        styled["Chi² Stat"]  = styled["Chi² Stat"].map("{:.2f}".format)
        styled["p-value"]    = styled["p-value"].map("{:.6f}".format)
        st.dataframe(styled, use_container_width=True, hide_index=True)

        st.markdown("""<div class="insight-box">
        🔍 <strong>Area in Dubai</strong> (V=0.964) and <strong>Preferred Cuisine</strong> (V=0.673) 
        are near-perfectly associated with segment — exactly as designed in the data generation process. 
        <strong>Nationality</strong> (V=0.080) and <strong>Gender</strong> (V=0.059) show no significant association (p>0.05), 
        meaning those demographics do NOT differentiate segments — an important finding for targeting strategy.</div>""",
        unsafe_allow_html=True)

    # ── TAB 2: Cross-Tab Explorer ────────────────────────────────────
    with tab2:
        col_pick = st.selectbox(
            "Select a categorical variable to cross-tabulate with Segment",
            [c.replace("_"," ").title() for c in CAT_COLS],
            index=3,
        )
        col_raw = CAT_COLS[[c.replace("_"," ").title() for c in CAT_COLS].index(col_pick)]
        v_val, p_val, chi2_val, dof_val = cramers_v(df["segment"], df[col_raw])

        c1, c2, c3 = st.columns(3)
        c1.metric("Cramér's V", f"{v_val:.4f}")
        c2.metric("Chi² Statistic", f"{chi2_val:.2f}")
        c3.metric("p-value", f"{p_val:.6f}", "Significant ✓" if p_val < 0.05 else "Not Significant ✗")

        ct = pd.crosstab(df["segment"], df[col_raw]).reindex(SEG_ORDER)
        ct.index = [SEG_LABELS[s] for s in SEG_ORDER]
        ct_pct = ct.div(ct.sum(axis=1), axis=0) * 100

        view_mode = st.radio("Display mode", ["Percentage (%)", "Raw Count"], horizontal=True)
        data_to_plot = ct_pct if view_mode == "Percentage (%)" else ct

        fig_ct = go.Figure()
        cat_palette = px.colors.qualitative.Set2
        for j, cat in enumerate(ct.columns):
            fig_ct.add_trace(go.Bar(
                name=str(cat),
                x=[SEG_LABELS[s] for s in SEG_ORDER],
                y=data_to_plot[cat].values,
                marker_color=cat_palette[j % len(cat_palette)],
                marker_line_color=BG, marker_line_width=1,
                text=[f"{v:.1f}%" if view_mode == "Percentage (%)" else str(int(v))
                      for v in data_to_plot[cat].values],
                textposition="inside",
                insidetextanchor="middle",
                hovertemplate=f"<b>{cat}</b><br>%{{x}}: %{{y:.1f}}<extra></extra>",
            ))
        fig_ct.update_layout(**PLOTLY_LAYOUT, barmode="stack", height=420,
                              yaxis_title="% within Segment" if view_mode == "Percentage (%)" else "Count",
                              yaxis=dict(gridcolor=GRID))
        st.plotly_chart(fig_ct, use_container_width=True)

        # Heatmap of cross-tab
        st.markdown('<div class="section-title">Cross-Tab Heatmap</div>', unsafe_allow_html=True)
        fig_ht = go.Figure(go.Heatmap(
            z=ct_pct.values,
            x=[str(c) for c in ct.columns],
            y=ct.index.tolist(),
            colorscale=[[0,"#1A1D27"],[0.5,"#7B61FF"],[1,"#F4845F"]],
            text=ct_pct.values.round(1),
            texttemplate="%{text}%",
            textfont=dict(size=11),
            hovertemplate="<b>%{y} × %{x}</b><br>%{z:.1f}%<extra></extra>",
            colorbar=dict(title="%", tickfont=dict(color=TEXT), titlefont=dict(color=TEXT)),
        ))
        fig_ht.update_layout(**PLOTLY_LAYOUT, height=340,
                              xaxis=dict(tickangle=-30))
        st.plotly_chart(fig_ht, use_container_width=True)

    # ── TAB 3: Kruskal-Wallis & Diagnostics ─────────────────────────
    with tab3:
        st.markdown('<div class="section-title">Kruskal-Wallis H-Test — Numeric Variables × Segment</div>', unsafe_allow_html=True)
        st.caption("Non-parametric equivalent of ANOVA. Tests whether ≥1 segment differs significantly on each numeric variable.")

        kw_results = []
        for col in NUM_COLS:
            groups = [df[df["segment"] == s][col].dropna().values for s in SEG_ORDER]
            H, p = kruskal(*groups)
            kw_results.append({"Variable": col.replace("_"," ").title(),
                                "H Statistic": round(H, 2), "p-value": round(p, 6),
                                "Significant": "✓" if p < 0.05 else "✗"})
        kw_df = pd.DataFrame(kw_results).sort_values("H Statistic", ascending=True)

        fig_kw = go.Figure(go.Bar(
            x=kw_df["H Statistic"],
            y=kw_df["Variable"],
            orientation="h",
            marker_color=["#F4845F" if s == "✓" else "#3DBFB8" for s in kw_df["Significant"]],
            marker_line_color=BG, marker_line_width=1,
            text=[f"H={h:.1f}  p={p:.4f}" for h, p in zip(kw_df["H Statistic"], kw_df["p-value"])],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>H: %{x:.2f}<extra></extra>",
        ))
        fig_kw.update_layout(**PLOTLY_LAYOUT, height=440,
                              xaxis_title="Kruskal-Wallis H Statistic",
                              xaxis=dict(gridcolor=GRID))
        st.plotly_chart(fig_kw, use_container_width=True)

        # Diagnostic: price sensitivity vs engagement (OLS line)
        st.markdown('<div class="section-title">Diagnostic — Price Sensitivity vs Engagement (OLS Regression)</div>', unsafe_allow_html=True)
        fig_diag = go.Figure()
        for seg in SEG_ORDER:
            d = df[df["segment"] == seg]
            fig_diag.add_trace(go.Scatter(
                x=d["price_sensitivity"], y=d["engagement_score"],
                mode="markers", name=SEG_LABELS[seg],
                marker=dict(color=PALETTE[seg], size=6, opacity=0.55,
                            line=dict(color=BG, width=0.5)),
                hovertemplate="<b>%{fullData.name}</b><br>Price Sens: %{x}<br>Engagement: %{y:.2f}<extra></extra>",
            ))
        x_all = df["price_sensitivity"].values
        y_all = df["engagement_score"].values
        m, b = np.polyfit(x_all, y_all, 1)
        xi = np.linspace(1, 5, 100)
        r_val = np.corrcoef(x_all, y_all)[0, 1]
        fig_diag.add_trace(go.Scatter(
            x=xi, y=m*xi + b, mode="lines",
            line=dict(color="#F4C95D", width=2.5, dash="dash"),
            name=f"OLS fit (β={m:.3f}, r={r_val:.3f})",
        ))
        fig_diag.update_layout(**PLOTLY_LAYOUT, height=400,
                                xaxis_title="Price Sensitivity (1=Low, 5=High)",
                                yaxis_title="Engagement Score",
                                xaxis=dict(tickvals=[1,2,3,4,5], gridcolor=GRID))
        st.plotly_chart(fig_diag, use_container_width=True)

        st.markdown("""<div class="insight-box">
        🔬 <strong>Diagnostic finding:</strong> Price sensitivity has a significant <em>negative</em> relationship 
        with engagement (β≈-0.28). Higher price sensitivity = lower engagement. 
        This is the core pricing dilemma for TiffinBox — the largest segment (Budget Students) 
        is the most price-elastic, meaning aggressive pricing is key for acquisition, 
        but value communication matters equally for retention.</div>""", unsafe_allow_html=True)

        # Churn risk by preferred plan
        st.markdown('<div class="section-title">Diagnostic — Avg Churn Risk by Subscription Plan × Segment</div>', unsafe_allow_html=True)
        plan_churn = df.groupby(["preferred_plan", "segment"])["churn_risk_score"].mean().unstack()
        plan_churn = plan_churn.reindex(columns=SEG_ORDER)
        fig_pc = go.Figure()
        for seg in SEG_ORDER:
            if seg in plan_churn.columns:
                fig_pc.add_trace(go.Bar(
                    name=SEG_LABELS[seg],
                    x=plan_churn.index.tolist(),
                    y=plan_churn[seg].values,
                    marker_color=PALETTE[seg],
                    marker_line_color=BG, marker_line_width=1,
                    hovertemplate=f"<b>{SEG_LABELS[seg]}</b><br>Plan: %{{x}}<br>Churn Risk: %{{y:.2f}}<extra></extra>",
                ))
        fig_pc.update_layout(**PLOTLY_LAYOUT, barmode="group", height=380,
                              xaxis_title="Preferred Subscription Plan",
                              yaxis_title="Avg Churn Risk Score",
                              yaxis=dict(range=[0, 5], gridcolor=GRID))
        st.plotly_chart(fig_pc, use_container_width=True)
