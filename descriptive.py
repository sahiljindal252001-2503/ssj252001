"""Page 2 — Descriptive Analysis"""
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import plotly.figure_factory as ff
import pandas as pd
import numpy as np
from scipy import stats
from utils import (load_data, PALETTE, SEG_ORDER, SEG_LABELS, COLORS,
                   PLOTLY_LAYOUT, BG, PANEL, TEXT, MUTED, GRID, NUM_COLS, LIKERT_COLS)


def render():
    df = load_data()

    st.markdown('<div class="page-title">📊 Descriptive Analysis</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Distribution shapes, central tendency, spread, and inter-variable correlations</div>', unsafe_allow_html=True)

    # ── Tab layout ───────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs(["📋 Stats Table", "📈 Distributions", "🔗 Correlations", "📐 Skew & Outliers"])

    # TAB 1 — Descriptive stats table
    with tab1:
        st.markdown('<div class="section-title">Numeric Variable Summary Statistics</div>', unsafe_allow_html=True)
        desc = df[NUM_COLS].describe().T.round(3)
        desc["skewness"] = df[NUM_COLS].skew().round(3)
        desc["kurtosis"] = df[NUM_COLS].kurtosis().round(3)
        desc["cv_%"]     = (desc["std"] / desc["mean"] * 100).round(1)
        desc.index = [c.replace("_", " ").title() for c in desc.index]
        desc.columns = ["Count", "Mean", "Std Dev", "Min", "Q1", "Median", "Q3", "Max", "Skewness", "Kurtosis", "CV%"]
        st.dataframe(
            desc.style
            .background_gradient(subset=["Skewness"], cmap="RdYlGn_r", vmin=-2, vmax=2)
            .background_gradient(subset=["CV%"], cmap="YlOrRd", vmin=0, vmax=60)
            .format(precision=3),
            use_container_width=True, height=480,
        )
        st.markdown("""<div class="insight-box">
        📌 <strong>Key findings:</strong> Monthly budget has the highest CV% (~35%) and a right skew (+1.38), 
        driven by ~2% high-budget outliers. Engagement score is slightly left-skewed (most respondents are positively disposed). 
        Price sensitivity has low kurtosis — responses spread fairly uniformly across all 5 Likert points.</div>""", unsafe_allow_html=True)

    # TAB 2 — Distributions
    with tab2:
        col_sel = st.selectbox(
            "Select variable to explore",
            [c.replace("_", " ").title() for c in NUM_COLS],
            index=1,
        )
        col_raw = NUM_COLS[[c.replace("_", " ").title() for c in NUM_COLS].index(col_sel)]

        c1, c2 = st.columns([1.5, 1])
        with c1:
            st.markdown(f'<div class="section-title">Distribution of {col_sel}</div>', unsafe_allow_html=True)
            fig_hist = go.Figure()
            for seg in SEG_ORDER:
                d = df[df["segment"] == seg][col_raw]
                fig_hist.add_trace(go.Histogram(
                    x=d, name=SEG_LABELS[seg],
                    marker_color=PALETTE[seg], opacity=0.65,
                    nbinsx=25,
                    hovertemplate=f"<b>{SEG_LABELS[seg]}</b><br>{col_sel}: %{{x}}<br>Count: %{{y}}<extra></extra>",
                ))
            fig_hist.update_layout(**PLOTLY_LAYOUT, barmode="overlay", height=380,
                                    xaxis_title=col_sel, yaxis_title="Count")
            st.plotly_chart(fig_hist, use_container_width=True)

        with c2:
            st.markdown('<div class="section-title">Q-Q Plot (Normality Check)</div>', unsafe_allow_html=True)
            vals = df[col_raw].dropna()
            (osm, osr), (slope, intercept, r) = stats.probplot(vals, dist="norm")
            fig_qq = go.Figure()
            fig_qq.add_trace(go.Scatter(
                x=list(osm), y=list(osr),
                mode="markers", marker=dict(color=COLORS[0], size=4, opacity=0.5),
                name="Sample Quantiles",
            ))
            fig_qq.add_trace(go.Scatter(
                x=list(osm), y=[slope * q + intercept for q in osm],
                mode="lines", line=dict(color="#F4C95D", width=2, dash="dash"),
                name=f"Normal ref (r={r:.3f})",
            ))
            fig_qq.update_layout(**PLOTLY_LAYOUT, height=380,
                                  xaxis_title="Theoretical Quantiles",
                                  yaxis_title="Sample Quantiles")
            st.plotly_chart(fig_qq, use_container_width=True)
            skew_val = df[col_raw].skew()
            kurt_val = df[col_raw].kurtosis()
            st.markdown(f"""<div class="insight-box">
            <strong>Pearson r:</strong> {r:.3f}<br>
            <strong>Skewness:</strong> {skew_val:.3f} {"(right tail)" if skew_val>0 else "(left tail)"}<br>
            <strong>Kurtosis:</strong> {kurt_val:.3f} {"(heavy tails)" if kurt_val>0 else "(light tails)"}</div>""",
            unsafe_allow_html=True)

        # Violin + strip
        st.markdown('<div class="section-title">Violin Plot — All Segments</div>', unsafe_allow_html=True)
        fig_violin = go.Figure()
        for seg in SEG_ORDER:
            d = df[df["segment"] == seg][col_raw]
            fig_violin.add_trace(go.Violin(
                y=d, x=[SEG_LABELS[seg]] * len(d),
                name=SEG_LABELS[seg],
                fillcolor=PALETTE[seg],
                line_color=PALETTE[seg],
                meanline_visible=True,
                opacity=0.75,
                box_visible=True,
                points="outliers",
                hovertemplate="<b>%{fullData.name}</b><br>Value: %{y}<extra></extra>",
            ))
        fig_violin.update_layout(**PLOTLY_LAYOUT, height=380,
                                  yaxis_title=col_sel, showlegend=False)
        st.plotly_chart(fig_violin, use_container_width=True)

    # TAB 3 — Correlations
    with tab3:
        st.markdown('<div class="section-title">Pearson Correlation Matrix</div>', unsafe_allow_html=True)
        corr = df[NUM_COLS].corr().round(3)
        labels = [c.replace("_", " ").title() for c in NUM_COLS]
        fig_corr = go.Figure(go.Heatmap(
            z=corr.values, x=labels, y=labels,
            colorscale=[[0,"#F4845F"],[0.5,"#1A1D27"],[1,"#3DBFB8"]],
            zmid=0, zmin=-1, zmax=1,
            text=corr.values.round(2),
            texttemplate="%{text}",
            textfont=dict(size=9),
            hovertemplate="<b>%{y} × %{x}</b><br>r = %{z:.3f}<extra></extra>",
            colorbar=dict(title="Pearson r", tickfont=dict(color=TEXT), titlefont=dict(color=TEXT)),
        ))
        fig_corr.update_layout(**PLOTLY_LAYOUT, height=560,
                                xaxis=dict(tickangle=-35, tickfont=dict(size=10)),
                                yaxis=dict(tickfont=dict(size=10)))
        st.plotly_chart(fig_corr, use_container_width=True)

        st.markdown('<div class="section-title">Scatter Matrix — Likert Scores</div>', unsafe_allow_html=True)
        fig_splom = px.scatter_matrix(
            df, dimensions=LIKERT_COLS[:6], color="segment",
            color_discrete_map=PALETTE,
            labels={c: c.replace("_"," ").title() for c in LIKERT_COLS},
        )
        fig_splom.update_traces(marker=dict(size=3, opacity=0.4))
        fig_splom.update_layout(**PLOTLY_LAYOUT, height=600)
        st.plotly_chart(fig_splom, use_container_width=True)

    # TAB 4 — Skew & Outliers
    with tab4:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown('<div class="section-title">Skewness — All Numeric Variables</div>', unsafe_allow_html=True)
            skews = df[NUM_COLS].skew().sort_values()
            fig_skew = go.Figure(go.Bar(
                x=skews.values, y=[c.replace("_"," ").title() for c in skews.index],
                orientation="h",
                marker_color=["#3DBFB8" if v >= 0 else "#F4845F" for v in skews.values],
                marker_line_color=BG, marker_line_width=1,
                text=[f"{v:.2f}" for v in skews.values],
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>Skewness: %{x:.3f}<extra></extra>",
            ))
            fig_skew.add_vline(x=0, line_color=MUTED, line_dash="dash")
            fig_skew.update_layout(**PLOTLY_LAYOUT, height=420,
                                    xaxis_title="Skewness Coefficient",
                                    xaxis=dict(gridcolor=GRID))
            st.plotly_chart(fig_skew, use_container_width=True)

        with c2:
            st.markdown('<div class="section-title">Outlier Count (IQR × 1.5)</div>', unsafe_allow_html=True)
            oc = {}
            for c in NUM_COLS:
                q1, q3 = df[c].quantile(0.25), df[c].quantile(0.75)
                iqr = q3 - q1
                oc[c] = ((df[c] < q1 - 1.5*iqr) | (df[c] > q3 + 1.5*iqr)).sum()
            oc_s = pd.Series(oc).sort_values()
            fig_out = go.Figure(go.Bar(
                x=oc_s.values, y=[c.replace("_"," ").title() for c in oc_s.index],
                orientation="h",
                marker_color="#F4845F",
                marker_line_color=BG, marker_line_width=1,
                text=oc_s.values, textposition="outside",
                hovertemplate="<b>%{y}</b><br>Outliers: %{x}<extra></extra>",
            ))
            fig_out.update_layout(**PLOTLY_LAYOUT, height=420,
                                   xaxis_title="# Outliers Detected")
            st.plotly_chart(fig_out, use_container_width=True)

        st.markdown('<div class="section-title">Segment-Wise Mean Likert Scores — Grouped Bar</div>', unsafe_allow_html=True)
        seg_means = df.groupby("segment")[LIKERT_COLS].mean().reindex(SEG_ORDER).round(2)
        fig_likert = go.Figure()
        for seg in SEG_ORDER:
            fig_likert.add_trace(go.Bar(
                name=SEG_LABELS[seg],
                x=[c.replace("_"," ").title() for c in LIKERT_COLS],
                y=seg_means.loc[seg].values,
                marker_color=PALETTE[seg],
                marker_line_color=BG, marker_line_width=1,
                hovertemplate="<b>" + SEG_LABELS[seg] + "</b><br>%{x}: %{y:.2f}<extra></extra>",
            ))
        fig_likert.add_hline(y=3, line_dash="dot", line_color=MUTED,
                              annotation_text="Neutral (3)", annotation_font_color=MUTED)
        fig_likert.update_layout(**PLOTLY_LAYOUT, barmode="group", height=400,
                                  yaxis=dict(range=[0, 5.5], gridcolor=GRID),
                                  yaxis_title="Mean Score (1–5)")
        st.plotly_chart(fig_likert, use_container_width=True)
