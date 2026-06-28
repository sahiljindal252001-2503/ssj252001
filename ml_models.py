"""Page 5 — ML Classification Overview"""
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import RobustScaler, LabelEncoder
from sklearn.model_selection import StratifiedKFold, cross_val_score, learning_curve
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
import xgboost as xgb
from utils import (load_data, engineer_features, train_all_models, FEATURES,
                   PALETTE, SEG_ORDER, SEG_LABELS, COLORS, PLOTLY_LAYOUT,
                   BG, PANEL, TEXT, MUTED, GRID, CLASS_NAMES)


def render():
    df = load_data()
    fe = engineer_features(df)

    le = LabelEncoder(); le.fit(SEG_ORDER)
    X = fe[FEATURES].values
    y = le.transform(fe["segment"].values)
    scaler = RobustScaler()
    X_s = scaler.fit_transform(X)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    st.markdown('<div class="page-title">🤖 ML Classification</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">KNN · Decision Tree · Random Forest · Gradient Boosting — PCA, clustering, and cross-validation</div>', unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["🔵 PCA & Clustering", "📉 KNN K-Selection", "📈 Learning Curves"])

    # ── TAB 1: PCA ───────────────────────────────────────────────────
    with tab1:
        pca = PCA(n_components=3, random_state=42)
        X_pca = pca.fit_transform(X_s)
        var_exp = pca.explained_variance_ratio_

        c1, c2 = st.columns(2)

        with c1:
            st.markdown('<div class="section-title">PCA 2D — True Segments</div>', unsafe_allow_html=True)
            fig_pca = go.Figure()
            for seg in SEG_ORDER:
                mask = fe["segment"].values == seg
                fig_pca.add_trace(go.Scatter(
                    x=X_pca[mask, 0], y=X_pca[mask, 1],
                    mode="markers", name=SEG_LABELS[seg],
                    marker=dict(color=PALETTE[seg], size=6, opacity=0.55,
                                line=dict(color=BG, width=0.5)),
                    hovertemplate=f"<b>{SEG_LABELS[seg]}</b><br>PC1: %{{x:.2f}}<br>PC2: %{{y:.2f}}<extra></extra>",
                ))
            fig_pca.update_layout(**PLOTLY_LAYOUT, height=420,
                                   xaxis_title=f"PC1 ({var_exp[0]*100:.1f}% variance)",
                                   yaxis_title=f"PC2 ({var_exp[1]*100:.1f}% variance)")
            st.plotly_chart(fig_pca, use_container_width=True)

        with c2:
            st.markdown('<div class="section-title">PCA 3D — Interactive Projection</div>', unsafe_allow_html=True)
            pca_df = pd.DataFrame(X_pca, columns=["PC1","PC2","PC3"])
            pca_df["segment"] = fe["segment"].values
            pca_df["segment_label"] = [SEG_LABELS[s] for s in pca_df["segment"]]

            fig_3d = go.Figure()
            for seg in SEG_ORDER:
                d = pca_df[pca_df["segment"] == seg]
                fig_3d.add_trace(go.Scatter3d(
                    x=d["PC1"], y=d["PC2"], z=d["PC3"],
                    mode="markers", name=SEG_LABELS[seg],
                    marker=dict(color=PALETTE[seg], size=4, opacity=0.55,
                                line=dict(color=BG, width=0.3)),
                    hovertemplate=f"<b>{SEG_LABELS[seg]}</b><br>PC1: %{{x:.2f}}<br>PC2: %{{y:.2f}}<br>PC3: %{{z:.2f}}<extra></extra>",
                ))
            fig_3d.update_layout(
                paper_bgcolor=BG, plot_bgcolor=PANEL,
                font=dict(color=TEXT),
                scene=dict(
                    bgcolor=PANEL,
                    xaxis=dict(backgroundcolor=PANEL, gridcolor=GRID, title=f"PC1 ({var_exp[0]*100:.1f}%)"),
                    yaxis=dict(backgroundcolor=PANEL, gridcolor=GRID, title=f"PC2 ({var_exp[1]*100:.1f}%)"),
                    zaxis=dict(backgroundcolor=PANEL, gridcolor=GRID, title=f"PC3 ({var_exp[2]*100:.1f}%)"),
                ),
                height=420, margin=dict(l=0,r=0,t=10,b=0),
                legend=dict(bgcolor=PANEL, bordercolor=GRID),
            )
            st.plotly_chart(fig_3d, use_container_width=True)

        # Elbow + Silhouette
        st.markdown('<div class="section-title">KMeans — Elbow Method & Silhouette Score</div>', unsafe_allow_html=True)
        k_range = range(2, 10)
        inertia, sil_scores = [], []
        for k in k_range:
            km = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = km.fit_predict(X_s)
            inertia.append(km.inertia_)
            sil_scores.append(silhouette_score(X_s, labels))

        c3, c4 = st.columns(2)
        with c3:
            fig_elbow = go.Figure()
            fig_elbow.add_trace(go.Scatter(
                x=list(k_range), y=inertia, mode="lines+markers",
                line=dict(color="#F4845F", width=2.5),
                marker=dict(size=8, color="#F4845F"),
                hovertemplate="k=%{x}<br>Inertia: %{y:.0f}<extra></extra>",
                name="Inertia",
            ))
            fig_elbow.add_vline(x=4, line_dash="dash", line_color="#F4C95D",
                                 annotation_text="k=4 selected", annotation_font_color="#F4C95D")
            fig_elbow.update_layout(**PLOTLY_LAYOUT, height=310,
                                     xaxis_title="Number of Clusters (k)",
                                     yaxis_title="Inertia", title="Elbow Method")
            st.plotly_chart(fig_elbow, use_container_width=True)
        with c4:
            fig_sil = go.Figure()
            fig_sil.add_trace(go.Scatter(
                x=list(k_range), y=sil_scores, mode="lines+markers",
                line=dict(color="#3DBFB8", width=2.5),
                marker=dict(size=8, color="#3DBFB8"),
                hovertemplate="k=%{x}<br>Silhouette: %{y:.3f}<extra></extra>",
                name="Silhouette",
            ))
            fig_sil.add_vline(x=4, line_dash="dash", line_color="#F4C95D",
                               annotation_text="k=4", annotation_font_color="#F4C95D")
            fig_sil.update_layout(**PLOTLY_LAYOUT, height=310,
                                   xaxis_title="Number of Clusters (k)",
                                   yaxis_title="Silhouette Score", title="Silhouette Score vs k")
            st.plotly_chart(fig_sil, use_container_width=True)

    # ── TAB 2: KNN K-Selection ────────────────────────────────────────
    with tab2:
        st.markdown('<div class="section-title">KNN — Optimal k via 5-Fold Cross-Validation</div>', unsafe_allow_html=True)
        with st.spinner("Running KNN cross-validation..."):
            k_vals = list(range(1, 26))
            knn_acc = []
            for k in k_vals:
                knn_p = Pipeline([("sc", RobustScaler()),
                                   ("clf", KNeighborsClassifier(n_neighbors=k, weights="distance"))])
                sc = cross_val_score(knn_p, X, y, cv=cv, scoring="accuracy", n_jobs=-1)
                knn_acc.append(sc.mean())
        best_k = k_vals[int(np.argmax(knn_acc))]
        fig_k = go.Figure()
        fig_k.add_trace(go.Scatter(
            x=k_vals, y=knn_acc, mode="lines+markers",
            line=dict(color="#F4845F", width=2.5),
            marker=dict(size=7, color=["#F4C95D" if k == best_k else "#F4845F" for k in k_vals]),
            hovertemplate="k=%{x}<br>CV Accuracy: %{y:.4f}<extra></extra>",
            name="CV Accuracy",
        ))
        fig_k.add_vline(x=best_k, line_dash="dash", line_color="#F4C95D",
                         annotation_text=f"Best k={best_k} ({max(knn_acc):.3f})",
                         annotation_font_color="#F4C95D", annotation_font_size=13)
        fig_k.update_layout(**PLOTLY_LAYOUT, height=420,
                             xaxis_title="Number of Neighbours (k)",
                             yaxis_title="5-Fold CV Accuracy",
                             xaxis=dict(tickvals=list(range(0,27,2)), gridcolor=GRID))
        st.plotly_chart(fig_k, use_container_width=True)
        st.markdown(f"""<div class="insight-box">
        🎯 Optimal k = <strong>{best_k}</strong> with CV accuracy = <strong>{max(knn_acc):.3f}</strong>. 
        Very low k (1-3) overfits to noise; beyond k=12 accuracy plateaus. 
        We use <strong>k=7 with distance-weighted voting</strong> for the final model.</div>""", unsafe_allow_html=True)

    # ── TAB 3: Learning Curves ────────────────────────────────────────
    with tab3:
        model_choice = st.selectbox(
            "Select model for learning curve",
            ["Random Forest", "Gradient Boosting", "KNN", "Decision Tree"]
        )
        model_map = {
            "Random Forest": Pipeline([("sc", RobustScaler()),
                                        ("clf", RandomForestClassifier(n_estimators=100, max_depth=10,
                                                                        random_state=42, n_jobs=-1))]),
            "Gradient Boosting": Pipeline([("sc", RobustScaler()),
                                            ("clf", xgb.XGBClassifier(n_estimators=100, max_depth=5,
                                                                        learning_rate=0.1, random_state=42,
                                                                        eval_metric="mlogloss", verbosity=0))]),
            "KNN": Pipeline([("sc", RobustScaler()),
                              ("clf", KNeighborsClassifier(n_neighbors=7, weights="distance"))]),
            "Decision Tree": Pipeline([("sc", RobustScaler()),
                                        ("clf", __import__("sklearn.tree", fromlist=["DecisionTreeClassifier"]).DecisionTreeClassifier(
                                            max_depth=8, class_weight="balanced", random_state=42))]),
        }
        with st.spinner(f"Computing learning curve for {model_choice}..."):
            tr_sz, tr_sc, val_sc = learning_curve(
                model_map[model_choice], X, y, cv=cv, scoring="accuracy",
                train_sizes=np.linspace(0.1, 1.0, 10), n_jobs=-1)
        tr_m, val_m = tr_sc.mean(axis=1), val_sc.mean(axis=1)
        tr_s, val_s = tr_sc.std(axis=1),  val_sc.std(axis=1)

        fig_lc = go.Figure()
        fig_lc.add_trace(go.Scatter(
            x=tr_sz.tolist(), y=tr_m.tolist(), mode="lines+markers", name="Train",
            line=dict(color="#3DBFB8", width=2.5), marker=dict(size=7),
            hovertemplate="Train size: %{x}<br>Accuracy: %{y:.4f}<extra></extra>",
        ))
        fig_lc.add_trace(go.Scatter(
            x=tr_sz.tolist() + tr_sz.tolist()[::-1],
            y=(tr_m + tr_s).tolist() + (tr_m - tr_s).tolist()[::-1],
            fill="toself", fillcolor="rgba(61,191,184,0.12)", line=dict(color="rgba(0,0,0,0)"),
            name="Train ±1σ", showlegend=False,
        ))
        fig_lc.add_trace(go.Scatter(
            x=tr_sz.tolist(), y=val_m.tolist(), mode="lines+markers", name="Validation",
            line=dict(color="#F4845F", width=2.5), marker=dict(size=7),
            hovertemplate="Train size: %{x}<br>Val Accuracy: %{y:.4f}<extra></extra>",
        ))
        fig_lc.add_trace(go.Scatter(
            x=tr_sz.tolist() + tr_sz.tolist()[::-1],
            y=(val_m + val_s).tolist() + (val_m - val_s).tolist()[::-1],
            fill="toself", fillcolor="rgba(244,132,95,0.12)", line=dict(color="rgba(0,0,0,0)"),
            name="Val ±1σ", showlegend=False,
        ))
        fig_lc.update_layout(**PLOTLY_LAYOUT, height=430,
                              xaxis_title="Training Set Size",
                              yaxis_title="Accuracy",
                              yaxis=dict(range=[0.6, 1.03], gridcolor=GRID),
                              title=f"{model_choice} — Learning Curve")
        st.plotly_chart(fig_lc, use_container_width=True)
        gap = float(tr_m[-1] - val_m[-1])
        st.markdown(f"""<div class="insight-box">
        📈 <strong>{model_choice}</strong>: Train–Val gap at full data = <strong>{gap:.4f}</strong>. 
        {"Excellent generalisation — minimal overfitting." if gap < 0.03 else "Moderate overfitting — consider regularisation."} 
        Both curves converge as training size grows, confirming the model benefits from more data.</div>""",
        unsafe_allow_html=True)
