from pathlib import Path
import sys
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from app.logic import load_data, load_model, predict_one
from experiments import make_pipeline, choose_threshold, calculate_metrics, CV
import json

st.set_page_config(
    page_title="Maintenance Prédictive",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# Identité visuelle
# -----------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root {
  --ink:#172b3a; --muted:#718391; --blue:#245b78; --blue2:#eaf2f7;
  --teal:#168b86; --teal2:#e5f4f1; --amber:#d58b35; --red:#c65b58;
  --paper:#f5f7f9; --line:#e2e8ed;
}
html, body, [class*="css"] {font-family:'DM Sans',sans-serif;color:var(--ink)}
.stApp {background:linear-gradient(180deg,#f8fafb 0%,#f1f5f7 100%)}
[data-testid="stSidebar"] {background:linear-gradient(180deg,#18394d 0%,#102b3d 100%);border-right:1px solid #24485c}
[data-testid="stSidebar"] * {color:#edf5f7}
[data-testid="stSidebar"] [data-testid="stRadio"] label {padding:10px 12px;border-radius:12px;margin:3px 0;font-weight:600}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {background:#28516a}
[data-testid="stSidebar"] [data-testid="stRadio"] [aria-checked="true"] {background:#2b5b70}
.block-container {padding-top:1.6rem;padding-bottom:3rem;max-width:1500px}
h1,h2,h3 {font-family:'Manrope',sans-serif;letter-spacing:-.035em;color:var(--ink)}
.hero {background:linear-gradient(115deg,#17384d 0%,#245b78 60%,#168b86 100%);padding:30px 32px;border-radius:22px;color:white;margin-bottom:22px;box-shadow:0 14px 34px rgba(20,54,73,.14)}
.hero h1 {color:white;font-size:clamp(27px,3vw,38px);margin:5px 0 8px;line-height:1.12}
.hero p {color:#d8e8ed;margin:0;font-size:14px;max-width:760px}
.eyebrow {font-size:11px;letter-spacing:.15em;text-transform:uppercase;color:#a9d9d6;font-weight:800}
.kpi {background:#fff;border:1px solid var(--line);border-radius:17px;padding:17px 19px;box-shadow:0 5px 18px rgba(22,52,70,.04);min-height:112px}
.kpi-label {font-size:12px;color:#748795;font-weight:700;letter-spacing:.02em}
.kpi-value {font-family:'Manrope';font-size:28px;font-weight:800;color:#1b3c50;margin-top:8px}
.kpi-note {font-size:11px;color:#8a9aa5;margin-top:4px}
.panel {background:#fff;border:1px solid var(--line);border-radius:18px;padding:19px 21px;box-shadow:0 5px 18px rgba(22,52,70,.035)}
.section-title {font-family:'Manrope';font-size:19px;font-weight:800;color:#1b3c50;margin:8px 0 3px}
.section-sub {font-size:12px;color:#82929d;margin-bottom:14px}
div[data-testid="stMetric"] {background:white;border:1px solid var(--line);padding:14px 16px;border-radius:15px}
.stButton>button, .stFormSubmitButton>button {border-radius:12px;font-weight:700;border:0;background:#176f79;color:white;padding:.68rem 1rem;transition:all .2s ease}
.stButton>button:hover, .stFormSubmitButton>button:hover {background:#125b65;color:white;transform:translateY(-1px);box-shadow:0 6px 14px rgba(23,111,121,.18)}
[data-testid="stAlert"] {border-radius:14px;border-width:1px}
[data-testid="stTabs"] button {font-weight:700}
div[data-testid="stSelectbox"] label, div[data-testid="stNumberInput"] label {font-weight:650;color:#304c5c}
hr {border-color:#e4eaee}
.small-muted {font-size:12px;color:#81919c}
.risk-card {border-radius:18px;padding:22px 24px;background:#fff;border:1px solid var(--line);box-shadow:0 8px 24px rgba(25,55,72,.06)}
.risk-score {font-family:'Manrope';font-size:42px;font-weight:800;line-height:1.05}
.footer {margin-top:36px;padding-top:15px;border-top:1px solid #e1e8ed;color:#8a99a3;font-size:11px}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def get_data():
    return load_data()

@st.cache_resource
def get_assets():
    return load_model()


@st.cache_data(show_spinner="Évaluation du découpage sélectionné…")
def evaluate_split_sensitivity(model_name, strategy, train_percent):
    """Réévalue une configuration sur un découpage choisi, sans régler le seuil sur le test."""
    from experiments import TARGET, EXCLUDED
    X = df_cache.drop(columns=EXCLUDED)
    y = df_cache[TARGET].astype(int)
    test_size = 1 - train_percent / 100
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    result_ref = next(
        item for item in exp_cache["models"]
        if item["model"] == model_name and item["strategy"] == strategy
    )
    pipeline, _ = make_pipeline(model_name, strategy)
    pipeline.set_params(**result_ref["best_params"])
    score_method = "decision_function" if model_name == "SVM RBF" else "predict_proba"
    oof_raw = cross_val_predict(pipeline, X_train, y_train, cv=CV, method=score_method, n_jobs=1)
    oof_scores = oof_raw[:, 1] if getattr(oof_raw, "ndim", 1) == 2 else oof_raw
    default_threshold = 0.0 if model_name == "SVM RBF" else 0.5
    threshold_value = default_threshold if strategy == "sans équilibrage" else choose_threshold(y_train.to_numpy(), oof_scores)
    fitted = pipeline.fit(X_train, y_train)
    test_raw = fitted.decision_function(X_test) if model_name == "SVM RBF" else fitted.predict_proba(X_test)[:, 1]
    metrics = calculate_metrics(y_test, test_raw, threshold_value)
    return {
        "train_rows": int(len(X_train)), "test_rows": int(len(X_test)),
        "train_failures": int(y_train.sum()), "test_failures": int(y_test.sum()),
        "threshold": float(threshold_value), **metrics
    }

df = get_data()
model, meta = get_assets()
threshold = float(meta["threshold"])
FAILURE_COLS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
NUMERIC = ["Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]

# Palette commune de l’application : bleu profond, turquoise et ambre.
THEME_COLORS = {"navy": "#245b78", "teal": "#168b86", "amber": "#d58b35", "muted": "#8298a5"}
MODEL_COLORS = {"Régression logistique": THEME_COLORS["navy"], "Random Forest": THEME_COLORS["teal"], "SVM RBF": THEME_COLORS["amber"]}
STRATEGY_COLORS = {"sans équilibrage": THEME_COLORS["navy"], "class_weight": THEME_COLORS["teal"], "SMOTENC": THEME_COLORS["amber"]}

# -----------------------------------------------------------------------------
# Navigation
# -----------------------------------------------------------------------------
PAGES = {
    "🏭  Vue d'ensemble": "home",
    "📊  Explorer les données": "explore",
    "🎯  Performances du modèle": "performance",
    "🧪  Expériences comparatives": "experiments",
    "🚨  Diagnostic d'une machine": "diagnostic",
    "🧠  Variables influentes": "features",
}
with st.sidebar:
    st.markdown("<div style='font-size:31px;margin:8px 0 0'>🏭</div><div style='font-family:Manrope;font-size:19px;font-weight:800;line-height:1.2'>Maintenance<br>Prédictive</div><div style='font-size:11px;color:#b9cbd4;margin:8px 0 20px'>SURVEILLANCE INTELLIGENTE DES ÉQUIPEMENTS</div>", unsafe_allow_html=True)
    st.markdown("<div style='font-size:10px;letter-spacing:.14em;color:#9bb5c2;font-weight:800;margin:0 0 8px'>ESPACE DE TRAVAIL</div>", unsafe_allow_html=True)
    selected_page = st.radio("Navigation", list(PAGES.keys()), label_visibility="collapsed")
    page = PAGES[selected_page]
    st.markdown("---")
    st.markdown("<div style='font-size:12px;color:#d6e4e9;font-weight:700'>🟢 Modèle chargé</div>", unsafe_allow_html=True)
    st.caption("Outil d'aide à la décision. Toute alerte doit être vérifiée par un professionnel de maintenance.")

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def hero(kicker, title, subtitle):
    st.markdown(f"<div class='hero'><div class='eyebrow'>{kicker}</div><h1>{title}</h1><p>{subtitle}</p></div>", unsafe_allow_html=True)

def kpi(label, value, note):
    st.markdown(f"<div class='kpi'><div class='kpi-label'>{label}</div><div class='kpi-value'>{value}</div><div class='kpi-note'>{note}</div></div>", unsafe_allow_html=True)

def section(title, subtitle=""):
    st.markdown(f"<div class='section-title'>{title}</div><div class='section-sub'>{subtitle}</div>", unsafe_allow_html=True)

def chart_style(fig, height=330):
    fig.update_layout(height=height, margin=dict(l=8,r=8,t=58,b=8), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="white", font=dict(family="DM Sans",color="#536977"), legend_title_text="", title_x=0.02)
    fig.update_xaxes(showgrid=False,zeroline=False)
    fig.update_yaxes(gridcolor="#edf1f4",zeroline=False)
    return fig

def risk_level(score):
    if score >= threshold:
        return "ÉLEVÉ", "#c65b58", "🚨", "Une inspection prioritaire est recommandée."
    if score >= 0.10:
        return "VIGILANCE", "#d58b35", "⚠️", "Renforcer la surveillance et vérifier les mesures."
    return "FAIBLE", "#168b86", "🟢", "Poursuivre la surveillance habituelle."

@st.dialog("Résultat du diagnostic")
def show_alert_dialog(score, level, color, emoji, advice):
    st.markdown(f"<div style='font-size:13px;color:#7a8b96;font-weight:700'>ÉVALUATION DU FONCTIONNEMENT</div><div style='font-family:Manrope;font-size:34px;font-weight:800;color:{color};margin:8px 0'>{emoji} RISQUE {level}</div><div style='font-size:17px;margin-bottom:8px'>Score estimé : <b>{score:.1%}</b></div><div style='color:#637784'>{advice}</div>", unsafe_allow_html=True)
    if score >= threshold:
        st.error("Alerte : le score dépasse le seuil de décision du modèle. Faites vérifier la machine par un opérateur qualifié.")
    elif score >= 0.10:
        st.warning("Attention : le score indique un niveau de vigilance. Contrôlez les conditions de fonctionnement.")
    else:
        st.success("Aucune alerte de panne selon le seuil de triage de l'interface. Cela ne garantit pas l'absence de panne.")
    if st.button("Fermer", use_container_width=True):
        st.rerun()

failure_rate = float(df["Machine failure"].mean() * 100)
failures = int(df["Machine failure"].sum())
normal = len(df) - failures
df_cache = df
exp_cache = json.loads((ROOT / "artifacts" / "experiment_results.json").read_text(encoding="utf-8"))

# -----------------------------------------------------------------------------
# 1. Vue d'ensemble
# -----------------------------------------------------------------------------
if page == "home":
    left, right = st.columns([1.3, 1], vertical_alignment="center")
    with left:
        hero("CENTRE DE SURVEILLANCE INDUSTRIELLE", "Anticiper les défaillances.\nAgir au bon moment.", "Une interface d'aide à la décision pour explorer les signaux de fonctionnement, comprendre les performances du modèle et évaluer le risque d'une machine.")
    with right:
        st.image(str(ROOT / "assets" / "atelier_industriel.png"), use_container_width=True)
    a,b,c,d = st.columns(4)
    with a: kpi("OBSERVATIONS ANALYSÉES", f"{len(df):,}", "Mesures de fonctionnement")
    with b: kpi("DÉFAILLANCES OBSERVÉES", f"{failures:,}", f"{failure_rate:.2f} % des observations")
    with c: kpi("FONCTIONNEMENTS NORMAUX", f"{normal:,}", f"{100-failure_rate:.2f} % des observations")
    with d: kpi("SEUIL DE DÉTECTION", f"{threshold:.2f}", "Score à partir duquel une panne est signalée")
    st.write("")
    left, right = st.columns([1.05, 1])
    with left:
        section("📈 Répartition des observations", "La classe des défaillances est minoritaire : le rappel et la précision sont donc essentiels.")
        counts = pd.DataFrame({"État": ["Fonctionnement normal", "Défaillance"], "Nombre": [normal, failures]})
        fig = px.pie(counts, names="État", values="Nombre", hole=.68, color="État", color_discrete_map={"Fonctionnement normal":"#cbd9e1","Défaillance":"#168b86"}, title="Répartition des observations par état")
        fig.update_traces(textinfo="percent+label", textposition="outside")
        st.plotly_chart(chart_style(fig, 310), use_container_width=True)
    with right:
        section("🛠️ Principaux modes de défaillance", "Les catégories peuvent se chevaucher : une observation peut contenir plusieurs indicateurs.")
        mode_counts = df[FAILURE_COLS].sum().sort_values()
        labels = {"TWF":"Usure de l'outil", "HDF":"Dissipation thermique", "PWF":"Puissance", "OSF":"Surcharge", "RNF":"Aléatoire"}
        modes = pd.DataFrame({"Mode": [labels[x] for x in mode_counts.index], "Nombre": mode_counts.values})
        fig = px.bar(modes, x="Nombre", y="Mode", orientation="h", text="Nombre", color="Nombre", color_continuous_scale=["#cfe5e5","#168b86"], title="Nombre d'observations par mode de défaillance")
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(chart_style(fig, 310), use_container_width=True)
    section("Taux de défaillance selon le type de produit", "Comparer la fréquence des défaillances parmi les types L, M et H.")
    by_type = df.groupby("Type")["Machine failure"].mean().mul(100).reset_index(name="Taux de défaillance (%)")
    fig = px.bar(by_type, x="Type", y="Taux de défaillance (%)", text=by_type["Taux de défaillance (%)"].map(lambda v:f"{v:.2f}%"), color_discrete_sequence=[THEME_COLORS["teal"]])
    fig.update_layout(yaxis_title="Défaillances (%)", xaxis_title="Type de produit")
    st.plotly_chart(chart_style(fig, 280), use_container_width=True)
    st.markdown("<div class='panel'><b>💡 Comment utiliser cet espace ?</b><br><br>📊 Explorez les données pour repérer les tendances. &nbsp;&nbsp; 🎯 Consultez les performances pour comprendre les erreurs du modèle. &nbsp;&nbsp; 🚨 Testez des paramètres dans le diagnostic pour obtenir une estimation du risque et une recommandation.</div>", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 2. Exploration
# -----------------------------------------------------------------------------
elif page == "explore":
    hero("EXPLORATION", "Lire les signaux de fonctionnement", "Explorer les mesures, comparer les observations normales et celles associées à une défaillance, et vérifier la qualité des données.")
    missing = int(df.isna().sum().sum())
    duplicates = int(df.duplicated().sum())
    a,b,c,d = st.columns(4)
    with a: kpi("VARIABLES", str(df.shape[1]), "Informations disponibles")
    with b: kpi("VALEURS MANQUANTES", str(missing), "Sur l'ensemble des données")
    with c: kpi("DOUBLONS", str(duplicates), "Lignes identiques")
    with d: kpi("TAUX DE DÉFAILLANCE", f"{failure_rate:.2f}%", "Part de la classe minoritaire")
    tab1,tab2,tab3 = st.tabs(["📉 Mesures opérationnelles", "🧰 Modes de panne", "🔎 Qualité & relations"])
    with tab1:
        variable = st.selectbox("Choisir une mesure", NUMERIC, format_func=lambda x: {NUMERIC[0]:"Température de l'air (K)", NUMERIC[1]:"Température du procédé (K)", NUMERIC[2]:"Vitesse de rotation (tr/min)", NUMERIC[3]:"Couple (Nm)", NUMERIC[4]:"Usure de l'outil (min)"}[x])
        temp = df[[variable, "Machine failure"]].copy()
        temp["État"] = temp["Machine failure"].map({0:"Normal",1:"Défaillance"})
        fig = px.histogram(temp, x=variable, color="État", nbins=42, barmode="overlay", opacity=.72, color_discrete_map={"Normal":"#9eb5c2","Défaillance":"#168b86"}, title=f"Distribution de {variable} selon l'état de la machine")
        st.plotly_chart(chart_style(fig, 350), use_container_width=True)
        fig2 = px.box(temp, x="État", y=variable, color="État", points=False, color_discrete_map={"Normal":"#9eb5c2","Défaillance":"#168b86"}, title=f"Comparaison de {variable} selon l'état de la machine")
        st.plotly_chart(chart_style(fig2, 300), use_container_width=True)
    with tab2:
        mode_summary = pd.DataFrame({"Code": FAILURE_COLS, "Nombre": [int(df[x].sum()) for x in FAILURE_COLS]})
        mode_summary["Mode"] = mode_summary["Code"].map({"TWF":"Usure de l'outil", "HDF":"Dissipation thermique", "PWF":"Puissance", "OSF":"Surcharge", "RNF":"Aléatoire"})
        fig = px.bar(mode_summary, x="Mode", y="Nombre", text="Nombre", color="Mode", color_discrete_sequence=["#245b78","#168b86","#d58b35","#c65b58","#8298a5"], title="Fréquence des indicateurs de panne")
        st.plotly_chart(chart_style(fig, 330), use_container_width=True)
        st.info("Les indicateurs de modes ne sont pas mutuellement exclusifs. Leur somme ne correspond pas nécessairement au nombre total de défaillances.")
    with tab3:
        st.markdown("**Contrôle de qualité**")
        st.dataframe(pd.DataFrame({"Contrôle":["Valeurs manquantes","Lignes dupliquées","Observations","Variables"],"Résultat":[missing,duplicates,len(df),df.shape[1]]}), hide_index=True, use_container_width=True)
        corr = df[NUMERIC + ["Machine failure"]].corr(numeric_only=True)[["Machine failure"]].drop("Machine failure").sort_values("Machine failure")
        corr = corr.reset_index().rename(columns={"index":"Mesure", "Machine failure":"Corrélation avec la défaillance"})
        fig = px.bar(corr, x="Corrélation avec la défaillance", y="Mesure", orientation="h", color="Corrélation avec la défaillance", color_continuous_scale="RdBu", title="Corrélation linéaire entre les mesures et la défaillance")
        st.plotly_chart(chart_style(fig, 330), use_container_width=True)
        st.caption("Une corrélation décrit une association statistique ; elle ne prouve pas une relation de cause à effet.")

# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
# 3. Performances des modèles
# -----------------------------------------------------------------------------
elif page == "performance":
    hero("ÉVALUATION", "Comparer les performances des modèles",
         "Sélectionner un modèle et une stratégie pour examiner ses indicateurs, ses erreurs et ses courbes d'évaluation.")
    exp = json.loads((ROOT / "artifacts" / "experiment_results.json").read_text(encoding="utf-8"))
    model_names = ["Régression logistique", "Random Forest", "SVM RBF"]
    selected_model_name = st.selectbox("Modèle à examiner", model_names, key="performance_model")
    strategies = ["sans équilibrage", "class_weight", "SMOTENC"]
    selected_strategy = st.selectbox("Stratégie de traitement du déséquilibre", strategies, key="performance_strategy")
    row = next(item for item in exp["models"] if item["model"] == selected_model_name and item["strategy"] == selected_strategy)

    st.markdown(f"**Configuration :** {selected_model_name} · {selected_strategy} · seuil : {row['threshold']:.3f}")
    a,b,c,d = st.columns(4)
    with a: kpi("PRÉCISION", f"{row['precision']:.1%}", "Part des alertes qui sont correctes")
    with b: kpi("RAPPEL", f"{row['recall']:.1%}", "Part des défaillances détectées")
    with c: kpi("F1-SCORE", f"{row['f1']:.3f}", "Équilibre précision / rappel")
    with d: kpi("F2-SCORE", f"{row['f2']:.3f}", "Accorde davantage de poids au rappel")

    left, right = st.columns([1,1])
    with left:
        section("Matrice de confusion", "Les lignes représentent la réalité et les colonnes les prédictions.")
        cm = np.array(row["confusion_matrix"])
        fig = px.imshow(
            cm, text_auto=True,
            x=["Prédit : normal", "Prédit : défaillance"],
            y=["Réel : normal", "Réel : défaillance"],
            color_continuous_scale=[[0, "#e5f4f1"], [0.5, "#78bdb5"], [1, THEME_COLORS["teal"]]],
            labels={"x":"Classe prédite", "y":"Classe réelle", "color":"Effectif"}
        )
        fig.update_layout(title=f"Matrice de confusion — {selected_model_name}", title_x=0.02)
        st.plotly_chart(chart_style(fig, 340), use_container_width=True)
    with right:
        section("Indicateurs complémentaires", "Mesures complémentaires pour tenir compte du déséquilibre des classes.")
        extra = pd.DataFrame({
            "Indicateur":["Accuracy","ROC-AUC","PR-AUC","Balanced Accuracy","Spécificité","MCC"],
            "Valeur":[row["accuracy"],row["roc_auc"],row["pr_auc"],row["balanced_accuracy"],row["specificity"],row["mcc"]]
        })
        fig = px.bar(extra, x="Valeur", y="Indicateur", orientation="h", text=extra["Valeur"].map(lambda x:f"{x:.3f}"), color_discrete_sequence=[THEME_COLORS["teal"]])
        fig.update_layout(title="Indicateurs complémentaires", title_x=0.02, xaxis_range=[0,1])
        st.plotly_chart(chart_style(fig, 340), use_container_width=True)

    st.caption(f"Faux positifs : {row['fp']} · Pannes manquées : {row['fn']} · Pannes détectées : {row['tp']} · Machines normales correctement identifiées : {row['tn']}.")
    if selected_model_name == "SVM RBF":
        st.info("Le SVM utilise une marge de décision. Son seuil n'a pas la même interprétation qu'un seuil de probabilité.")
    st.markdown("---")
    section("Courbes d'évaluation", "Les courbes sont calculées sur le même jeu de test, conservé à sa distribution naturelle.")
    roc = row["roc_curve"]
    pr = row["pr_curve"]
    left, right = st.columns(2)
    with left:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=roc["fpr"], y=roc["tpr"], mode="lines", name=f"{selected_model_name} (AUC={row['roc_auc']:.3f})", line=dict(color=MODEL_COLORS[selected_model_name], width=3)))
        fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines", name="Référence aléatoire", line=dict(dash="dash", color=THEME_COLORS["muted"])))
        fig.update_layout(title="Courbe ROC", xaxis_title="Taux de faux positifs", yaxis_title="Taux de vrais positifs")
        st.plotly_chart(chart_style(fig, 330), use_container_width=True)
    with right:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=pr["recall"], y=pr["precision"], mode="lines", name=f"{selected_model_name} (AP={row['pr_auc']:.3f})", line=dict(color=MODEL_COLORS[selected_model_name], width=3)))
        fig.update_layout(title="Courbe Precision-Recall", xaxis_title="Rappel", yaxis_title="Précision", xaxis_range=[0,1], yaxis_range=[0,1])
        st.plotly_chart(chart_style(fig, 330), use_container_width=True)

# -----------------------------------------------------------------------------
# Comparaison expérimentale
# -----------------------------------------------------------------------------
elif page == "experiments":
    hero("LABORATOIRE MACHINE LEARNING", "Comparer les modèles et les stratégies",
         "Comparaison des trois algorithmes et des trois approches de gestion du déséquilibre, avec un protocole d'évaluation commun.")
    exp = json.loads((ROOT / "artifacts" / "experiment_results.json").read_text(encoding="utf-8"))
    tab = pd.DataFrame(exp["models"])
    a,b,c = st.columns(3)
    with a: kpi("CONFIGURATIONS", str(len(tab)), "3 modèles × 3 stratégies")
    with b: kpi("MEILLEUR F1 CV", f"{tab['cv_f1_oof'].max():.3f}", "Validation croisée sur le train")
    with c: kpi("MODÈLE RETENU", exp["selected_model"], exp["selected_strategy"])

    section("Comparaison des trois modèles", "Le F1 moyen de validation croisée permet la sélection sans consulter les résultats du jeu de test.")
    fig = px.bar(tab, x="model", y="cv_f1_oof", color="strategy", barmode="group",
        text=tab["cv_f1_oof"].map(lambda x:f"{x:.3f}"),
        color_discrete_map=STRATEGY_COLORS,
        labels={"model":"Modèle","cv_f1_oof":"F1 hors-fold du train","strategy":"Stratégie"})
    fig.update_layout(title="F1 hors-fold du train — 9 configurations", title_x=0.02, yaxis_title="F1-score", xaxis_title="Algorithme")
    fig.update_yaxes(range=[0,1])
    st.plotly_chart(chart_style(fig, 390), use_container_width=True)

    section("Comparaison des métriques sur le jeu de test", "Le jeu de test sert à évaluer la généralisation. Il n'est pas utilisé pour choisir le modèle.")
    metric_choice = st.selectbox("Indicateur à comparer", ["F1-score","F2-score","Rappel","Précision","PR-AUC","ROC-AUC","Balanced Accuracy","Spécificité","MCC"], key="comparison_metric")
    metric_map = {"F1-score":"f1","F2-score":"f2","Rappel":"recall","Précision":"precision","PR-AUC":"pr_auc","ROC-AUC":"roc_auc","Balanced Accuracy":"balanced_accuracy","Spécificité":"specificity","MCC":"mcc"}
    fig = px.bar(tab, x="model", y=metric_map[metric_choice], color="strategy", barmode="group",
        text=tab[metric_map[metric_choice]].map(lambda x:f"{x:.3f}"),
        color_discrete_map=STRATEGY_COLORS,
        labels={"model":"Modèle",metric_map[metric_choice]:metric_choice,"strategy":"Stratégie"})
    fig.update_layout(title=f"{metric_choice} sur le jeu de test — 9 configurations", title_x=0.02, xaxis_title="Algorithme", yaxis_title=metric_choice)
    fig.update_yaxes(range=[-1,1] if metric_choice == "MCC" else [0,1])
    st.plotly_chart(chart_style(fig, 370), use_container_width=True)

    section("Courbes ROC et Precision-Recall", "Comparer les trois algorithmes avec une même stratégie de déséquilibre.")
    strategy_curve = st.selectbox("Stratégie pour les courbes", ["sans équilibrage","class_weight","SMOTENC"], key="curve_strategy")
    fig_roc = go.Figure()
    fig_pr = go.Figure()
    for model_curve in ["Régression logistique","Random Forest","SVM RBF"]:
        curve_row = next(item for item in exp["models"] if item["model"] == model_curve and item["strategy"] == strategy_curve)
        fig_roc.add_trace(go.Scatter(x=curve_row["roc_curve"]["fpr"], y=curve_row["roc_curve"]["tpr"],
                                     mode="lines", name=f"{model_curve} (AUC={curve_row['roc_auc']:.3f})", line=dict(color=MODEL_COLORS[model_curve], width=3)))
        fig_pr.add_trace(go.Scatter(x=curve_row["pr_curve"]["recall"], y=curve_row["pr_curve"]["precision"],
                                    mode="lines", name=f"{model_curve} (AP={curve_row['pr_auc']:.3f})", line=dict(color=MODEL_COLORS[model_curve], width=3)))
    fig_roc.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines", name="Référence aléatoire", line=dict(dash="dash",color=THEME_COLORS["muted"])))
    fig_roc.update_layout(title=f"Courbes ROC — stratégie {strategy_curve}", xaxis_title="Taux de faux positifs", yaxis_title="Taux de vrais positifs")
    fig_pr.update_layout(title=f"Courbes Precision-Recall — stratégie {strategy_curve}", xaxis_title="Rappel", yaxis_title="Précision", xaxis_range=[0,1], yaxis_range=[0,1])
    left_curve,right_curve = st.columns(2)
    with left_curve:
        st.plotly_chart(chart_style(fig_roc, 340), use_container_width=True)
    with right_curve:
        st.plotly_chart(chart_style(fig_pr, 340), use_container_width=True)

    section("Analyse détaillée d'une configuration", "Choisir une configuration pour examiner les résultats et les erreurs associées.")
    chosen_model = st.selectbox("Modèle", ["Régression logistique","Random Forest","SVM RBF"], key="experiment_detail_model")
    chosen_strategy = st.selectbox("Stratégie", ["sans équilibrage","class_weight","SMOTENC"], key="experiment_detail_strategy")
    chosen = next(item for item in exp["models"] if item["model"] == chosen_model and item["strategy"] == chosen_strategy)
    x1,x2,x3,x4 = st.columns(4)
    with x1: kpi("PRÉCISION",f"{chosen['precision']:.1%}","Alertes correctes")
    with x2: kpi("RAPPEL",f"{chosen['recall']:.1%}","Pannes détectées")
    with x3: kpi("F1",f"{chosen['f1']:.3f}","Équilibre précision/rappel")
    with x4: kpi("F2",f"{chosen['f2']:.3f}","Priorité au rappel")
    cm = np.array(chosen["confusion_matrix"])
    fig = px.imshow(cm, text_auto=True, x=["Prédit normal","Prédit défaillance"], y=["Réel normal","Réel défaillance"], color_continuous_scale="Teal")
    fig.update_layout(title=f"Matrice de confusion — {chosen_model} / {chosen_strategy}", title_x=0.02)
    st.plotly_chart(chart_style(fig, 320), use_container_width=True)
    st.caption(f"Fausses alertes : {chosen['fp']} · Défaillances manquées : {chosen['fn']} · Défaillances détectées : {chosen['tp']}.")
    with st.expander("Paramètres retenus et résultats détaillés"):
        st.json({"Paramètres":chosen["best_params"],"Seuil":chosen["threshold"],"F1 validation croisée":chosen["cv_f1_oof"],"Métriques test":{k:chosen[k] for k in ["accuracy","precision","recall","f1","f2","roc_auc","pr_auc","balanced_accuracy","specificity","mcc"]}})

    section("Sensibilité du découpage apprentissage / test", "Examiner l'effet de la proportion réservée au test sur les performances d'une même configuration. Chaque découpage conserve une séparation stratifiée et un test non rééchantillonné.")
    split_options = {"80 % apprentissage / 20 % test": 80, "75 % apprentissage / 25 % test": 75, "70 % apprentissage / 30 % test": 70}
    selected_split_label = st.selectbox("Choisir le découpage", list(split_options.keys()), index=0, key="sensitivity_split")
    selected_train_percent = split_options[selected_split_label]
    sensitivity = evaluate_split_sensitivity(chosen_model, chosen_strategy, selected_train_percent)
    st.markdown(f"**Configuration évaluée :** {chosen_model} · {chosen_strategy} · {selected_split_label} · seuil {sensitivity['threshold']:.3f}")
    sa, sb, sc, sd = st.columns(4)
    with sa: kpi("OBSERVATIONS TRAIN", f"{sensitivity['train_rows']:,}", f"{sensitivity['train_failures']} défaillances")
    with sb: kpi("OBSERVATIONS TEST", f"{sensitivity['test_rows']:,}", f"{sensitivity['test_failures']} défaillances")
    with sc: kpi("F1-SCORE", f"{sensitivity['f1']:.3f}", "Sur le test du découpage sélectionné")
    with sd: kpi("RAPPEL", f"{sensitivity['recall']:.1%}", "Défaillances détectées")
    split_metrics = pd.DataFrame({"Indicateur": ["Précision", "Rappel", "F1-score", "F2-score", "PR-AUC", "ROC-AUC"],
                                  "Valeur": [sensitivity["precision"], sensitivity["recall"], sensitivity["f1"], sensitivity["f2"], sensitivity["pr_auc"], sensitivity["roc_auc"]]})
    fig = px.bar(split_metrics, x="Valeur", y="Indicateur", orientation="h", text=split_metrics["Valeur"].map(lambda value: f"{value:.3f}"), color_discrete_sequence=[THEME_COLORS["teal"]])
    fig.update_layout(title=f"Performances sur le découpage {selected_train_percent}/{100-selected_train_percent}", title_x=0.02, xaxis_title="Score", yaxis_title="Métrique", xaxis_range=[0, 1])
    st.plotly_chart(chart_style(fig, 340), use_container_width=True)
    splits = pd.DataFrame(exp["split_sensitivity"])
    splits["Proportion"] = splits["train_percent"].astype(str)+" / "+splits["test_percent"].astype(str)
    split_plot = splits.melt(id_vars="Proportion", value_vars=["train_failures","test_failures"], var_name="Ensemble", value_name="Nombre de défaillances")
    split_plot["Ensemble"] = split_plot["Ensemble"].map({"train_failures":"Apprentissage","test_failures":"Test"})
    fig = px.bar(split_plot, x="Proportion", y="Nombre de défaillances", color="Ensemble", barmode="group", color_discrete_map={"Apprentissage":THEME_COLORS["navy"], "Test":THEME_COLORS["teal"]})
    fig.update_layout(title="Répartition des défaillances selon le découpage", title_x=0.02, xaxis_title="Train / Test (%)", yaxis_title="Nombre de défaillances")
    st.plotly_chart(chart_style(fig, 320), use_container_width=True)
    st.info("L'équilibrage 50/50 de SMOTENC concerne uniquement les données d'entraînement à l'intérieur des folds. Le jeu de test conserve toujours sa distribution d'origine. Les résultats des découpages secondaires sont des analyses de sensibilité ; le protocole 80/20 reste la référence principale.")

    section("Choix du modèle final", "La sélection repose sur le F1 moyen de validation croisée, puis le jeu de test sert à évaluer le modèle retenu.")
    selected = next(item for item in exp["models"] if item["model"] == exp["selected_model"] and item["strategy"] == exp["selected_strategy"])
    st.success(f"Configuration retenue : {exp['selected_model']} — {exp['selected_strategy']} (F1 CV = {selected['cv_f1_oof']:.3f}, seuil = {exp['threshold']:.3f}).")
    st.write(f"Sur le jeu de test, cette configuration détecte **{selected['tp']}** défaillances et en manque **{selected['fn']}** ; elle déclenche **{selected['fp']}** fausses alertes.")
    st.caption("Le SVM RBF utilise une marge de décision et non une probabilité calibrée. Les métriques et seuils SVM doivent être interprétés dans cette unité.")

# 4. Diagnostic prédictif
# -----------------------------------------------------------------------------
elif page == "diagnostic":
    hero("ESPACE DE DIAGNOSTIC", "Évaluer le risque d'une machine", "Renseignez les paramètres de fonctionnement. Le modèle estime un score de défaillance et propose un niveau de vigilance.")
    st.markdown("<div class='panel'>🧭 <b>Mode d'emploi</b><br>Choisissez un scénario d'exemple ou saisissez vos propres mesures. Cliquez ensuite sur <b>Analyser la machine</b> pour afficher le score, le niveau de risque et une alerte adaptée.</div>", unsafe_allow_html=True)
    scenarios = {
        "Saisie personnalisée": {"type":"M","air":300.0,"process":310.0,"rpm":1500,"torque":40.0,"wear":100},
        "Fonctionnement nominal": {"type":"M","air":300.0,"process":310.0,"rpm":1500,"torque":40.0,"wear":100},
        "Usure importante de l'outil": {"type":"L","air":303.0,"process":313.0,"rpm":1400,"torque":60.0,"wear":200},
        "Sollicitations mécaniques élevées": {"type":"H","air":305.0,"process":315.0,"rpm":1300,"torque":70.0,"wear":250},
        "Conditions thermiques et couple élevés": {"type":"M","air":310.0,"process":320.0,"rpm":1000,"torque":90.0,"wear":300},
    }
    chosen = st.selectbox("🧪 Tester un scénario", list(scenarios.keys()))
    sc = scenarios[chosen]
    with st.form("machine_diagnosis", clear_on_submit=False):
        st.markdown("#### ⚙️ Paramètres de la machine")
        a,b,c = st.columns(3)
        with a:
            machine_type = st.selectbox("Type de produit", ["L","M","H"], index=["L","M","H"].index(sc["type"]), key=f"diag_type_{chosen}")
            air = st.number_input("Température de l'air (K)", min_value=280.0, max_value=310.0, value=float(sc["air"]), step=0.1, key=f"diag_air_{chosen}")
        with b:
            process = st.number_input("Température du procédé (K)", min_value=280.0, max_value=320.0, value=float(sc["process"]), step=0.1, key=f"diag_process_{chosen}")
            rpm = st.number_input("Vitesse de rotation (tr/min)", min_value=1000, max_value=3000, value=int(sc["rpm"]), step=10, key=f"diag_rpm_{chosen}")
        with c:
            torque = st.number_input("Couple (Nm)", min_value=0.0, max_value=100.0, value=float(sc["torque"]), step=0.5, key=f"diag_torque_{chosen}")
            wear = st.number_input("Usure de l'outil (min)", min_value=0, max_value=300, value=int(sc["wear"]), step=5, key=f"diag_wear_{chosen}")
        submitted = st.form_submit_button("🔍  Analyser la machine", use_container_width=True)
    if submitted:
        score = predict_one(model, machine_type, air, process, rpm, torque, wear)
        level, color, emoji, advice = risk_level(score)
        st.session_state["last_diagnosis"] = {"score":score,"level":level,"color":color,"emoji":emoji,"advice":advice,"type":machine_type,"air":air,"process":process,"rpm":rpm,"torque":torque,"wear":wear}
        show_alert_dialog(score, level, color, emoji, advice)
    if "last_diagnosis" in st.session_state:
        result = st.session_state["last_diagnosis"]
        st.markdown("---")
        section("📋 Résultat de la dernière analyse", "Le score est affiché même après fermeture de la fenêtre d'alerte.")
        left,right = st.columns([1,1.25], vertical_alignment="center")
        with left:
            st.markdown(f"<div class='risk-card'><div style='font-size:12px;color:#718391;font-weight:800;letter-spacing:.1em'>NIVEAU DE RISQUE ESTIMÉ</div><div class='risk-score' style='color:{result['color']};margin:8px 0'>{result['emoji']} {result['level']}</div><div style='font-size:15px;color:#5d7280'>Score du modèle : <b>{result['score']:.1%}</b></div></div>", unsafe_allow_html=True)
        with right:
            gauge = go.Figure(go.Indicator(mode="gauge+number", value=result["score"]*100, number={"suffix":"%","font":{"size":30}}, gauge={"axis":{"range":[0,100]},"bar":{"color":result["color"]},"steps":[{"range":[0,10],"color":"#e5f4f1"},{"range":[10,25],"color":"#fff1dc"},{"range":[25,100],"color":"#f9e6e5"}],"threshold":{"line":{"color":"#1d3544","width":4},"thickness":.8,"value":threshold*100}}))
            gauge.update_layout(height=220,margin=dict(l=20,r=20,t=25,b=5),paper_bgcolor="rgba(0,0,0,0)",font={"family":"DM Sans"})
            st.plotly_chart(gauge,use_container_width=True)
        if result["score"] >= threshold:
            st.error("🚨 **Alerte prioritaire :** le score dépasse le seuil de détection. Vérifier les capteurs et organiser une inspection selon les procédures de sécurité du site.")
        elif result["score"] >= .10:
            st.warning("⚠️ **Vigilance :** renforcer la surveillance, vérifier les mesures et comparer avec l'historique de fonctionnement.")
        else:
            st.success("🟢 **Risque faible selon le modèle :** maintenir la surveillance habituelle. Un score faible ne garantit jamais l'absence de panne.")
        with st.expander("Voir les paramètres analysés"):
            st.dataframe(pd.DataFrame([{"Type":result["type"],"Température air (K)":result["air"],"Température procédé (K)":result["process"],"Vitesse (tr/min)":result["rpm"],"Couple (Nm)":result["torque"],"Usure outil (min)":result["wear"]}]),hide_index=True,use_container_width=True)
        st.caption("Le score correspond à la sortie du modèle ; il n'est pas présenté comme une probabilité calibrée. Les niveaux de vigilance sont des repères d'interface et ne remplacent pas une inspection technique.")
    else:
        st.info("👆 Choisissez un scénario ou saisissez vos mesures, puis lancez l'analyse pour afficher le diagnostic.")

# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
# Variables influentes
# -----------------------------------------------------------------------------
elif page == "features":
    hero("COMPRÉHENSION DU MODÈLE", "Quels signaux contribuent à la prédiction ?",
         "L'importance par permutation mesure la variation de performance lorsque les valeurs d'une variable sont mélangées.")
    @st.cache_data(show_spinner="Calcul de l'importance des variables…")
    def calculate_feature_importance(_model, X_data, y_data):
        result = permutation_importance(
            _model, X_data, y_data, scoring="average_precision",
            n_repeats=5, random_state=42, n_jobs=1
        )
        return pd.DataFrame({
            "Variable":X_data.columns,
            "Importance moyenne":result.importances_mean,
            "Écart-type":result.importances_std
        }).sort_values("Importance moyenne", ascending=True)

    feature_columns = meta["feature_columns"]
    X_feature = df[feature_columns]
    y_feature = df["Machine failure"]
    _, X_feature_test, _, y_feature_test = train_test_split(
        X_feature, y_feature, test_size=0.20, random_state=42, stratify=y_feature
    )
    fi = calculate_feature_importance(model, X_feature_test, y_feature_test)
    fig = px.bar(fi, x="Importance moyenne", y="Variable", orientation="h",
        error_x="Écart-type", color="Importance moyenne",
        color_continuous_scale=["#cfe4e6","#168b86"],
        labels={"Importance moyenne":"Baisse moyenne de PR-AUC après permutation"})
    fig.update_layout(title="Importance des variables — méthode par permutation", title_x=0.02,
                      xaxis_title="Baisse moyenne de PR-AUC", yaxis_title="Variable")
    st.plotly_chart(chart_style(fig, 420), use_container_width=True)
    st.markdown("""
    **Interprétation :** une importance élevée signifie que le mélange des valeurs de la variable dégrade davantage la PR-AUC du modèle. La variable apporte donc une information utile à ses prédictions.

    Une importance proche de zéro indique une contribution limitée dans cette évaluation. Une importance négative peut apparaître en raison de la variabilité de l'échantillonnage. Cette mesure décrit l'utilité prédictive, pas une relation de causalité.
    """)
    section("Variables utilisées par le modèle", "Les identifiants et les indicateurs de types de panne sont exclus afin d'éviter une fuite d'information.")
    descriptions = {
        "Type":"Catégorie du produit (L, M ou H)",
        "Air temperature [K]":"Température de l'air en kelvins",
        "Process temperature [K]":"Température du procédé en kelvins",
        "Rotational speed [rpm]":"Vitesse de rotation en tours par minute",
        "Torque [Nm]":"Couple mécanique en newtons-mètres",
        "Tool wear [min]":"Usure cumulée de l'outil en minutes"
    }
    st.dataframe(pd.DataFrame({"Variable":feature_columns,"Description":[descriptions.get(c,"") for c in feature_columns]}),hide_index=True,use_container_width=True)

st.markdown("<div class='footer'>Maintenance Prédictive · Analyse et aide à la décision · Les résultats doivent être interprétés avec l'expertise des équipes de maintenance.</div>", unsafe_allow_html=True)