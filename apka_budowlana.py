# %%
# ProjectScope Construction - Risk Predictor dla Budownictwa
# pip install streamlit pandas scikit-learn plotly numpy

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="ProjectScope Construction", layout="wide", page_icon="🏗️")

st.title("🏗️ ProjectScope Construction - Predict Building Project Risk")
st.markdown("**Wrzuć historię etapów budowy. Dostaniesz przewidywanie ryzyka obsuwy i budżetu.**")

# %%
# 1. DANE TESTOWE Z BRANŻY BUDOWLANEJ
@st.cache_data
def generate_construction_data():
    np.random.seed(42)
    n = 400

    etapy = ['Fundamenty', 'Stan surowy', 'Dach', 'Instalacje', 'Elewacja', 'Wykończenie', 'Otoczenie']
    typy_budynku = ['Dom jednorodzinny', 'Bliźniak', 'Szeregowiec', 'Budynek wielorodzinny', 'Hala']
    wykonawcy = ['Własna ekipa', 'Podwykonawca A', 'Podwykonawca B', 'Podwykonawca C']
    pory_roku = ['Wiosna', 'Lato', 'Jesień', 'Zima']

    data = {
        'etap': np.random.choice(etapy, n, p=[0.15, 0.2, 0.1, 0.2, 0.1, 0.2, 0.05]),
        'typ_budynku': np.random.choice(typy_budynku, n, p=[0.4, 0.2, 0.15, 0.15, 0.1]),
        'wykonawca': np.random.choice(wykonawcy, n, p=[0.5, 0.2, 0.2, 0.1]),
        'pora_roku': np.random.choice(pory_roku, n),
        'pow_m2': np.random.randint(80, 500, n),
        'liczba_kondygnacji': np.random.choice([1, 2, 3, 4], n, p=[0.3, 0.5, 0.15, 0.05]),
        'zmiany_projektu': np.random.poisson(1.2, n), # ile razy inwestor zmieniał zdanie
        'zima_fundamenty': np.random.choice([0, 1], n, p=[0.9, 0.1]) # czy fundamenty w zimie
    }
    df = pd.DataFrame(data)

    # Symulujemy realia budowy
    baza_dni = df['pow_m2'] * 0.15 + df['liczba_kondygnacji'] * 10

    kara = (df['etap'] == 'Fundamenty') * (df['pora_roku'] == 'Zima') * 20 + \
           (df['etap'] == 'Dach') * (df['pora_roku'] == 'Zima') * 15 + \
           (df['wykonawca']!= 'Własna ekipa') * 7 + \
           df['zmiany_projektu'] * 5 + \
           (df['typ_budynku'] == 'Budynek wielorodzinny') * 10 + \
           (df['zima_fundamenty'] == 1) * 30

    df['actual_days'] = baza_dni + kara + np.random.normal(0, 5, n)
    df['actual_days'] = df['actual_days'].clip(lower=5)
    df['estimate_days'] = baza_dni * 1.1
    df['overrun_pct'] = ((df['actual_days'] - df['estimate_days']) / df['estimate_days'] * 100).round(1)

    # Budżet - materiały + robocizna
    baza_koszt = df['pow_m2'] * 3500 # 3500zł/m2
    koszt_kara = kara * 800 + df['zmiany_projektu'] * 15000 # zmiany drogie
    df['actual_cost'] = baza_koszt + koszt_kara + np.random.normal(0, 20000, n)
    df['estimate_cost'] = baza_koszt * 1.15
    df['budget_overrun_pct'] = ((df['actual_cost'] - df['estimate_cost']) / df['estimate_cost'] * 100).round(1)

    df['is_delayed'] = (df['overrun_pct'] > 15).astype(int)
    df['budget_exceeded'] = (df['budget_overrun_pct'] > 10).astype(int)

    return df.round(2)

# %%
# 2. UI
st.sidebar.header("1. Dane projektu")
uploaded_file = st.sidebar.file_uploader("Wgraj CSV z historią budów", type=['csv'])
use_sample = st.sidebar.checkbox("Użyj danych demo", value=True)

if uploaded_file:
    df = pd.read_csv(uploaded_file)
elif use_sample:
    df = generate_construction_data()
    st.sidebar.info("Dane demo - 400 etapów budowy")
else:
    st.stop()

# %%
# 3. MODELE ML
with st.spinner('Trenuję modele...'):
    features = ['etap', 'typ_budynku', 'wykonawca', 'pora_roku', 'pow_m2',
                'liczba_kondygnacji', 'zmiany_projektu', 'zima_fundamenty']
    X = df[features].copy()

    le_dict = {}
    for col in ['etap', 'typ_budynku', 'wykonawca', 'pora_roku']:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        le_dict[col] = le

    # Model 1: Ryzyko obsuwy czasu
    X_train, X_test, y_train, y_test = train_test_split(X, df['is_delayed'], test_size=0.2, random_state=42)
    clf_time = RandomForestClassifier(n_estimators=100, random_state=42)
    clf_time.fit(X_train, y_train)

    # Model 2: Ryzyko przekroczenia budżetu
    clf_budget = RandomForestClassifier(n_estimators=100, random_state=42)
    clf_budget.fit(X_train, df.loc[y_train.index, 'budget_exceeded'])

    # Model 3: O ile % przekroczymy czas
    reg_time = RandomForestRegressor(n_estimators=100, random_state=42)
    reg_time.fit(X_train, df.loc[y_train.index, 'overrun_pct'])

acc_time = clf_time.score(X_test, y_test)
acc_budget = clf_budget.score(X_test, df.loc[y_test.index, 'budget_exceeded'])

st.sidebar.header("2. Dokładność modelu")
st.sidebar.metric("Predykcja obsuwy", f"{acc_time*100:.1f}%")
st.sidebar.metric("Predykcja budżetu", f"{acc_budget*100:.1f}%")

# %%
# 4. DASHBOARD
st.header("📊 Analiza Historyczna Budów")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Śr. obsuwa czasu", f"{df['overrun_pct'].mean():.1f}%")
col2.metric("Śr. przekr. budżetu", f"{df['budget_overrun_pct'].mean():.1f}%")
col3.metric("Etap najwyższego ryzyka", df.groupby('etap')['overrun_pct'].mean().idxmax())
col4.metric("% budów z obsuwą >15%", f"{df['is_delayed'].mean()*100:.1f}%")

fig1 = px.box(df, x='etap', y='overrun_pct', color='pora_roku',
             title='Obsuwa czasowa wg etapu i pory roku')
fig1.add_hline(y=0, line_dash="dash", line_color="green")
st.plotly_chart(fig1, use_container_width=True)

fig2 = px.scatter(df, x='pow_m2', y='budget_overrun_pct', color='wykonawca',
                  size='zmiany_projektu', hover_data=['etap'],
                  title='Przekroczenie budżetu vs powierzchnia')
st.plotly_chart(fig2, use_container_width=True)

# %%
# 5. PREDYKCJA NOWEGO ETAPU
st.header("🔮 Przewidź Ryzyko Nowego Etapu Budowy")

col1, col2, col3 = st.columns(3)
with col1:
    pred_etap = st.selectbox("Etap budowy", df['etap'].unique())
    pred_typ = st.selectbox("Typ budynku", df['typ_budynku'].unique())
    pred_wykonawca = st.selectbox("Wykonawca", df['wykonawca'].unique())
with col2:
    pred_pora = st.selectbox("Pora roku startu", df['pora_roku'].unique())
    pred_pow = st.slider("Powierzchnia m²", 50, 1000, 150)
    pred_kond = st.slider("Liczba kondygnacji", 1, 5, 2)
with col3:
    pred_zmiany = st.slider("Przewidywane zmiany projektu", 0, 10, 1)
    pred_zima_fund = st.radio("Fundamenty w zimie?", [0, 1], format_func=lambda x: "Tak" if x else "Nie")
    pred_est_days = st.number_input("Estymata dni", value=30)
    pred_est_cost = st.number_input("Estymata kosztu PLN", value=pred_pow*3500)

pred_data = pd.DataFrame([{
    'etap': le_dict['etap'].transform([pred_etap])[0],
    'typ_budynku': le_dict['typ_budynku'].transform([pred_typ])[0],
    'wykonawca': le_dict['wykonawca'].transform([pred_wykonawca])[0],
    'pora_roku': le_dict['pora_roku'].transform([pred_pora])[0],
    'pow_m2': pred_pow,
    'liczba_kondygnacji': pred_kond,
    'zmiany_projektu': pred_zmiany,
    'zima_fundamenty': pred_zima_fund
}])

risk_time = clf_time.predict_proba(pred_data)[0][1] * 100
risk_budget = clf_budget.predict_proba(pred_data)[0][1] * 100
overrun_pred = reg_time.predict(pred_data)[0]

st.subheader("Wynik Analizy Ryzyka:")
c1, c2, c3 = st.columns(3)

with c1:
    fig = go.Figure(go.Indicator(
        mode = "gauge+number", value = risk_time, title = {'text': "Ryzyko obsuwy >15%"},
        gauge = {'axis': {'range': [0, 100]},
                 'bar': {'color': "red" if risk_time > 70 else "orange" if risk_time > 40 else "green"}}))
    st.plotly_chart(fig, use_container_width=True)

with c2:
    fig = go.Figure(go.Indicator(
        mode = "gauge+number", value = risk_budget, title = {'text': "Ryzyko przekr. budżetu >10%"},
        gauge = {'axis': {'range': [0, 100]},
                 'bar': {'color': "red" if risk_budget > 70 else "orange" if risk_budget > 40 else "green"}}))
    st.plotly_chart(fig, use_container_width=True)

with c3:
    st.metric("Przewidywana obsuwa", f"{overrun_pred:+.1f}%")
    st.metric("Realny czas", f"{pred_est_days * (1 + overrun_pred/100):.0f} dni")
    st.metric("Realny koszt", f"{pred_est_cost * 1.15:,.0f} PLN")

if risk_time > 70 or risk_budget > 70:
    st.error("🚨 WYSOKIE RYZYKO: Rozważ zmianę terminu, dodatkowy bufor 25%, lub renegocjuj z inwestorem")
elif risk_time > 40 or risk_budget > 40:
    st.warning("⚠️ ŚREDNIE RYZYKO: Dodaj 15% buforu czasowego i 10% budżetowego")
else:
    st.success("✅ NISKIE RYZYKO: Harmonogram i budżet wyglądają realnie")

# %%
# 6. CO NAJBARDZIEJ WPŁYWA NA RYZYKO
st.header("🧠 Czynniki Ryzyka")
importance = pd.DataFrame({
    'feature': features,
    'importance': clf_time.feature_importances_
}).sort_values('importance', ascending=True)

fig = px.bar(importance, x='importance', y='feature', orientation='h',
             title='Co najbardziej wpływa na obsuwę na budowie?')
st.plotly_chart(fig, use_container_width=True)

st.caption("ProjectScope Construction v1.0 | Built with Meta AI. Zima + fundamenty = kłopoty 💀")
