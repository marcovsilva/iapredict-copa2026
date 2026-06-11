import os, sys
import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="IAPredict — Copa 2026", layout="wide")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

# Ponte de conexão Cloud/Local para PostgreSQL
secrets_path = os.path.join(os.path.dirname(__file__), ".streamlit", "secrets.toml")
if os.path.exists(secrets_path):
    try:
        if "DATABASE_URL" in st.secrets and "DATABASE_URL" not in os.environ:
            os.environ["DATABASE_URL"] = st.secrets["DATABASE_URL"]
    except Exception:
        pass

from db import get_engine
from previsao import carregar_modelos, prever_jogo
from monte_carlo import preparar, simular_torneio_detalhado
from bandeiras import com_bandeira

@st.cache_resource
def load_db_engine():
    return get_engine()

@st.cache_data
def get_gold_probabilidades(_engine):
    return pd.read_sql("SELECT * FROM gold_probabilidades_copa", _engine)

@st.cache_resource
def carregar_monte_carlo_assets():
    engine = load_db_engine()
    return preparar(engine)
    
@st.cache_resource
def carregar_modelos_previsao():
    engine = load_db_engine()
    df_elo = pd.read_sql("SELECT selecao, elo FROM silver_elo_atual", engine)
    dict_elo = dict(zip(df_elo['selecao'], df_elo['elo']))
    mod_casa, mod_visitante, _ = carregar_modelos()
    return mod_casa, mod_visitante, dict_elo

engine = load_db_engine()

# --- NAVEGAÇÃO LATERAL ---
page = st.sidebar.radio("Navegação Principal", ["Probabilidades", "Simulação ao vivo", "Explorador de partidas"])

if page == "Probabilidades":
    st.title("🏆 IAPredict - Copa do Mundo 2026")
    df = get_gold_probabilidades(engine)
    df = df.sort_values("prob_campea", ascending=False).head(12)
    df["selecao_bandeira"] = df["selecao"].apply(com_bandeira)
    df["prob_pct"] = df["prob_campea"] * 100
    
    st.subheader("🤖 O Palpite da Máquina: Top 12 Favoritos Mágicos")
    
    # Gráfico elegante no Altair (com -y e cores azuis sombrias combinando com Analytics)
    chart = alt.Chart(df).mark_bar().encode(
        x=alt.X("selecao_bandeira", sort="-y", title="Seleção"),
        y=alt.Y("prob_pct", title="Probabilidade de Título (%)"),
        color=alt.Color("prob_pct", scale=alt.Scale(scheme='blues'), legend=None),
        tooltip=["selecao_bandeira", "prob_pct"]
    ).properties(height=400)
    
    st.altair_chart(chart, use_container_width=True)
    
    # Tabela rica com % em português
    df_show = df[["selecao_bandeira", "prob_grupo", "prob_oitavas", "prob_quartas", "prob_semi", "prob_final", "prob_campea"]].copy()
    for col in df_show.columns[1:]:
        df_show[col] = (df_show[col] * 100).apply(lambda x: f"{x:.1f}%")
        
    df_show.columns = ["Seleção", "Avançar de Grupo", "Oitavas", "Quartas", "Semifinais", "Chegar na Final", "Vencer Final"]
    st.dataframe(df_show, hide_index=True)

elif page == "Simulação ao vivo":
    st.title("🎲 O Multiverso: Simulação ao Vivo")
    st.markdown("Aperte o botão abaixo e veja o motor Poisson-Monte Carlo jogar a **Copa do Mundo Inteira** em uma fração de segundo!")
    
    if st.button("▶️ Gerar Novo Multiverso", type="primary"):
        df_grupos, df_calendario, df_jogos_grupos, mod_casa, mod_visitante, dict_elo = carregar_monte_carlo_assets()
        campeao, podio, mata_mata, grupos_df = simular_torneio_detalhado(df_grupos, df_calendario, df_jogos_grupos, mod_casa, mod_visitante, dict_elo)
        
        st.success(f"🏆 O CAMPEÃO NESTA REALIDADE FOI: {com_bandeira(campeao).upper()}!")
        
        st.subheader("🥇 O Pódio")
        col1, col2, col3 = st.columns(3)
        col1.info(f"1º: {com_bandeira(podio[0])}")
        col2.warning(f"2º: {com_bandeira(podio[1])}")
        col3.success(f"3º: {com_bandeira(podio[2])}")
        
        st.subheader("🔥 Mata-Mata Completo")
        for jogo in mata_mata:
            st.write(f"**{jogo['fase']}**: {com_bandeira(jogo['casa'])} {jogo['gols_c']} x {jogo['gols_v']} {com_bandeira(jogo['visit'])}  {'⚽ *(Pênaltis)*' if jogo['penaltis'] else ''}")
            
        st.subheader("📊 Classificação da Fase de Grupos")
        # Ajuste de tradução e colunas pt-BR
        grupos_df["selecao"] = grupos_df["selecao"].apply(com_bandeira)
        grupos_df.columns = ["Posição", "Grupo", "Seleção", "Pontos", "Saldo de Gols", "Gols Pró"]
        st.dataframe(grupos_df, hide_index=True)

elif page == "Explorador de partidas":
    st.title("⚽ O Explorador X-Ray (xG)")
    
    mod_casa, mod_visitante, dict_elo = carregar_modelos_previsao()
    todas_selecoes = sorted(list(dict_elo.keys()))
    
    col1, col2 = st.columns(2)
    with col1:
        time_casa = st.selectbox("Seleção Mandante", todas_selecoes, index=todas_selecoes.index("Brazil") if "Brazil" in todas_selecoes else 0, format_func=com_bandeira)
    with col2:
        time_visitante = st.selectbox("Seleção Visitante", todas_selecoes, index=todas_selecoes.index("Argentina") if "Argentina" in todas_selecoes else 1, format_func=com_bandeira)
        
    neutro = st.checkbox("Estádio Neutro (Ex: A Própria Copa do Mundo)", value=True)
    peso = st.slider("Importância do Campeonato (1 = Amistoso Oficial | 3 = Copa do Mundo)", min_value=1, max_value=3, value=3)
    
    if st.button("Analisar Confronto"):
        lc, lv, pc, pe, pv = prever_jogo(time_casa, time_visitante, neutro, peso, mod_casa, mod_visitante, dict_elo)
        
        st.subheader("Matemática Pura: Expectativa de Gols (xG)")
        cc1, cc2 = st.columns(2)
        cc1.metric(com_bandeira(time_casa), f"{lc:.2f} Gols Estimados")
        cc2.metric(com_bandeira(time_visitante), f"{lv:.2f} Gols Estimados")
        
        st.subheader("Probabilidades Limpas do Embate")
        cc3, cc4, cc5 = st.columns(3)
        cc3.metric(f"Vitória de {com_bandeira(time_casa)}", f"{(pc*100):.1f}%")
        cc4.metric("Empate", f"{(pe*100):.1f}%")
        cc5.metric(f"Vitória de {com_bandeira(time_visitante)}", f"{(pv*100):.1f}%")
