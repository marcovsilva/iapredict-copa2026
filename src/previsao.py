import pandas as pd
import statsmodels.api as sm
import pickle
import numpy as np
from io import StringIO
from dotenv import load_dotenv
from db import get_engine, get_raw_connection
from poisson import probabilidades_resultado

def carregar_modelos():
    with open("models/modelo_poisson_casa.pkl", "rb") as f:
        mod_casa = pickle.load(f)
    with open("models/modelo_poisson_visitante.pkl", "rb") as f:
        mod_visitante = pickle.load(f)
    with open("models/colunas_atributos.pkl", "rb") as f:
        col_features = pickle.load(f)
    return mod_casa, mod_visitante, col_features

def prever_jogo(time_casa, time_visitante, neutro, peso_torneio, mod_casa, mod_visitante, dict_elo):
    elo_c = dict_elo.get(time_casa, 1500.0)
    elo_v = dict_elo.get(time_visitante, 1500.0)
    dif_elo = elo_c - elo_v
    
    X_dict = {
        "const": 1.0,
        "elo_casa": elo_c,
        "elo_visitante": elo_v,
        "dif_elo": dif_elo,
        "neutro": int(neutro),
        "peso_torneio": peso_torneio,
        "peso_recencia": 1.0
    }
    
    X_df = pd.DataFrame([X_dict])
    lamb_c = mod_casa.predict(X_df)[0]
    lamb_v = mod_visitante.predict(X_df)[0]
    
    p_c, p_e, p_v = probabilidades_resultado(lamb_c, lamb_v)
    return lamb_c, lamb_v, p_c, p_e, p_v

def main():
    load_dotenv()
    engine = get_engine()
    
    print("1. CARREGANDO 'CÉREBROS' DA IA E A FOTO DA FORÇA GLOBAL ATUAL...")
    mod_casa, mod_visitante, col_features = carregar_modelos()
    
    # ELO Atual em dicionário para busca hiper-rápida (O(1))
    df_elo = pd.read_sql("SELECT selecao, elo FROM silver_elo_atual", engine)
    dict_elo = dict(zip(df_elo['selecao'], df_elo['elo']))
    
    # Resgatando a Tabela cega que guardamos lá na Feature 02
    df_copa = pd.read_sql("SELECT * FROM silver_copa2026 ORDER BY data, id", engine)
    
    print("\n2. EFETUANDO PREVISÃO OFICIAL (INFERÊNCIA) DOS 72 JOGOS DA COPA DE 2026...")
    resultados_previsao = []
    
    for row in df_copa.itertuples():
        casa = row.time_casa
        visitante = row.time_visitante
        
        # Recupera Força
        elo_c = dict_elo.get(casa, 1500.0)
        elo_v = dict_elo.get(visitante, 1500.0)
        dif_elo = elo_c - elo_v
        
        # Montar a arquitetura matricial exatamente igual ao formato ensinado no Treino
        X_dict = {
            "const": 1.0,
            "elo_casa": elo_c,
            "elo_visitante": elo_v,
            "dif_elo": dif_elo,
            "neutro": 1,          # Jogos da Copa são Neutros matematicamente 
            "peso_torneio": 3,    # Peso Máximo da Balança
            "peso_recencia": 1.0  # Fator 100% pois o jogo está acontecendo no "presente"
        }
        
        X_df = pd.DataFrame([X_dict])
        
        # Previsão da Mente (Gols Esperados / xG)
        lamb_c = mod_casa.predict(X_df)[0]
        lamb_v = mod_visitante.predict(X_df)[0]
        
        # Transforma os Gols Imaginários em Probabilidades Limpas P(V, E, D)
        p_c, p_e, p_v = probabilidades_resultado(lamb_c, lamb_v)
        
        resultados_previsao.append((casa, visitante, lamb_c, lamb_v, p_c, p_e, p_v))
        
    df_prev = pd.DataFrame(resultados_previsao, columns=[
        "time_casa", "time_visitante", "gols_esperados_casa", "gols_esperados_visitante",
        "prob_vitoria", "prob_empate", "prob_derrota"
    ])
    
    print("Gravando apostas robóticas na tabela 'previsoes'...")
    salvar_previsoes(df_prev)
    
    print("\n3. 🔬 LABORATÓRIO DE EXPERIMENTOS: RETREINANDO COM VARIAÇÕES COMPLEXAS...")
    df_gold = pd.read_sql("SELECT * FROM gold_atributos", engine)
    df_gold["data"] = pd.to_datetime(df_gold["data"])
    df_gold["neutro"] = df_gold["neutro"].astype(int)
    
    # Âncora de Data Oficial
    DATA_REF = pd.to_datetime("2026-06-11")
    dias_diff = (DATA_REF - df_gold["data"]).dt.days
    idade_anos = dias_diff / 365.25
    
    # As 4 teses que queremos provar que complexar demais nem sempre ajuda a IA
    configs = {
        "sem_recencia": np.ones(len(df_gold)),
        "meia_vida_3_anos": 0.5 ** (idade_anos / 3.0),
        "meia_vida_5_anos": 0.5 ** (idade_anos / 5.0), # <- A nossa tese escolhida
        "meia_vida_10_anos": 0.5 ** (idade_anos / 10.0)
    }
    
    limite = pd.to_datetime("2024-01-01")
    is_treino = df_gold["data"] < limite
    is_teste = df_gold["data"] >= limite
    
    resultados_experimentos = []
    
    for nome_config, serie_recencia in configs.items():
        print(f" -> Avaliando Configuração Científica: {nome_config}...")
        
        df_temp = df_gold.copy()
        df_temp["peso_recencia"] = serie_recencia
        df_temp["pesos_glm"] = df_temp["peso_torneio"] * df_temp["peso_recencia"]
        
        df_treino = df_temp[is_treino].copy()
        df_teste = df_temp[is_teste].copy()
        
        X_treino = sm.add_constant(df_treino[col_features])
        y_casa = df_treino["gols_casa"].astype(float)
        y_visit = df_treino["gols_visitante"].astype(float)
        pesos_treino = df_treino["pesos_glm"]
        
        # Treinando silenciosamente do Zero
        mod_c = sm.GLM(y_casa, X_treino, family=sm.families.Poisson(), var_weights=pesos_treino).fit()
        mod_v = sm.GLM(y_visit, X_treino, family=sm.families.Poisson(), var_weights=pesos_treino).fit()
        
        X_teste = sm.add_constant(df_teste[col_features])
        y_teste_c = df_teste["gols_casa"].astype(float)
        y_teste_v = df_teste["gols_visitante"].astype(float)
        
        pred_c = mod_c.predict(X_teste)
        pred_v = mod_v.predict(X_teste)
        
        mae_c = (pred_c - y_teste_c).abs().mean()
        mae_v = (pred_v - y_teste_v).abs().mean()
        
        resultados_experimentos.append((nome_config, mae_c, mae_v))
        
    df_exp = pd.DataFrame(resultados_experimentos, columns=["config", "mae_casa", "mae_visitante"])
    
    print("\nGravando relatórios científicos na tabela 'experimentos_mae'...")
    salvar_experimentos(df_exp)
    
    # Disparando Painel Probatório
    print("\n⚖️ RESULTADO DO TRIBUNAL MATEMÁTICO ⚖️")
    print(df_exp.sort_values("mae_casa").to_string(index=False))
    
    print("\nProcessos Preditivos e Laboratoriais concluídos com maestria!")

def salvar_previsoes(df):
    create_table_sql = """
    DROP TABLE IF EXISTS previsoes;
    CREATE TABLE previsoes (
        id bigint generated always as identity primary key,
        time_casa text,
        time_visitante text,
        gols_esperados_casa double precision,
        gols_esperados_visitante double precision,
        prob_vitoria double precision,
        prob_empate double precision,
        prob_derrota double precision
    );
    """
    conn = None
    try:
        conn = get_raw_connection()
        conn.autocommit = True
        with conn.cursor() as cur:
            cur.execute(create_table_sql)
            buffer = StringIO()
            df.to_csv(buffer, index=False, header=False, sep='\t', na_rep='')
            buffer.seek(0)
            cols_str = "time_casa, time_visitante, gols_esperados_casa, gols_esperados_visitante, prob_vitoria, prob_empate, prob_derrota"
            cur.copy_expert(f"COPY previsoes ({cols_str}) FROM STDIN WITH (FORMAT CSV, DELIMITER '\t', NULL '')", buffer)
    except Exception as e:
        print(f"Erro ao gravar previsoes: {e}")
    finally:
        if conn:
            conn.close()

def salvar_experimentos(df):
    create_table_sql = """
    DROP TABLE IF EXISTS experimentos_mae;
    CREATE TABLE experimentos_mae (
        id bigint generated always as identity primary key,
        config text,
        mae_casa double precision,
        mae_visitante double precision
    );
    """
    conn = None
    try:
        conn = get_raw_connection()
        conn.autocommit = True
        with conn.cursor() as cur:
            cur.execute(create_table_sql)
            buffer = StringIO()
            df.to_csv(buffer, index=False, header=False, sep='\t', na_rep='')
            buffer.seek(0)
            cols_str = "config, mae_casa, mae_visitante"
            cur.copy_expert(f"COPY experimentos_mae ({cols_str}) FROM STDIN WITH (FORMAT CSV, DELIMITER '\t', NULL '')", buffer)
    except Exception as e:
        print(f"Erro ao gravar experimentos_mae: {e}")
    finally:
        if conn:
            conn.close()

if __name__ == "__main__":
    main()
