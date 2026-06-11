import os
import pandas as pd
import statsmodels.api as sm
import pickle
from dotenv import load_dotenv
from db import get_engine, get_raw_connection
from poisson import resultado_previsto, resultado_real

def main():
    load_dotenv()
    engine = get_engine()
    
    print("Lendo o Tabelão de Treino (gold_atributos)...")
    query = "SELECT * FROM gold_atributos"
    df = pd.read_sql(query, engine)
    
    df["data"] = pd.to_datetime(df["data"])
    df["neutro"] = df["neutro"].astype(int)
    
    colunas_features = ["elo_casa", "elo_visitante", "dif_elo", "neutro", "peso_torneio", "peso_recencia"]
    
    # A MÁGICA DE MACHINE LEARNING: SPLIT TEMPORAL
    # Treina no passado, prova a sanidade no futuro (2024 pra frente)
    limite = pd.to_datetime("2024-01-01")
    df_treino = df[df["data"] < limite].copy()
    df_teste = df[df["data"] >= limite].copy()
    
    print(f"Forrageamento -> Treino: {len(df_treino)} jogos | Prova (Teste): {len(df_teste)} jogos")
    
    # Montar X e Y para o treino matemático
    X_treino = df_treino[colunas_features]
    X_treino = sm.add_constant(X_treino) # Constante matemática na matriz
    
    y_casa = df_treino["gols_casa"].astype(float)
    y_visitante = df_treino["gols_visitante"].astype(float)
    
    # Multiplicador Alavancado do GLM para Forçar o aprendizado onde Importa mais
    pesos = df_treino["peso_torneio"] * df_treino["peso_recencia"]
    
    print("\n[Cérebro Esquerdo] - Treinando modelo GLM de Ataque do Mandante (modelo_poisson_casa)...")
    modelo_casa = sm.GLM(y_casa, X_treino, family=sm.families.Poisson(), var_weights=pesos).fit()
    
    print("[Cérebro Direito] - Treinando modelo GLM de Ataque do Visitante (modelo_poisson_visitante)...")
    modelo_visitante = sm.GLM(y_visitante, X_treino, family=sm.families.Poisson(), var_weights=pesos).fit()
    
    print("\nRealizando provas de validação no futuro (Teste cego)...")
    X_teste = sm.add_constant(df_teste[colunas_features])
    y_teste_casa = df_teste["gols_casa"].astype(float)
    y_teste_visitante = df_teste["gols_visitante"].astype(float)
    
    pred_casa = modelo_casa.predict(X_teste)
    pred_visitante = modelo_visitante.predict(X_teste)
    
    # MAE (Mean Absolute Error) da métrica exata de gols
    mae_casa = (pred_casa - y_teste_casa).abs().mean()
    mae_visitante = (pred_visitante - y_teste_visitante).abs().mean()
    
    # Acurácia categórica
    corretos = 0
    total = len(df_teste)
    
    # Varre a prova avaliando se a predição probabilística foi fiel ao que ocorreu na vida real
    for real_c, real_v, lambda_c, lambda_v in zip(y_teste_casa, y_teste_visitante, pred_casa, pred_visitante):
        real = resultado_real(real_c, real_v)
        prev = resultado_previsto(lambda_c, lambda_v)
        if real == prev:
            corretos += 1
            
    acuracia = corretos / total if total > 0 else 0
    
    print("\n--- 🧠 MÉTRICAS DE VALIDAÇÃO DA INTELIGÊNCIA ARTIFICIAL 🧠 ---")
    print(f"Erro Médio Absoluto (Gols do Mandante): {mae_casa:.4f}")
    print(f"Erro Médio Absoluto (Gols do Visitante): {mae_visitante:.4f}")
    print(f"🎯 Acurácia Crua do Algoritmo: {acuracia:.4f} ({(acuracia*100):.1f}%)")
    
    print("\nCriando Backup do Cérebro Artificial na pasta 'models/' (.pkl)...")
    os.makedirs("models", exist_ok=True)
    
    with open("models/modelo_poisson_casa.pkl", "wb") as f:
        pickle.dump(modelo_casa, f)
        
    with open("models/modelo_poisson_visitante.pkl", "wb") as f:
        pickle.dump(modelo_visitante, f)
        
    with open("models/colunas_atributos.pkl", "wb") as f:
        pickle.dump(colunas_features, f)
        
    print("Registrando a performance oficial no banco de dados...")
    salvar_metricas(mae_casa, mae_visitante, acuracia)
    
    print("Pipeline de Machine Learning concluído com tremendo sucesso!")

def salvar_metricas(mae_casa, mae_visitante, acuracia):
    create_table_sql = """
    DROP TABLE IF EXISTS metricas_validacao;
    CREATE TABLE metricas_validacao (
        id bigint generated always as identity primary key,
        mae_casa double precision,
        mae_visitante double precision,
        acuracia double precision
    );
    """
    conn = None
    try:
        conn = get_raw_connection()
        conn.autocommit = True
        with conn.cursor() as cur:
            cur.execute(create_table_sql)
            cur.execute(
                "INSERT INTO metricas_validacao (mae_casa, mae_visitante, acuracia) VALUES (%s, %s, %s)",
                (mae_casa, mae_visitante, acuracia)
            )
    except Exception as e:
        print(f"Erro ao gravar metricas_validacao: {e}")
    finally:
        if conn:
            conn.close()

if __name__ == "__main__":
    main()
