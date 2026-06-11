import pandas as pd
from collections import defaultdict
from dotenv import load_dotenv
from db import get_engine, get_raw_connection
from io import StringIO

def main():
    load_dotenv()
    engine = get_engine()
    
    print("Lendo tabela silver_ponderado ordenando por data e id...")
    # A ordem é estritamente sagrada no ELO para respeitar a progressão do tempo
    query = "SELECT * FROM silver_ponderado ORDER BY data, id"
    df = pd.read_sql(query, engine)
    
    # Pre-cálculo para iterar: se o time não existe na memória, inicia em 1500.0
    dict_elo = defaultdict(lambda: 1500.0)
    registros_pre_jogo = []
    
    # Dict para cache rápido de pesos definindo o "K-Factor"
    k_map = {1: 20, 2: 40, 3: 60}
    
    print("Calculando o ELO iterativamente (Isso pode levar alguns segundos)...")
    for row in df.itertuples():
        jogo_id = row.id
        data = row.data
        casa = row.time_casa
        visit = row.time_visitante
        gols_casa = row.gols_casa
        gols_visit = row.gols_visitante
        neutro = row.neutro
        peso_torneio = row.peso_torneio
        
        # 1. Obter ELO pré-jogo (O estado da força do time SEGUNDOS ANTES da bola rolar)
        elo_casa = dict_elo[casa]
        elo_visit = dict_elo[visit]
        
        # O registro para treinamento futuro (anti-leakage)
        registros_pre_jogo.append((jogo_id, data, casa, visit, elo_casa, elo_visit))
        
        # 2. Vantagem de mando de campo (Home Field Advantage - HFA)
        hfa = 0 if neutro else 100
        
        # 3. Expectativa Algorítmica de Vitória
        e_casa = 1.0 / (1.0 + 10.0 ** ((elo_visit - elo_casa - hfa) / 400.0))
        e_visit = 1.0 - e_casa
        
        # 4. Resultado Matemático Real (S_casa)
        if gols_casa > gols_visit:
            s_casa = 1.0   # Vitória
        elif gols_casa == gols_visit:
            s_casa = 0.5   # Empate
        else:
            s_casa = 0.0   # Derrota
            
        # 5. Saldo de Gols (Margin of Victory Multiplier)
        diff = abs(gols_casa - gols_visit)
        if diff <= 1:
            g_mult = 1.0
        elif diff == 2:
            g_mult = 1.5
        else:
            g_mult = (11.0 + float(diff)) / 8.0
            
        # 6. Dinâmica da Atualização do ranking na memória (Pós-Jogo)
        k_base = k_map.get(peso_torneio, 20)
        k = k_base * g_mult
        
        dict_elo[casa] += k * (s_casa - e_casa)
        dict_elo[visit] += k * ((1.0 - s_casa) - e_visit)
        
    # Construção dos DataFrames para gravação
    df_pre = pd.DataFrame(registros_pre_jogo, columns=["jogo_id", "data", "time_casa", "time_visitante", "elo_casa", "elo_visitante"])
    df_atual = pd.DataFrame([(k, v) for k, v in dict_elo.items()], columns=["selecao", "elo"])
    
    print("\nGravando tabela silver_elo_pre_jogo (Log temporal)...")
    salvar_tabela_pre_jogo(df_pre)
    
    print("Gravando tabela silver_elo_atual (Força absoluta no momento presente)...")
    salvar_tabela_atual(df_atual)
    
    # Exibir o Top 10 Mundial do ranking ELO atual
    top_10 = df_atual.sort_values("elo", ascending=False).head(10)
    print("\n🏆 TOP 10 SELEÇÕES MUNDIAIS (Atuais) 🏆")
    print(top_10.to_string(index=False, float_format="%.2f"))
    print("\nProcesso de ELO concluído com sucesso!")

def salvar_tabela_pre_jogo(df):
    create_table_sql = """
    DROP TABLE IF EXISTS silver_elo_pre_jogo;
    CREATE TABLE silver_elo_pre_jogo (
        id bigint generated always as identity primary key,
        jogo_id bigint,
        data date,
        time_casa text,
        time_visitante text,
        elo_casa double precision,
        elo_visitante double precision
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
            cols_str = "jogo_id, data, time_casa, time_visitante, elo_casa, elo_visitante"
            cur.copy_expert(f"COPY silver_elo_pre_jogo ({cols_str}) FROM STDIN WITH (FORMAT CSV, DELIMITER '\t', NULL '')", buffer)
    except Exception as e:
        print(f"Erro ao gravar silver_elo_pre_jogo: {e}")
    finally:
        if conn:
            conn.close()

def salvar_tabela_atual(df):
    create_table_sql = """
    DROP TABLE IF EXISTS silver_elo_atual;
    CREATE TABLE silver_elo_atual (
        id bigint generated always as identity primary key,
        selecao text,
        elo double precision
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
            cols_str = "selecao, elo"
            cur.copy_expert(f"COPY silver_elo_atual ({cols_str}) FROM STDIN WITH (FORMAT CSV, DELIMITER '\t', NULL '')", buffer)
    except Exception as e:
        print(f"Erro ao gravar silver_elo_atual: {e}")
    finally:
        if conn:
            conn.close()

if __name__ == "__main__":
    main()
