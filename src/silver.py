import pandas as pd
from dotenv import load_dotenv
from db import get_engine, get_raw_connection
from io import StringIO

def main():
    load_dotenv()
    engine = get_engine()
    
    print("Lendo dados da tabela bronze_jogos...")
    query = "SELECT data, time_casa, time_visitante, gols_casa, gols_visitante, torneio, cidade, pais, neutro FROM bronze_jogos"
    df = pd.read_sql(query, engine)
    
    # Reconverter tipos (como pandas lê int com nulos como float, precisamos de Int64)
    df["gols_casa"] = df["gols_casa"].astype("Int64")
    df["gols_visitante"] = df["gols_visitante"].astype("Int64")
    df["neutro"] = df["neutro"].astype("boolean")
    df["data"] = pd.to_datetime(df["data"])
    
    # 1. Padronização de nomes
    # Dicionário de padronização (inicialmente vazio, pode crescer depois se necessário)
    mapa_selecoes = {}
    df["time_casa"] = df["time_casa"].str.strip().replace(mapa_selecoes)
    df["time_visitante"] = df["time_visitante"].str.strip().replace(mapa_selecoes)
    
    # 2. Remoção de duplicatas de negócio
    colunas_negocio = ["data", "time_casa", "time_visitante", "torneio"]
    tamanho_antes = len(df)
    df = df.drop_duplicates(subset=colunas_negocio)
    duplicatas_removidas = tamanho_antes - len(df)
    print(f"Duplicatas removidas: {duplicatas_removidas}")
    
    # 3. Derivar eh_amistoso
    df["eh_amistoso"] = df["torneio"] == "Friendly"
    
    # 4. Anti-leakage Split
    # Identifica os 72 jogos da copa 2026 (não jogados, logo não possuem placar)
    mascara_copa2026 = df["gols_casa"].isna()
    df_copa2026 = df[mascara_copa2026].copy()
    
    # Identifica o restante do histórico e corta o que for mais antigo que 2006
    mascara_historico = (~mascara_copa2026) & (df["data"] >= "2006-01-01")
    df_jogos = df[mascara_historico].copy()
    
    print(f"\n--- Resultado do Split (Anti-leakage) ---")
    print(f"silver_jogos (Histórico de Treino >= 2006): {len(df_jogos)} jogos")
    print(f"silver_copa2026 (Para Simulação): {len(df_copa2026)} jogos")
    
    # 5. Gravação no banco via COPY (Idempotente)
    salvar_tabela(df_jogos, "silver_jogos")
    salvar_tabela(df_copa2026, "silver_copa2026")
    
    print("\nProcesso Silver concluído com sucesso!")

def salvar_tabela(df, nome_tabela):
    print(f"\nGravando {nome_tabela}...")
    
    create_table_sql = f"""
    DROP TABLE IF EXISTS {nome_tabela};
    CREATE TABLE {nome_tabela} (
        id bigint generated always as identity primary key,
        data date,
        time_casa text,
        time_visitante text,
        gols_casa integer,
        gols_visitante integer,
        torneio text,
        cidade text,
        pais text,
        neutro boolean,
        eh_amistoso boolean
    );
    """
    
    conn = None
    try:
        conn = get_raw_connection()
        conn.autocommit = True
        with conn.cursor() as cur:
            cur.execute(create_table_sql)
            
            buffer = StringIO()
            # Ordenar colunas explicitamente para bater com o schema no COPY
            cols = ["data", "time_casa", "time_visitante", "gols_casa", "gols_visitante", 
                    "torneio", "cidade", "pais", "neutro", "eh_amistoso"]
            
            df[cols].to_csv(buffer, index=False, header=False, sep='\t', na_rep='')
            buffer.seek(0)
            
            cols_str = ", ".join(cols)
            cur.copy_expert(
                f"COPY {nome_tabela} ({cols_str}) FROM STDIN WITH (FORMAT CSV, DELIMITER '\t', NULL '')", 
                buffer
            )
            print(f"[{nome_tabela}] Carga concluída com sucesso via COPY.")
            
    except Exception as e:
        print(f"Erro ao gravar a tabela {nome_tabela}: {e}")
    finally:
        if conn:
            conn.close()

if __name__ == "__main__":
    main()
