import pandas as pd
import numpy as np
from dotenv import load_dotenv
from db import get_engine, get_raw_connection
from io import StringIO

def classificar_torneio(nome_torneio):
    nome_lower = str(nome_torneio).lower()
    
    # Nível 3
    nivel_3 = {"FIFA World Cup", "Confederations Cup", "CONMEBOL–UEFA Cup of Champions"}
    if nome_torneio in nivel_3:
        return 3
        
    # Nível 2
    nivel_2_exato = {
        "UEFA Euro", "Copa América", "African Cup of Nations", 
        "AFC Asian Cup", "Gold Cup", "Oceania Nations Cup"
    }
    if "qualification" in nome_lower or "nations league" in nome_lower or nome_torneio in nivel_2_exato:
        return 2
        
    # Nível 1 (Default)
    return 1

def main():
    load_dotenv()
    engine = get_engine()
    
    print("Lendo dados da tabela silver_jogos...")
    query = "SELECT * FROM silver_jogos"
    df = pd.read_sql(query, engine)
    
    # Reconverter tipos 
    df["gols_casa"] = df["gols_casa"].astype("Int64")
    df["gols_visitante"] = df["gols_visitante"].astype("Int64")
    df["neutro"] = df["neutro"].astype("boolean")
    df["eh_amistoso"] = df["eh_amistoso"].astype("boolean")
    df["data"] = pd.to_datetime(df["data"])
    
    print("Calculando pesos de torneio e recência...")
    
    # 1. Calcular peso_torneio
    df["peso_torneio"] = df["torneio"].apply(classificar_torneio)
    
    # 2. Calcular peso_recencia
    DATA_REF = pd.to_datetime("2026-06-11")
    dias_diff = (DATA_REF - df["data"]).dt.days
    idade_anos = dias_diff / 365.25
    
    # Decaimento exponencial: 0.5 ^ (idade_anos / 5)
    df["peso_recencia"] = 0.5 ** (idade_anos / 5.0)
    
    print("\n--- Distribuição de peso_torneio ---")
    dist_torneio = df["peso_torneio"].value_counts().sort_index()
    for peso, count in dist_torneio.items():
        print(f"Nível {peso}: {count} jogos")
        
    print(f"\nMenor peso_recencia: {df['peso_recencia'].min():.6f}")
    print(f"Maior peso_recencia: {df['peso_recencia'].max():.6f}")
    
    salvar_tabela(df, "silver_ponderado")
    
    print("\nProcesso de Pesos concluído com sucesso!")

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
        eh_amistoso boolean,
        peso_torneio integer,
        peso_recencia double precision
    );
    """
    
    conn = None
    try:
        conn = get_raw_connection()
        conn.autocommit = True
        with conn.cursor() as cur:
            cur.execute(create_table_sql)
            
            buffer = StringIO()
            cols = ["data", "time_casa", "time_visitante", "gols_casa", "gols_visitante", 
                    "torneio", "cidade", "pais", "neutro", "eh_amistoso", "peso_torneio", "peso_recencia"]
            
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
