import os
import pandas as pd
from dotenv import load_dotenv
from db import get_engine, get_raw_connection
from io import StringIO

def main():
    load_dotenv()
    
    csv_path = os.environ.get("CAMINHO_CSV", "data/results.csv")
    print(f"Lendo dados de: {csv_path}")
    
    # Lendo o CSV e já definindo a coluna date como datetime
    df = pd.read_csv(csv_path, parse_dates=["date"])
    
    # Conversões mínimas de tipos conforme PRD
    df["home_score"] = df["home_score"].astype("Int64")
    df["away_score"] = df["away_score"].astype("Int64")
    df["neutral"] = df["neutral"].astype("boolean")
    
    # Dicionário de tradução das colunas
    rename_map = {
        "date": "data",
        "home_team": "time_casa",
        "away_team": "time_visitante",
        "home_score": "gols_casa",
        "away_score": "gols_visitante",
        "tournament": "torneio",
        "city": "cidade",
        "country": "pais",
        "neutral": "neutro"
    }
    
    # Renomeando as colunas
    df = df.rename(columns=rename_map)
    
    # Imprimindo o relatório/inventário
    print("\n--- Inventário da Tabela bronze_jogos ---")
    print(f"Número de linhas: {len(df)}")
    print("\nTipos e % de nulos por coluna:")
    for col in df.columns:
        null_perc = (df[col].isna().sum() / len(df)) * 100
        print(f"  {col.ljust(15)} | Tipo: {str(df[col].dtype).ljust(10)} | Nulos: {null_perc:.2f}%")
    
    # Gravando no banco de dados de forma idempotente
    print("\nGravando no banco de dados (bronze_jogos)...")
    
    create_table_sql = """
    DROP TABLE IF EXISTS bronze_jogos;
    CREATE TABLE bronze_jogos (
        id bigint generated always as identity primary key,
        data date,
        time_casa text,
        time_visitante text,
        gols_casa integer,
        gols_visitante integer,
        torneio text,
        cidade text,
        pais text,
        neutro boolean
    );
    """
    
    try:
        conn = get_raw_connection()
        conn.autocommit = True
        with conn.cursor() as cur:
            # DROP e CREATE table
            cur.execute(create_table_sql)
            
            # Carga em massa via COPY ... FROM STDIN usando buffer em memória
            buffer = StringIO()
            
            # Exportamos como TSV (delimitador tab) no buffer para evitar problemas 
            # com vírgulas dentro do nome das cidades
            df.to_csv(buffer, index=False, header=False, sep='\t', na_rep='')
            buffer.seek(0)
            
            # Executar o COPY apontando para o formato correspondente
            cur.copy_expert(
                "COPY bronze_jogos (data, time_casa, time_visitante, gols_casa, gols_visitante, torneio, cidade, pais, neutro) FROM STDIN WITH (FORMAT CSV, DELIMITER '\t', NULL '')", 
                buffer
            )
            print("Carga concluída com sucesso via COPY.")
            
    except Exception as e:
        print(f"Erro ao gravar no banco: {e}")
    finally:
        if 'conn' in locals() and conn:
            conn.close()

if __name__ == "__main__":
    main()
