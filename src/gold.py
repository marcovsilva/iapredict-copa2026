import pandas as pd
from dotenv import load_dotenv
from db import get_engine, get_raw_connection
from io import StringIO

def main():
    load_dotenv()
    engine = get_engine()
    
    print("Iniciando a mineração da camada Gold...")
    print("Unificando tabelas (silver_ponderado + silver_elo_pre_jogo) e removendo Amistosos...")
    
    # Faz a junção SQL descartando explicitamente os amistosos para "purificar" a base
    query = """
    SELECT
        s.id as jogo_id,
        s.data,
        s.time_casa,
        s.time_visitante,
        e.elo_casa,
        e.elo_visitante,
        s.neutro,
        s.peso_torneio,
        s.peso_recencia,
        s.gols_casa,
        s.gols_visitante
    FROM silver_ponderado s
    JOIN silver_elo_pre_jogo e ON e.jogo_id = s.id
    WHERE s.eh_amistoso = FALSE
    ORDER BY s.data, s.id
    """
    
    df = pd.read_sql(query, engine)
    
    # Retificando tipos (Para que não existam problemas de floats em jogos inteiros)
    df["gols_casa"] = df["gols_casa"].astype("Int64")
    df["gols_visitante"] = df["gols_visitante"].astype("Int64")
    df["neutro"] = df["neutro"].astype("boolean")
    df["data"] = pd.to_datetime(df["data"])
    
    print("Criando novos Atributos (Feature Engineering)...")
    
    # Cálculo do 'dif_elo' - Historicamente, essa diferença de peso importa mais para IA do que o número cru
    df["dif_elo"] = df["elo_casa"] - df["elo_visitante"]
    
    print("Efetuando Auditoria Estrita (Asserts)...")
    
    # ASSERTS DE SEGURANÇA
    # Garantindo que nenhuma "sujeira" invisível passou pra base de ML
    colunas_obrigatorias = [
        "elo_casa", "elo_visitante", "dif_elo", "neutro", 
        "peso_torneio", "peso_recencia", "gols_casa", "gols_visitante"
    ]
    
    for col in colunas_obrigatorias:
        assert df[col].isna().sum() == 0, f"⚠️ ERRO FATAL: Encontrados valores Nulos na coluna {col}!"
        
    # Garantia de Anti-Leakage: Validando que nenhum jogo do futuro (sem placar) está na base
    assert df["gols_casa"].isna().sum() == 0, "⚠️ ERRO FATAL: Data Leakage detectado! Jogos sem gols na base de treino."
    
    print(f"Auditoria finalizada. Base validada com impecáveis {len(df)} partidas competitivas rigorosas.")
    
    salvar_tabela(df, "gold_atributos")
    
    print("\nProcesso Gold (Tabela Final de Treino) concluído com enorme sucesso!")

def salvar_tabela(df, nome_tabela):
    print(f"\nGravando {nome_tabela} (O Tabelão de Treino)...")
    
    create_table_sql = f"""
    DROP TABLE IF EXISTS {nome_tabela};
    CREATE TABLE {nome_tabela} (
        id bigint generated always as identity primary key,
        jogo_id bigint,
        data date,
        time_casa text,
        time_visitante text,
        elo_casa double precision,
        elo_visitante double precision,
        dif_elo double precision,
        neutro boolean,
        peso_torneio integer,
        peso_recencia double precision,
        gols_casa integer,
        gols_visitante integer
    );
    """
    
    conn = None
    try:
        conn = get_raw_connection()
        conn.autocommit = True
        with conn.cursor() as cur:
            cur.execute(create_table_sql)
            
            buffer = StringIO()
            cols = ["jogo_id", "data", "time_casa", "time_visitante", 
                    "elo_casa", "elo_visitante", "dif_elo", "neutro", 
                    "peso_torneio", "peso_recencia", "gols_casa", "gols_visitante"]
            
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
