import pandas as pd
import numpy as np
import pickle
from dotenv import load_dotenv
from db import get_engine, get_raw_connection
from io import StringIO
from scipy.optimize import linear_sum_assignment

def carregar_modelos():
    with open("models/modelo_poisson_casa.pkl", "rb") as f:
        mod_casa = pickle.load(f)
    with open("models/modelo_poisson_visitante.pkl", "rb") as f:
        mod_visitante = pickle.load(f)
    return mod_casa, mod_visitante

def main():
    load_dotenv()
    engine = get_engine()
    np.random.seed(42) # Travamos o "Universo" para reprodutibilidade científica
    
    print("1. Inicializando Matrizes de Dados da Copa do Mundo...")
    df_grupos = pd.read_csv("data/grupos_copa2026.csv")
    df_calendario = pd.read_csv("data/calendario_copa2026.csv")
    df_jogos_grupos = pd.read_sql("SELECT * FROM silver_copa2026 ORDER BY data, id", engine)
    
    df_elo = pd.read_sql("SELECT selecao, elo FROM silver_elo_atual", engine)
    dict_elo = dict(zip(df_elo['selecao'], df_elo['elo']))
    
    mod_casa, mod_visitante = carregar_modelos()
    
    # Dicionário de atalho. Fazer predict no loop de 1000 simulações derrubaria a máquina.
    # Vamos memorizar a força de xG de qualquer confronto que aparecer
    cache_lambda = {}
    
    def get_lambda(t1, t2):
        key = (t1, t2)
        if key in cache_lambda:
            return cache_lambda[key]
        elo1 = dict_elo.get(t1, 1500.0)
        elo2 = dict_elo.get(t2, 1500.0)
        
        # Array cru para bypass do DataFrame (O(1) extremo)
        # constant=1, elo_casa=elo1, elo_visitante=elo2, dif_elo=elo1-elo2, neutro=1, peso=3, rec=1.0
        X_array = np.array([1.0, elo1, elo2, elo1 - elo2, 1, 3, 1.0])
        lc = mod_casa.predict(X_array)[0]
        lv = mod_visitante.predict(X_array)[0]
        cache_lambda[key] = (lc, lv)
        return lc, lv

    # Setup de rastreadores da Copa
    todos_times = df_grupos['nation'].tolist()
    rastreador = {time: {"grupo": 0, "oitavas": 0, "quartas": 0, "semi": 0, "final": 0, "campeao": 0} for time in todos_times}
    
    N = 1000
    print(f"2. Abrindo o Multiverso: Simulando o Torneio Inteiro {N} vezes... (Pode demorar um pouco)")
    
    for sim in range(N):
        # --- FASE DE GRUPOS ---
        pontos = {t: 0 for t in todos_times}
        saldo = {t: 0 for t in todos_times}
        pro = {t: 0 for t in todos_times}
        
        for row in df_jogos_grupos.itertuples():
            casa = row.time_casa
            visit = row.time_visitante
            lc, lv = get_lambda(casa, visit)
            
            # A roleta russa do Poisson define o placar da simulação
            gols_c = np.random.poisson(lc)
            gols_v = np.random.poisson(lv)
            
            saldo[casa] += (gols_c - gols_v)
            saldo[visit] += (gols_v - gols_c)
            pro[casa] += gols_c
            pro[visit] += gols_v
            
            if gols_c > gols_v:
                pontos[casa] += 3
            elif gols_c < gols_v:
                pontos[visit] += 3
            else:
                pontos[casa] += 1
                pontos[visit] += 1
                
        # Classificação dos Grupos
        classificados_slots = {}
        terceiros = [] # Lista de tuplas (grupo, time, pts, sg, gp)
        
        for g in "ABCDEFGHIJKL":
            times_grupo = df_grupos[df_grupos['group'] == g]['nation'].tolist()
            
            # Critérios: Pontos, Saldo, Pró, Sorteio(Aleatório)
            times_grupo.sort(key=lambda t: (pontos[t], saldo[t], pro[t], np.random.rand()), reverse=True)
            
            classificados_slots[f"1{g}"] = times_grupo[0]
            classificados_slots[f"2{g}"] = times_grupo[1]
            terceiros.append((g, times_grupo[2], pontos[times_grupo[2]], saldo[times_grupo[2]], pro[times_grupo[2]]))
            
        # Classifica os 12 Terceiros Colocados e Pega o Top 8
        terceiros.sort(key=lambda x: (x[2], x[3], x[4], np.random.rand()), reverse=True)
        top_8_terceiros = terceiros[:8]
        
        # Identifica os 8 Slots de terceiros vazios no Calendário da FIFA
        slots_3rds_df = df_calendario[df_calendario['home_slot'].str.startswith('3')]
        slots_disponiveis = slots_3rds_df['home_slot'].tolist()
        slots_disponiveis += df_calendario[df_calendario['away_slot'].str.startswith('3')]['away_slot'].tolist()
        slots_disponiveis = list(set(slots_disponiveis))
        
        # TEORIA DOS GRAFOS: Matching Bipartido pra alocar o 3º colocado no buraco certo
        cost_matrix = np.zeros((8, 8))
        for i, (g_letra, time, _, _, _) in enumerate(top_8_terceiros):
            for j, slot in enumerate(slots_disponiveis):
                # O custo é ZERO se a letra do grupo dele existir no nome do Slot (Ex: 3ABCDF)
                if g_letra in slot:
                    cost_matrix[i, j] = 0
                else:
                    cost_matrix[i, j] = 1000 # Custo infinito, match proibido pela FIFA
                    
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        for i, j in zip(row_ind, col_ind):
            classificados_slots[slots_disponiveis[j]] = top_8_terceiros[i][1]
            
        # --- MATA MATA ---
        for c, t in classificados_slots.items():
            rastreador[t]["grupo"] += 1  # Bateu o check, chegou no mata-mata
            
        # Simulando Jogos
        for row in df_calendario.itertuples():
            slot_c = row.home_slot
            slot_v = row.away_slot
            
            time_c = classificados_slots[slot_c]
            time_v = classificados_slots[slot_v]
            
            # Auditando Fase
            if row.round == "R16":
                rastreador[time_c]["oitavas"] += 1
                rastreador[time_v]["oitavas"] += 1
            elif row.round == "QF":
                rastreador[time_c]["quartas"] += 1
                rastreador[time_v]["quartas"] += 1
            elif row.round == "SF":
                rastreador[time_c]["semi"] += 1
                rastreador[time_v]["semi"] += 1
            elif row.round == "Final":
                rastreador[time_c]["final"] += 1
                rastreador[time_v]["final"] += 1
                
            lc, lv = get_lambda(time_c, time_v)
            gc = np.random.poisson(lc)
            gv = np.random.poisson(lv)
            
            if gc > gv:
                vencedor, perdedor = time_c, time_v
            elif gc < gv:
                vencedor, perdedor = time_v, time_c
            else:
                # Pênaltis: Sorte pura 50/50 na matemática
                if np.random.rand() > 0.5:
                    vencedor, perdedor = time_c, time_v
                else:
                    vencedor, perdedor = time_v, time_c
                    
            classificados_slots[f"W{row.match_id[1:]}"] = vencedor
            
            # Se for Semi, registra quem vai pra disputa de 3º
            if pd.notna(row.loser_advances_to) and str(row.loser_advances_to).startswith("M"):
                classificados_slots[f"RU{row.match_id[1:]}"] = perdedor
                
            if row.round == "Final":
                rastreador[vencedor]["campeao"] += 1
                
    # Fim do Universo. Convertendo as frequências em % Absolutas
    linhas_prob = []
    for t in todos_times:
        linhas_prob.append((
            t,
            rastreador[t]["grupo"] / N,
            rastreador[t]["oitavas"] / N,
            rastreador[t]["quartas"] / N,
            rastreador[t]["semi"] / N,
            rastreador[t]["final"] / N,
            rastreador[t]["campeao"] / N
        ))
        
    df_probs = pd.DataFrame(linhas_prob, columns=[
        "selecao", "prob_grupo", "prob_oitavas", "prob_quartas", 
        "prob_semi", "prob_final", "prob_campea"
    ])
    
    print("\n3. Gravando a Tabela Final de Probabilidades (gold_probabilidades_copa)...")
    salvar_tabela(df_probs)
    
    print("\n👑 CHANCES REAIS DE TÍTULO (TOP 10) 👑")
    top_10 = df_probs.sort_values("prob_campea", ascending=False).head(10)
    # Formatação limpa em Porcentagem
    top_10["Chance (%)"] = (top_10["prob_campea"] * 100).round(1)
    print(top_10[["selecao", "Chance (%)"]].to_string(index=False))

def salvar_tabela(df):
    create_table_sql = """
    DROP TABLE IF EXISTS gold_probabilidades_copa;
    CREATE TABLE gold_probabilidades_copa (
        id bigint generated always as identity primary key,
        selecao text,
        prob_grupo double precision,
        prob_oitavas double precision,
        prob_quartas double precision,
        prob_semi double precision,
        prob_final double precision,
        prob_campea double precision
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
            cols_str = "selecao, prob_grupo, prob_oitavas, prob_quartas, prob_semi, prob_final, prob_campea"
            cur.copy_expert(f"COPY gold_probabilidades_copa ({cols_str}) FROM STDIN WITH (FORMAT CSV, DELIMITER '\t', NULL '')", buffer)
    except Exception as e:
        print(f"Erro ao gravar probabilidades: {e}")
    finally:
        if conn:
            conn.close()

if __name__ == "__main__":
    main()

def preparar(engine):
    df_grupos = pd.read_csv("data/grupos_copa2026.csv")
    df_calendario = pd.read_csv("data/calendario_copa2026.csv")
    df_jogos_grupos = pd.read_sql("SELECT * FROM silver_copa2026 ORDER BY data, id", engine)
    df_elo = pd.read_sql("SELECT selecao, elo FROM silver_elo_atual", engine)
    dict_elo = dict(zip(df_elo['selecao'], df_elo['elo']))
    mod_casa, mod_visitante = carregar_modelos()
    return df_grupos, df_calendario, df_jogos_grupos, mod_casa, mod_visitante, dict_elo

def simular_torneio_detalhado(df_grupos, df_calendario, df_jogos_grupos, mod_casa, mod_visitante, dict_elo):
    todos_times = df_grupos['nation'].tolist()
    pontos = {t: 0 for t in todos_times}
    saldo = {t: 0 for t in todos_times}
    pro = {t: 0 for t in todos_times}
    
    # Lambda Cache local
    cache_lambda = {}
    def get_lambda(t1, t2):
        key = (t1, t2)
        if key in cache_lambda: return cache_lambda[key]
        elo1 = dict_elo.get(t1, 1500.0)
        elo2 = dict_elo.get(t2, 1500.0)
        X_array = np.array([1.0, elo1, elo2, elo1 - elo2, 1, 3, 1.0])
        lc = mod_casa.predict(X_array)[0]
        lv = mod_visitante.predict(X_array)[0]
        cache_lambda[key] = (lc, lv)
        return lc, lv

    # Grupos
    for row in df_jogos_grupos.itertuples():
        casa, visit = row.time_casa, row.time_visitante
        lc, lv = get_lambda(casa, visit)
        gols_c = np.random.poisson(lc)
        gols_v = np.random.poisson(lv)
        saldo[casa] += (gols_c - gols_v)
        saldo[visit] += (gols_v - gols_c)
        pro[casa] += gols_c
        pro[visit] += gols_v
        if gols_c > gols_v: pontos[casa] += 3
        elif gols_c < gols_v: pontos[visit] += 3
        else: pontos[casa] += 1; pontos[visit] += 1

    classificados_slots = {}
    terceiros = []
    tabela_grupos = []
    
    for g in "ABCDEFGHIJKL":
        times_grupo = df_grupos[df_grupos['group'] == g]['nation'].tolist()
        times_grupo.sort(key=lambda t: (pontos[t], saldo[t], pro[t], np.random.rand()), reverse=True)
        classificados_slots[f"1{g}"] = times_grupo[0]
        classificados_slots[f"2{g}"] = times_grupo[1]
        terceiros.append((g, times_grupo[2], pontos[times_grupo[2]], saldo[times_grupo[2]], pro[times_grupo[2]]))
        for i, t in enumerate(times_grupo):
            tabela_grupos.append({
                "posicao": i+1, "grupo": g, "selecao": t, 
                "pontos": pontos[t], "saldo_gols": saldo[t], "gols_pro": pro[t]
            })

    terceiros.sort(key=lambda x: (x[2], x[3], x[4], np.random.rand()), reverse=True)
    top_8_terceiros = terceiros[:8]
    slots_3rds = list(set(df_calendario[df_calendario['home_slot'].str.startswith('3')]['home_slot'].tolist() + 
                          df_calendario[df_calendario['away_slot'].str.startswith('3')]['away_slot'].tolist()))
    
    cost_matrix = np.zeros((8, 8))
    for i, (g_letra, time, _, _, _) in enumerate(top_8_terceiros):
        for j, slot in enumerate(slots_3rds):
            if g_letra in slot: cost_matrix[i, j] = 0
            else: cost_matrix[i, j] = 1000
                
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    for i, j in zip(row_ind, col_ind):
        classificados_slots[slots_3rds[j]] = top_8_terceiros[i][1]

    # Mata-Mata
    mata_mata_log = []
    campeao, vice, terceiro = None, None, None
    for row in df_calendario.itertuples():
        time_c = classificados_slots[row.home_slot]
        time_v = classificados_slots[row.away_slot]
        lc, lv = get_lambda(time_c, time_v)
        gc = np.random.poisson(lc)
        gv = np.random.poisson(lv)
        penaltis = False
        if gc > gv: vencedor, perdedor = time_c, time_v
        elif gc < gv: vencedor, perdedor = time_v, time_c
        else:
            penaltis = True
            vencedor, perdedor = (time_c, time_v) if np.random.rand() > 0.5 else (time_v, time_c)
            
        classificados_slots[f"W{row.match_id[1:]}"] = vencedor
        if pd.notna(row.loser_advances_to) and str(row.loser_advances_to).startswith("M"):
            classificados_slots[f"RU{row.match_id[1:]}"] = perdedor
            
        mata_mata_log.append({
            "fase": row.round, "casa": time_c, "visit": time_v, 
            "gols_c": gc, "gols_v": gv, "penaltis": penaltis, "vencedor": vencedor
        })
        
        if row.round == "Final":
            campeao, vice = vencedor, perdedor
        elif row.round == "3rd":
            terceiro = vencedor
            
    df_grupos_pd = pd.DataFrame(tabela_grupos)
    return campeao, (campeao, vice, terceiro), mata_mata_log, df_grupos_pd
