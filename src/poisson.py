import numpy as np
from scipy.stats import poisson

def probabilidades_resultado(lambda_casa, lambda_visitante, max_gols=10):
    """
    Calcula as probabilidades P(Vitória Casa), P(Empate), P(Vitória Visitante)
    usando a distribuição de Poisson para cada time de forma independente.
    """
    prob_casa = 0.0
    prob_empate = 0.0
    prob_visitante = 0.0
    
    # Pre-calcula as probabilidades do grid de 0 a max_gols (Ex: Teto em 10 gols)
    p_c = poisson.pmf(np.arange(max_gols + 1), lambda_casa)
    p_v = poisson.pmf(np.arange(max_gols + 1), lambda_visitante)
    
    for i in range(max_gols + 1):
        for j in range(max_gols + 1):
            p = p_c[i] * p_v[j]
            if i > j:
                prob_casa += p
            elif i == j:
                prob_empate += p
            else:
                prob_visitante += p
                
    return prob_casa, prob_empate, prob_visitante

def resultado_previsto(lambda_casa, lambda_visitante):
    """Retorna 'V' (Vitória), 'E' (Empate) ou 'D' (Derrota) para o time da casa de forma algorítmica."""
    p_v, p_e, p_d = probabilidades_resultado(lambda_casa, lambda_visitante)
    # Argmax clássico: O resultado mais provável é a aposta oficial do robô
    if p_v >= p_e and p_v >= p_d:
        return 'V'
    elif p_e >= p_v and p_e >= p_d:
        return 'E'
    else:
        return 'D'

def resultado_real(gols_casa, gols_visitante):
    """Converte o placar cru em um selo Categórico (V, E, D) para auditar a IA."""
    if gols_casa > gols_visitante:
        return 'V'
    elif gols_casa == gols_visitante:
        return 'E'
    else:
        return 'D'
