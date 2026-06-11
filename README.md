# 🏆 IAPredict - Copa do Mundo 2026

Um laboratório completo de **Data Science e Engenharia de Dados** desenhado para prever as chances matemáticas de título para a Copa do Mundo FIFA 2026.

Este projeto utiliza 150 anos de história de partidas internacionais de futebol para treinar um modelo probabilístico (Regressão de Poisson) e rodar milhares de simulações em universos paralelos (Método Monte Carlo), gerando um palpite altamente acurado sobre os grandes favoritos.

## 🚀 Arquitetura do Projeto

O projeto é dividido em 5 pilares estruturais (Pipeline ETL + Machine Learning + Web App):

1. **Camada Bronze e Silver (Engenharia de Dados)**: Ingestão de dados históricos (Kaggle), limpeza, tradução e separação estrita contra *Data Leakage* (jogos da Copa 2026 foram congelados fora do treino).
2. **Ranking ELO (Matemática)**: Criação de um sistema de forças dinâmico (ELO Rating) que pune derrotas vexatórias (Saldo de Gols), descarta amistosos, e favorece jogos recentes através de uma complexa fórmula de Decaimento Exponencial de Meia-Vida temporal.
3. **Rede Neural Estatística (IA)**: Treinamento de um Modelo Linear Generalizado (`statsmodels GLM`) sob uma Curva de Poisson, capaz de isolar a expectativa de gols (xG) para times Mandantes e Visitantes em campo neutro.
4. **O Multiverso (Monte Carlo)**: Um motor algorítmico que joga a Copa do Mundo do início ao fim **1.000 vezes seguidas**, calculando probabilidades exatas de cada nação passar de grupo, vencer disputas de pênaltis e chegar à Grande Final.
5. **Dashboard Visual (Produto)**: Uma aplicação Web interativa desenvolvida em `Streamlit` para visualização das predições em tempo real e testes de cenários únicos no Explorador de Partidas.

## 🛠 Tecnologias Utilizadas

- **Python 3.11+**
- **PostgreSQL 16** (Banco de Dados relacional, containerizado via Docker)
- **Pandas & NumPy** (Tratamento Matricial)
- **Statsmodels & SciPy** (Regressão GLM e Algoritmo Húngaro de Matching Bipartido)
- **Streamlit & Altair** (Frontend Declarativo e Gráficos)
- **Pickle** (Persistência da Inteligência Artificial)

## 📁 Estrutura de Diretórios

```text
📦 IAPredict
 ┣ 📂 data/          # Arquivos estáticos (Calendário FIFA, Grupos, Dataset Raw)
 ┣ 📂 llm/           # Documentações de arquitetura (Product Requirements Document)
 ┣ 📂 models/        # Arquivos binários (.pkl) contendo a IA treinada
 ┣ 📂 src/           # Motores de ETL, Machine Learning e Matemáticos
 │ ┣ 📜 bronze.py, silver.py, gold.py  # Pipeline de Dados
 │ ┣ 📜 elo.py, pesos.py               # Lógica do Ranking
 │ ┣ 📜 poisson.py, treino.py          # Matemática Preditiva
 │ ┣ 📜 previsao.py, monte_carlo.py    # Laboratório Científico
 │ ┗ 📜 bandeiras.py                   # Renderização de Emojis
 ┣ 📜 app.py         # Entrypoint do Web App (Dashboard Streamlit)
 ┣ 📜 .env.example   # Modelo de variáveis de ambiente
 ┗ 📜 requirements.txt
```

## ⚙️ Como Executar Localmente

### 1. Requisitos
- Anaconda ou ambiente virtual Python configurado.
- Banco de Dados PostgreSQL rodando localmente (Porta 5432).

### 2. Configuração do Banco
Crie o arquivo de variáveis de ambiente:
1. Copie o arquivo `.env.example` e renomeie para `.env`.
2. Altere o valor de `DATABASE_URL` para a string de conexão correta do seu PostgreSQL.

### 3. Instalação das Dependências
No Anaconda Prompt (ou terminal de sua preferência), instale os pacotes:
```bash
pip install -r requirements.txt
```

### 4. Executando o Dashboard Web
A IA já está devidamente treinada na pasta `models/` e o banco preparado. Para subir a interface gráfica:
```bash
streamlit run app.py
```
A página abrirá magicamente no seu navegador pelo endereço `http://localhost:8501`.

## 🔬 Laboratório Científico

Caso queira replicar a ciência do projeto, você pode re-treinar o modelo ou simular novamente o Monte Carlo executando individualmente os motores na raiz do projeto:

```bash
# Para re-treinar os pesos dos algoritmos e comparar o MAE:
python src/treino.py

# Para executar o Algoritmo Húngaro e prever 1000 novos multiversos da Copa:
python src/monte_carlo.py
```

---
*Construído como Laboratório prático de Engenharia de Dados, Ciências Estatísticas e Programação Python.*
