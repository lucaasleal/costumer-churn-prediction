import numpy as np
import sys
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import pairwise_distances
from kmodes.kprototypes import KPrototypes

# 1. Exemplo de preparação da base (sem id_cliente e sem churn)
num_cols = ['tempo_cliente_meses', 'mensalidade_rs', 'chamados_suporte', 'atrasos_6m']
cat_cols = ['tipo_contrato', 'forma_pagamento']

df_proc = df[num_cols + cat_cols].copy()

# Padroniza numéricas (média 0, desvio-padrão 1)
scaler = StandardScaler()
df_proc[num_cols] = scaler.fit_transform(df_proc[num_cols])

# Garante que categóricas sejam string
for col in cat_cols:
    df_proc[col] = df_proc[col].astype(str)

# Índices das colunas categóricas e matriz de entrada
cat_idx = [df_proc.columns.get_loc(c) for c in cat_cols]
X_matrix = df_proc.to_numpy()

# 2. Matriz de distância mista (Gower simplificada) para validar com Silhueta
def gower_distance_matrix(df_num, df_cat):
    # Distância Manhattan normalizada pela amplitude nas numéricas
    ranges = (df_num.max() - df_num.min()).replace(0, 1).to_numpy()
    num_dist = pairwise_distances(df_num.to_numpy() / ranges, metric='manhattan')
    # Distância de Hamming (proporção de divergências) nas categóricas
    cat_codes = df_cat.apply(lambda s: s.astype('category').cat.codes).to_numpy()
    cat_dist = pairwise_distances(cat_codes, metric='hamming') * df_cat.shape[1]
    return (num_dist + cat_dist) / (df_num.shape[1] + df_cat.shape[1])

D_gower = gower_distance_matrix(df_proc[num_cols], df_proc[cat_cols])

# 3. Grade de gamma baseada em frações do desvio-padrão médio (sigma)
sigma_medio = df_proc[num_cols].std().mean()  # ~1.0 após StandardScaler
gammas = [0.1, 0.15, 0.25, 0.5, 0.75, 1.0, 1.5]
k_escolhido = 3  # Definido previamente por Elbow/Silhueta/Calinski-Harabasz

resultados = []

for g in gammas:
    gamma_val = round(g * sigma_medio, 4)
    kp = KPrototypes(
        n_clusters=k_escolhido,
        init='Cao',          # Inicialização mais estável que 'Huang' em dados mistos
        gamma=gamma_val,
        n_init=5,
        random_state=42,
        n_jobs=-1
    )
    labels = kp.fit_predict(X_matrix, categorical=cat_idx)
    
    # Validação via Silhueta sobre a distância de Gower
    sil = silhouette_score(D_gower, labels, metric='precomputed')
    tamanhos = pd.Series(labels).value_counts().sort_index().to_dict()
    
    resultados.append({
        'fator_sigma': g,
        'gamma': gamma_val,
        'silhouette_gower': round(sil, 4),
        'tamanhos_clusters': tamanhos
    })

df_resultados = pd.DataFrame(resultados).sort_values('silhouette_gower', ascending=False)
print(df_resultados.to_string(index=False))


# Inspecionando o modelo vencedor
melhor_gamma = df_resultados.iloc[0]['gamma']
kp_best = KPrototypes(n_clusters=k_escolhido, init='Cao', gamma=melhor_gamma, n_init=10, random_state=42)
df['cluster'] = kp_best.fit_predict(X_matrix, categorical=cat_idx)

# 1. Médias numéricas por cluster (na escala original para leitura de negócio)
print(df.groupby('cluster')[num_cols].mean().round(2))

# 2. Distribuição percentual das categorias por cluster
for col in cat_cols:
    print(f"\nDistribuição de {col}:")
    print(pd.crosstab(df['cluster'], df[col], normalize='index').round(3) * 100)