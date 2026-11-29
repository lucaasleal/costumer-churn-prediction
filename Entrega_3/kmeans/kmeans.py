import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.impute import KNNImputer
from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score
)
from kneed import KneeLocator
import os

os.makedirs("Entrega_3/kmeans/results", exist_ok=True)

def bic_score(X, labels):
    X = np.asarray(X)

    n, d = X.shape
    clusters = np.unique(labels)
    k = len(clusters)

    n_parameters = k * d + k
    log_likelihood = 0

    for cluster in clusters:

        points = X[labels == cluster]
        nc = len(points)

        if nc <= 1:
            return np.nan

        centroid = points.mean(axis=0)

        variance = np.sum(
            (points - centroid) ** 2
        ) / (nc - 1)

        if variance <= 0:
            return np.nan

        log_likelihood += (
            nc * np.log(nc / n)
            - (nc * d / 2) * np.log(2 * np.pi * variance)
            - (nc - 1) / 2
        )

    return log_likelihood - (n_parameters / 2) * np.log(n)

df = pd.read_excel("Entrega_3/base_churn_5000_VF2_aluno_preprocessada.xlsx")

#Retirada do id_cliente e de churn (não supervisionado), pois o objetivo é prever churn, e o id_cliente não é relevante para o modelo
df = df.drop(['id_cliente', 'churn'], axis=1)

# Definição das colunas numéricas e categóricas
num_cols = [
    'tempo_cliente_meses',
    'mensalidade_rs',
    'atrasos_6m',
    'numero_chamados_total',
    'numero_chamados_30_dias'
]

cat_cols = [
    'tipo_contrato',
    'forma_pagamento',
    'fibra_optica',
    'debito_automatico'
]

df_proc = df[num_cols + cat_cols].copy()

# Verifica valores nulos antes do tratamento
print("Valores nulos antes:")
print(df_proc.isna().sum())

# Padroniza variáveis numéricas
scaler = StandardScaler()
df_proc[num_cols] = scaler.fit_transform(df_proc[num_cols])

# Imputação das variáveis numéricas utilizando KNN
imputer = KNNImputer(
    n_neighbors=5,
    weights='distance'
)

df_proc[num_cols] = imputer.fit_transform(df_proc[num_cols])

# Imputação das variáveis categóricas pela moda
for col in cat_cols:
    df_proc[col] = df_proc[col].fillna(
        df_proc[col].mode()[0]
    ).astype(str)

# One-Hot Encoding
df_proc = pd.get_dummies(
    df_proc,
    columns=cat_cols,
    dtype=float
)

# Verifica valores nulos após tratamento
print("Valores nulos depois:")
print(df_proc.isna().sum())

X = df_proc

# K-Means
resultados = []
modelos = {}

for k in range(1, 16):

    kmeans = KMeans(
        n_clusters=k,
        init="k-means++",
        n_init=20,
        max_iter=300,
        random_state=42
    )

    labels = kmeans.fit_predict(X)

    modelos[k] = kmeans

    resultados.append({
        'K': k,
        'SSE': kmeans.inertia_,
        'Silhouette': silhouette_score(X, labels) if k > 1 else np.nan,
        'Calinski-Harabasz': calinski_harabasz_score(X, labels) if k > 1 else np.nan,
        'Davies-Bouldin': davies_bouldin_score(X, labels) if k > 1 else np.nan,
        'BIC': bic_score(X, labels)
    })

    print(f"K = {k} finalizado")

resultados = pd.DataFrame(resultados)

print(resultados.round(4).to_string(index=False))

fig, axes = plt.subplots(2, 3, figsize=(17, 10))

metricas = [
    'SSE',
    'Silhouette',
    'Calinski-Harabasz',
    'Davies-Bouldin',
    'BIC'
]

for ax, metrica in zip(axes.flat, metricas):

    ax.plot(
        resultados['K'],
        resultados[metrica],
        marker='o'
    )

    ax.set_title(metrica)
    ax.set_xlabel('Número de clusters (K)')
    ax.set_ylabel(metrica)
    ax.set_xticks(resultados['K'])
    ax.grid(alpha=0.3)

fig.delaxes(axes[1, 2])

plt.suptitle('K-Means - Avaliação da quantidade de clusters')
plt.savefig("Entrega_3/kmeans/results/metricas_kmeans.png", dpi=300)
plt.tight_layout()
plt.show()



# Identificação do cotovelo
elbow = KneeLocator(
    resultados['K'],
    resultados['SSE'],
    curve='convex',
    direction='decreasing'
)

melhores_k = {
    'Elbow': elbow.elbow,

    'Silhouette': resultados.loc[
        resultados['Silhouette'].idxmax(), 'K'
    ],

    'Calinski-Harabasz': resultados.loc[
        resultados['Calinski-Harabasz'].idxmax(), 'K'
    ],

    'Davies-Bouldin': resultados.loc[
        resultados['Davies-Bouldin'].idxmin(), 'K'
    ],

    'BIC': resultados.loc[
        resultados['BIC'].idxmax(), 'K'
    ] if resultados['BIC'].notna().any() else None
}

votos = pd.Series(melhores_k).dropna().astype(int)

print("\nMelhor K por métrica:")
print(votos)

print("\nQuantidade de votos:")
print(votos.value_counts())


#Modelo final
best_k = 3

kmeans = modelos[best_k]

labels = kmeans.labels_

df['cluster'] = labels

print("Quantidade de clientes por cluster:")
print(df['cluster'].value_counts().sort_index())

print("\nPercentual de clientes por cluster:")
print(
    df['cluster'].value_counts(normalize=True)
    .sort_index() * 100
)


#Distancias intra e inter-cluster
centroides = kmeans.cluster_centers_

X_array = X.to_numpy()

distancias_intra = []

for i in range(best_k):

    pontos = X_array[labels == i]

    distancias = np.linalg.norm(
        pontos - centroides[i],
        axis=1
    )

    distancias_intra.append({
        'Cluster': i,
        'Clientes': len(pontos),
        'Distancia_media': distancias.mean(),
        'Distancia_maxima': distancias.max(),
        'Desvio_padrao': distancias.std(),
        'SSE': np.sum(distancias ** 2)
    })

df_intra = pd.DataFrame(distancias_intra)

print(df_intra.round(4))

from sklearn.metrics import pairwise_distances

distancias_inter = pairwise_distances(
    centroides,
    metric='euclidean'
)

df_inter = pd.DataFrame(
    distancias_inter,
    index=range(best_k),
    columns=range(best_k)
)

print(df_inter.round(4))

plt.figure(figsize=(7, 5))

sns.heatmap(
    df_inter,
    annot=True,
    cmap='Blues',
    fmt='.2f'
)

plt.title('Distâncias entre centróides')
plt.xlabel('Cluster')
plt.ylabel('Cluster')
plt.tight_layout()
plt.savefig("Entrega_3/kmeans/results/distancias_centroide.png", dpi=300)
plt.show()