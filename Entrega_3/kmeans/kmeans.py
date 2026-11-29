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


# Dispersão Within-Between

media_global = X_array.mean(axis=0)

SW = kmeans.inertia_

SB = 0

for i in range(best_k):
    n_i = np.sum(labels == i)

    SB += n_i * np.sum(
        (centroides[i] - media_global) ** 2
    )

ST = SW + SB

print("\nAnálise Within-Between")
print(f"Within: {SW:.4f}")
print(f"Between: {SB:.4f}")
print(f"Total: {ST:.4f}")
print(f"Between/Within: {SB / SW:.4f}")
print(f"Dispersão explicada: {100 * SB / ST:.2f}%")

from sklearn.decomposition import PCA

pca = PCA(n_components=2)

X_pca = pca.fit_transform(X)

centroides_pca = pca.transform(
    pd.DataFrame(centroides, columns=X.columns)
)

plt.figure(figsize=(10, 7))

sns.scatterplot(
    x=X_pca[:, 0],
    y=X_pca[:, 1],
    hue=labels.astype(str),
    palette='Set1',
    alpha=0.5,
    s=20
)

plt.scatter(
    centroides_pca[:, 0],
    centroides_pca[:, 1],
    marker='X',
    s=250,
    c='black',
    label='Centróides'
)

plt.xlabel(
    f'PC1 ({pca.explained_variance_ratio_[0]*100:.2f}%)'
)

plt.ylabel(
    f'PC2 ({pca.explained_variance_ratio_[1]*100:.2f}%)'
)

plt.title('Visualização dos clusters - PCA')
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    "Entrega_3/kmeans/results/clusters_pca.png",
    dpi=300,
    bbox_inches='tight'
)


plt.close()

print(
    "Variância preservada pelo PCA:",
    pca.explained_variance_ratio_.sum()
)

contagem = df['cluster'].value_counts().sort_index()

plt.figure(figsize=(8, 5))

ax = sns.barplot(
    x=contagem.index,
    y=contagem.values,
    hue=contagem.index,
    palette='Set1',
    legend=False
)

for container in ax.containers:
    ax.bar_label(container)

plt.title('Quantidade de clientes por cluster')
plt.xlabel('Cluster')
plt.ylabel('Quantidade de clientes')
plt.tight_layout()

plt.savefig(
    "Entrega_3/kmeans/results/distribuicao_clusters.png",
    dpi=300
)


plt.close()

df_centroides = pd.DataFrame(
    centroides,
    columns=X.columns,
    index=[f'Cluster {i}' for i in range(best_k)]
)

plt.figure(figsize=(15, 5))

sns.heatmap(
    df_centroides,
    annot=True,
    cmap='coolwarm',
    center=0,
    fmt='.2f'
)

plt.title('Características dos centróides')
plt.xlabel('Features')
plt.ylabel('Clusters')
plt.tight_layout()

plt.savefig(
    "Entrega_3/kmeans/results/heatmap_centroides.png",
    dpi=300,
    bbox_inches='tight'
)


plt.close()

df_analise = df[num_cols + cat_cols].copy()

# Retorna os valores numéricos para a escala original
df_analise[num_cols] = scaler.inverse_transform(
    X[num_cols]
)

# Recupera as categorias com imputação pela moda
for col in cat_cols:
    df_analise[col] = df_analise[col].fillna(
        df_analise[col].mode()[0]
    ).astype(str)

df_analise['cluster'] = labels

# Média das variáveis numéricas por cluster
perfil_numerico = df_analise.groupby(
    'cluster'
)[num_cols].mean()

print("\nPerfil numérico dos clusters:")
print(perfil_numerico.round(2))

# Estatísticas descritivas completas
estatisticas = df_analise.groupby(
    'cluster'
)[num_cols].agg(['mean', 'median', 'std', 'min', 'max'])

print(estatisticas.round(2))

perfil_numerico.to_csv(
    "Entrega_3/kmeans/results/perfil_numerico.csv"
)

fig, axes = plt.subplots(2, 3, figsize=(18, 10))

for ax, col in zip(axes.flat, num_cols):

    sns.boxplot(
        data=df_analise,
        x='cluster',
        y=col,
        hue='cluster',
        palette='Set1',
        legend=False,
        ax=ax
    )

    ax.set_title(col)
    ax.set_xlabel('Cluster')
    ax.set_ylabel('Valor')
    ax.grid(alpha=0.2)

fig.delaxes(axes[1, 2])

fig.suptitle(
    'Distribuição das variáveis numéricas por cluster'
)

fig.tight_layout()

fig.savefig(
    "Entrega_3/kmeans/results/boxplots_numericos.png",
    dpi=300,
    bbox_inches='tight'
)


plt.close(fig)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

for ax, col in zip(axes.flat, cat_cols):

    tabela = pd.crosstab(
        df_analise['cluster'],
        df_analise[col],
        normalize='index'
    ) * 100

    print(f"\nDistribuição de {col}:")
    print(tabela.round(2))

    tabela.plot(
        kind='bar',
        stacked=True,
        ax=ax,
        colormap='Set2'
    )

    ax.set_title(col)
    ax.set_ylabel('Percentual (%)')
    ax.set_xlabel('Cluster')
    ax.set_ylim(0, 100)
    ax.tick_params(axis='x', rotation=0)
    ax.legend(title=col)

fig.suptitle(
    'Distribuição das variáveis categóricas por cluster'
)

fig.tight_layout()

fig.savefig(
    "Entrega_3/kmeans/results/distribuicao_categoricas.png",
    dpi=300,
    bbox_inches='tight'
)


plt.close(fig)

from sklearn.tree import (
    DecisionTreeClassifier,
    plot_tree,
    export_text
)

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Utiliza valores numéricos nas escalas originais
# para produzir regras mais interpretáveis
X_tree = pd.get_dummies(
    df_analise[num_cols + cat_cols],
    columns=cat_cols,
    dtype=float
)

y_tree = labels

X_train, X_test, y_train, y_test = train_test_split(
    X_tree,
    y_tree,
    test_size=0.2,
    random_state=42,
    stratify=y_tree
)

arvore = DecisionTreeClassifier(
    max_depth=4,
    random_state=42
)

arvore.fit(X_train, y_train)

y_pred = arvore.predict(X_test)

print(
    "Fidelidade da árvore:",
    accuracy_score(y_test, y_pred)
)

# Extração das regras
regras = export_text(
    arvore,
    feature_names=X_tree.columns.tolist()
)

print(regras)

with open(
    "Entrega_3/kmeans/results/regras_clusters.txt",
    "w",
    encoding="utf-8"
) as arquivo:
    arquivo.write(regras)

# Visualização da árvore
plt.figure(figsize=(25, 12))

plot_tree(
    arvore,
    feature_names=X_tree.columns,
    class_names=[
        f'Cluster {i}' for i in arvore.classes_
    ],
    filled=True,
    rounded=True,
    fontsize=9
)

plt.title('Árvore de decisão - Explicação dos clusters')
plt.tight_layout()

plt.savefig(
    "Entrega_3/kmeans/results/arvore_clusters.png",
    dpi=300,
    bbox_inches='tight'
)


plt.close()

importancias = pd.Series(
    arvore.feature_importances_,
    index=X_tree.columns
).sort_values(ascending=False)

print(importancias)

plt.figure(figsize=(10, 7))

sns.barplot(
    x=importancias.values,
    y=importancias.index,
    color='steelblue'
)

plt.title('Importância dos atributos na explicação dos clusters')
plt.xlabel('Importância')
plt.ylabel('Feature')
plt.tight_layout()

plt.savefig(
    "Entrega_3/kmeans/results/importancia_features.png",
    dpi=300,
    bbox_inches='tight'
)


plt.close()


from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

tsne = TSNE(
    n_components=2,
    perplexity=30,
    learning_rate='auto',
    init='pca',
    random_state=42
)

X_tsne = tsne.fit_transform(X)

plt.figure(figsize=(10, 7))

sns.scatterplot(
    x=X_tsne[:, 0],
    y=X_tsne[:, 1],
    hue=labels.astype(str),
    palette='Set1',
    alpha=0.6,
    s=25
)

plt.title('Visualização dos clusters - t-SNE')
plt.xlabel('t-SNE 1')
plt.ylabel('t-SNE 2')
plt.legend(title='Cluster')
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    "Entrega_3/kmeans/results/clusters_tsne.png",
    dpi=300,
    bbox_inches='tight'
)

plt.close()

import umap.umap_ as umap
import matplotlib.pyplot as plt
import seaborn as sns

umap_model = umap.UMAP(
    n_components=2,
    n_neighbors=15,
    min_dist=0.1,
    random_state=42
)

X_umap = umap_model.fit_transform(X)

plt.figure(figsize=(10, 7))

sns.scatterplot(
    x=X_umap[:, 0],
    y=X_umap[:, 1],
    hue=labels.astype(str),
    palette='Set1',
    alpha=0.6,
    s=25
)

plt.title('Visualização dos clusters - UMAP')
plt.xlabel('UMAP 1')
plt.ylabel('UMAP 2')
plt.legend(title='Cluster')
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    "Entrega_3/kmeans/results/clusters_umap.png",
    dpi=300,
    bbox_inches='tight'
)

plt.show()
plt.close()