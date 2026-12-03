import unicodedata
import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler

# ==============================================================================
# 0. CARREGAMENTO DA BASE ORIGINAL
# ==============================================================================
ARQUIVO_ENTRADA = "base_churn_5000_VF2_aluno.xlsx"
ARQUIVO_SAIDA = "base_churn_comum_clustering.xlsx"

df = pd.read_excel(ARQUIVO_ENTRADA, sheet_name="Dados_Sinteticos_VF2")
print(f"Shape inicial: {df.shape}")

# ==============================================================================
# 1. LIMPEZA ESTRUTURAL E CONSISTÊNCIA TEMPORAL
# ==============================================================================
# 1.1 Remoção de duplicatas exatas (unicidade por id_cliente)
df = df.drop_duplicates().copy()
print(f"Após remover duplicatas: {df.shape}")

# 1.2 Conversão de datas (tratando DD/MM/AAAA e AAAA-MM-DD)
def parse_data_mista(serie: pd.Series) -> pd.Series:
    d1 = pd.to_datetime(serie, format="%d/%m/%Y", errors="coerce")
    d2 = pd.to_datetime(serie, format="%Y-%m-%d", errors="coerce")
    return d1.fillna(d2)


data_base = pd.Timestamp("2026-09-21")

df["data_aquisicao_cliente"] = parse_data_mista(df["data_aquisicao_cliente"])
df["data_ocorrencia_churn"] = parse_data_mista(df["data_ocorrencia_churn"])

# 1.3 Remoção de churn espúrio anterior à data-base / aquisição (15/01/2020)
df = df[
    df["data_ocorrencia_churn"].isna()
    | (df["data_ocorrencia_churn"] >= data_base)
].copy()
print(f"Após remover churn anterior à data-base: {df.shape}")

# 1.4 Filtro de maturação mínima (>= 60 dias ativos na data-base)
dias_ativo = (data_base - df["data_aquisicao_cliente"]).dt.days
df = df[dias_ativo >= 60].copy()
print(f"Após filtro de maturação (>= 60 dias): {df.shape}")

# ==============================================================================
# 2. ENGENHARIA DE ATRIBUTOS TEMPORAIS (SEM DATA LEAKAGE E SEM REDUNDÂNCIA)
# ==============================================================================
# 2.1 Diferença exata em meses calendário até a data-base (2 a 72 meses)
df["tempo_cliente_meses"] = (
    (data_base.year - df["data_aquisicao_cliente"].dt.year) * 12
    + (data_base.month - df["data_aquisicao_cliente"].dt.month)
)

# 2.2 Contagem de chamados válidos (data_aquisicao <= chamado <= data_base)
# Obs.: todos os chamados válidos estão nos últimos 90 dias (total == 90d)
def contar_chamados(row: pd.Series, limite_dias: int | None = None) -> int:
    if pd.isna(row["data_chamado"]):
        return 0

    datas = pd.to_datetime(
        [d.strip() for d in str(row["data_chamado"]).split(",")],
        format="%d/%m/%Y",
        errors="coerce",
    )

    inicio = row["data_aquisicao_cliente"]
    if limite_dias is not None:
        inicio = max(inicio, data_base - pd.Timedelta(days=limite_dias))

    return int(((datas >= inicio) & (datas <= data_base)).sum())


df["numero_chamados_total"] = df.apply(contar_chamados, axis=1)
df["numero_chamados_30_dias"] = df.apply(
    lambda row: contar_chamados(row, limite_dias=30),
    axis=1,
)
df["numero_chamados_60_dias"] = df.apply(
    lambda row: contar_chamados(row, limite_dias=60),
    axis=1,
)

# ==============================================================================
# 3. VALIDADE DE DOMÍNIO (CATEGÓRICAS CANÔNICAS E ANOMALIAS NUMÉRICAS -> NaN)
# ==============================================================================
def normalizar_texto(valor: str) -> str:
    texto = str(valor).strip().lower()
    texto = unicodedata.normalize("NFKD", texto)
    return "".join(c for c in texto if not unicodedata.combining(c))


mapa_contrato = {
    "mensal": "Mensal",
    "anual": "Anual",
    "bienal": "Bienal",
}

mapa_pagamento = {
    "boleto": "Boleto",
    "cartao": "Cartão",
    "pix": "Pix",
}

df["tipo_contrato"] = df["tipo_contrato"].apply(
    lambda v: mapa_contrato.get(normalizar_texto(v), np.nan)
    if pd.notna(v)
    else np.nan
)

df["forma_pagamento"] = df["forma_pagamento"].apply(
    lambda v: mapa_pagamento.get(normalizar_texto(v), np.nan)
    if pd.notna(v)
    else np.nan
)

# Dicionário: mensalidade_rs em [10, 500] | atrasos_6m em [0, 6]
df.loc[
    (df["mensalidade_rs"] < 10) | (df["mensalidade_rs"] > 500),
    "mensalidade_rs",
] = np.nan

df.loc[
    (df["atrasos_6m"] < 0) | (df["atrasos_6m"] > 6),
    "atrasos_6m",
] = np.nan

# ==============================================================================
# 4. SELEÇÃO NÃO-SUPERVISIONADA (SEM id_cliente, DATAS BRUTAS E CHURN)
# ==============================================================================
colunas_comuns = [
    "tempo_cliente_meses",
    "mensalidade_rs",
    "atrasos_6m",
    "numero_chamados_total",
    "numero_chamados_30_dias",
    "numero_chamados_60_dias",
    "tipo_contrato",
    "forma_pagamento",
    "fibra_optica",
    "debito_automatico",
]

df_comum = df[colunas_comuns].copy()

print("\nValores nulos antes da imputação:")
print(df_comum.isna().sum())

# ==============================================================================
# 5. IMPUTAÇÃO COMUM PRESERVANDO A ESCALA ORIGINAL
# ==============================================================================
# Escala temporária usada apenas para a distância do KNNImputer.
# Inclui fibra_optica (r = 0,85 com mensalidade_rs) e debito_automatico para
# preservar a estrutura multivariada na estimativa dos nulos.
cols_knn = [
    "tempo_cliente_meses",
    "mensalidade_rs",
    "atrasos_6m",
    "numero_chamados_total",
    "numero_chamados_30_dias",
    "numero_chamados_60_dias",
    "fibra_optica",
    "debito_automatico",
]

scaler_temp = StandardScaler()
imputer = KNNImputer(n_neighbors=5, weights="distance")

mat_escalada = scaler_temp.fit_transform(df_comum[cols_knn])
mat_imputada = imputer.fit_transform(mat_escalada)
mat_original = scaler_temp.inverse_transform(mat_imputada)

df_knn = pd.DataFrame(mat_original, columns=cols_knn, index=df_comum.index)

df_comum["mensalidade_rs"] = df_knn["mensalidade_rs"].round(2)
df_comum["atrasos_6m"] = df_knn["atrasos_6m"].round().clip(0, 6).astype(int)

for col in ["tipo_contrato", "forma_pagamento"]:
    df_comum[col] = df_comum[col].fillna(df_comum[col].mode()[0])

print("\nValores nulos após imputação:")
print(df_comum.isna().sum())
print(f"\nShape final exportado: {df_comum.shape}")

# Exporta a base comum pronta para cada membro aplicar seu próprio pré-processamento
df_comum.to_excel(ARQUIVO_SAIDA, index=False)