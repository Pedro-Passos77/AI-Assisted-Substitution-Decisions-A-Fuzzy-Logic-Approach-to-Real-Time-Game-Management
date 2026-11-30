#!/usr/bin/env python3
"""
Gera a matriz de correlação de Spearman para as variáveis
do sistema fuzzy e exibe as relações ordenadas por magnitude.
"""

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# Caminho do dataset
file_path = "Dataset_limpo_final.csv"

# Carregar o dataset
df = pd.read_csv(file_path)

# --- Seleção e renomeação de variáveis ---
col_map = {
    "playerank_acumulativo_media_percentil": "P_cum",
    "minutes_played": "Min_played",
    "cartao_amarelo": "Card_Y",
    "momentum_rate": "Momentum",
    "player_age": "Age",
    "goals_scored": "Goals",
    "assists": "Assists",
    
    
}

# Filtra apenas as colunas que estão no dataset
selected = {k: v for k, v in col_map.items() if k in df.columns}
df_sel = df[list(selected.keys())].rename(columns=selected)

print(f"[INFO] Variáveis incluídas na análise: {list(df_sel.columns)}\n")

# --- Cálculo da correlação de Spearman ---
corr_matrix = df_sel.corr(method="spearman")

print("\n--- Matriz de Correlação de Spearman ---")
print(corr_matrix.round(3))

# --- Geração de lista ordenada de correlações (para log detalhado) ---
corr_pairs = (
    corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    .stack()
    .reset_index()
)
corr_pairs.columns = ["Var1", "Var2", "Spearman_corr"]
corr_pairs["Abs_corr"] = corr_pairs["Spearman_corr"].abs()
corr_pairs = corr_pairs.sort_values(by="Abs_corr", ascending=False)

print("\n--- Correlações ordenadas por magnitude ---")
for _, row in corr_pairs.iterrows():
    print(f"{row.Var1:>10} ↔ {row.Var2:<10} ρ = {row.Spearman_corr:.3f}")

# --- Exportar matriz e pares de correlação (opcional) ---
corr_matrix.to_csv("correlacao_spearman_matrix.csv", index=True)
corr_pairs.to_csv("correlacao_spearman_pairs.csv", index=False)

# --- Visualização (Heatmap) ---
plt.figure(figsize=(8, 6))
sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", center=0, fmt=".2f",
            linewidths=0.5, square=True, cbar_kws={"shrink": .8})
plt.title("Spearman Correlation Matrix — Fuzzy System Variables", fontsize=12)
plt.tight_layout()
plt.show()
