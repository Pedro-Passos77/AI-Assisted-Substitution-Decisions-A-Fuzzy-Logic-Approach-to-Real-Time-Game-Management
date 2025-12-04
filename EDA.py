
# ============================================================
# ⚽ Section 5 – Exploratory Data Analysis (EDA) - Versão Focada
# ============================================================

# === Imports ===
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# === Configurações de Plotagem ===
sns.set_theme(style="whitegrid")

# Define a ordem padrão em INGLÊS e SEM GOLEIROS
PLOT_ORDER = ['Defender', 'Midfielder', 'Forward']

print("Iniciando Análise Exploratória de Dados (EDA) Focada...")

# === Load dataset ===
try:
    df = pd.read_csv("Dataset_limpo_final.csv")
except FileNotFoundError:
    print("ERRO: Arquivo 'Dataset_limpo_final.csv' não encontrado.")
    exit()

# === Create figures folder ===
os.makedirs("figures", exist_ok=True)

# === Remove graph metadata columns (pg_) ===
df = df[[col for col in df.columns if not col.startswith("pg_")]]

# ============================================================
# 🛠️ AJUSTES: FILTRAGEM E TRADUÇÃO
# ============================================================
if "player_position" in df.columns:
    # 1. Remover Goleiros
    print("ℹ️  Removendo Goleiros da análise...")
    df = df[df['player_position'] != 'Goleiro'].copy()

    # 2. Traduzir Posições para Inglês
    print("ℹ️  Traduzindo posições para Inglês...")
    translation_map = {
        'Atacante': 'Forward',
        'Meio-campista': 'Midfielder',
        'Defensor': 'Defender'
    }
    df['player_position'] = df['player_position'].replace(translation_map)
else:
    print("⚠️  AVISO: Coluna 'player_position' não encontrada. Traduções não aplicadas.")

print("\n" + "="*60)
print("📊 RESULTADOS NUMÉRICOS DA ANÁLISE EXPLORATÓRIA")
print("="*60)

# ============================================================
# 1. Distribuição de Idade dos Jogadores
# ============================================================
if "player_age" in df.columns and "playerId" in df.columns:
    print("\n1. 📈 DISTRIBUIÇÃO DE IDADE DOS JOGADORES (Field Players)")
    print("-" * 40)
    
    # Pega apenas uma entrada por jogador
    df_players_uniq = df.drop_duplicates(subset=['playerId'])
    
    # Estatísticas descritivas
    age_stats = df_players_uniq['player_age'].describe()
    print(f"Total de jogadores únicos: {len(df_players_uniq)}")
    print(f"Idade mínima: {age_stats['min']:.1f} anos")
    print(f"Idade máxima: {age_stats['max']:.1f} anos")
    print(f"Idade média: {age_stats['mean']:.1f} anos")
    print(f"Mediana (idade central): {age_stats['50%']:.1f} anos")
    print(f"Desvio padrão: {age_stats['std']:.1f} anos")
    
    # Gráfico
    plt.figure(figsize=(8, 5))
    sns.histplot(data=df_players_uniq, x="player_age", kde=True, bins=25, color="navy")
    plt.title("Player Age Distribution (Field Players Only)")
    plt.xlabel("Player Age (years)")
    plt.ylabel("Number of Players")
    plt.tight_layout()
    plt.savefig("figures/01_distribuicao_idade.png", dpi=200)
    plt.close()
    print("✅ Gráfico salvo: figures/01_distribuicao_idade.png")

# ============================================================
# 2. Boxplot: Performance (Percentil) por Posição
# ============================================================
if "player_position" in df.columns and "playerank_acumulativo_media_percentil" in df.columns:
    print("\n2. 🎯 PERFORMANCE POR POSIÇÃO")
    print("-" * 40)
    
    # Estatísticas por posição
    perf_stats = df.groupby('player_position')['playerank_acumulativo_media_percentil'].describe()
    print("Estatísticas de Performance (Percentil) por Posição:")
    print(perf_stats.round(3))
    
    # Performance média por posição
    perf_media = df.groupby('player_position')['playerank_acumulativo_media_percentil'].mean().sort_values(ascending=False)
    print(f"\nPerformance Média por Posição (ordenada):")
    for pos, media in perf_media.items():
        print(f"  {pos}: {media:.3f}")
    
    # Gráfico
    plt.figure(figsize=(8, 5))
    sns.boxplot(x="player_position", 
                y="playerank_acumulativo_media_percentil", 
                data=df, 
                palette="Set2",
                order=PLOT_ORDER) # Usa a ordem em Inglês sem goleiros
    plt.title("Boxplot: Cumulative Performance (Percentile) by Position")
    plt.xlabel("Player Position")
    plt.ylabel("Performance Percentile (Cumulative)")
    plt.tight_layout()
    plt.savefig("figures/02_boxplot_performance_por_posicao.png", dpi=200)
    plt.close()
    print("✅ Gráfico salvo: figures/02_boxplot_performance_por_posicao.png")

# ============================================================
# 3. Preparação dos Dados para Taxas de Eventos
# ============================================================
event_cols = ["goals_scored", "assists", "cartao_amarelo", "player_position"]
if all(col in df.columns for col in event_cols):
    print("\n3. ⚽ TAXAS DE EVENTOS POR POSIÇÃO")
    print("-" * 40)
    
    # 1. Agregar para o nível Jogador-Partida
    df_player_match = df.groupby(['matchId', 'playerId']).agg(
        total_gols_partida=('goals_scored', 'max'),
        total_assists_partida=('assists', 'max'),
        teve_cartao=('cartao_amarelo', 'max'),
        player_position=('player_position', 'first')
    ).reset_index()

    # 2. Criar flags binárias
    df_player_match['teve_gol'] = (df_player_match['total_gols_partida'] > 0).astype(int)
    df_player_match['teve_assist'] = (df_player_match['total_assists_partida'] > 0).astype(int)

    # 3. Calcular a média (taxa)
    event_rates = df_player_match.groupby('player_position')[['teve_gol', 'teve_assist', 'teve_cartao']].mean().reset_index()
    
    # Estatísticas gerais
    total_partidas = len(df_player_match['matchId'].unique())
    total_jogadores_unicos = len(df_player_match['playerId'].unique())
    print(f"Base de análise: {total_partidas} partidas, {total_jogadores_unicos} jogadores únicos (Excluindo Goleiros)")
    
    # ============================================================
    # 3a. Taxa de GOLS por Posição
    # ============================================================
    print("\n3a. 🥅 TAXA DE GOLS POR POSIÇÃO")
    print("-" * 30)
    
    gol_stats = event_rates[['player_position', 'teve_gol']].copy()
    gol_stats['taxa_gols_pct'] = gol_stats['teve_gol'] * 100
    gol_stats = gol_stats.sort_values('teve_gol', ascending=False)
    
    for _, row in gol_stats.iterrows():
        print(f"  {row['player_position']}: {row['teve_gol']:.3f} ({row['taxa_gols_pct']:.1f}%)")
    
    # Gráfico
    plt.figure(figsize=(8, 5))
    sns.barplot(data=event_rates, x="player_position", y="teve_gol", 
                palette="Blues_d", order=PLOT_ORDER)
    plt.title("Goal Scoring Rate per Match (By Position)")
    plt.xlabel("Player Position")
    plt.ylabel("Probability of Scoring a Goal")
    plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.1%}'))
    plt.tight_layout()
    plt.savefig("figures/03_taxa_gols_por_posicao.png", dpi=200)
    plt.close()
    print("✅ Gráfico salvo: figures/03_taxa_gols_por_posicao.png")

    # ============================================================
    # 3b. Taxa de ASSISTÊNCIAS por Posição
    # ============================================================
    print("\n3b. 🎯 TAXA DE ASSISTÊNCIAS POR POSIÇÃO")
    print("-" * 30)
    
    assist_stats = event_rates[['player_position', 'teve_assist']].copy()
    assist_stats['taxa_assists_pct'] = assist_stats['teve_assist'] * 100
    assist_stats = assist_stats.sort_values('teve_assist', ascending=False)
    
    for _, row in assist_stats.iterrows():
        print(f"  {row['player_position']}: {row['teve_assist']:.3f} ({row['taxa_assists_pct']:.1f}%)")
    
    # Gráfico
    plt.figure(figsize=(8, 5))
    sns.barplot(data=event_rates, x="player_position", y="teve_assist", 
                palette="Greens_d", order=PLOT_ORDER)
    plt.title("Assist Rate per Match (By Position)")
    plt.xlabel("Player Position")
    plt.ylabel("Probability of Providing an Assist")
    plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.1%}'))
    plt.tight_layout()
    plt.savefig("figures/04_taxa_assists_por_posicao.png", dpi=200)
    plt.close()
    print("✅ Gráfico salvo: figures/04_taxa_assists_por_posicao.png")

    # ============================================================
    # 3c. Taxa de CARTÃO AMARELO por Posição
    # ============================================================
    print("\n3c. 🟨 TAXA DE CARTÃO AMARELO POR POSIÇÃO")
    print("-" * 30)
    
    cartao_stats = event_rates[['player_position', 'teve_cartao']].copy()
    cartao_stats['taxa_cartao_pct'] = cartao_stats['teve_cartao'] * 100
    cartao_stats = cartao_stats.sort_values('teve_cartao', ascending=False)
    
    for _, row in cartao_stats.iterrows():
        print(f"  {row['player_position']}: {row['teve_cartao']:.3f} ({row['taxa_cartao_pct']:.1f}%)")
    
    # Gráfico
    plt.figure(figsize=(8, 5))
    sns.barplot(data=event_rates, x="player_position", y="teve_cartao", 
                palette="Reds_d", order=PLOT_ORDER)
    plt.title("Yellow Card Rate per Match (By Position)")
    plt.xlabel("Player Position")
    plt.ylabel("Probability of Receiving a Yellow Card")
    plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.1%}'))
    plt.tight_layout()
    plt.savefig("figures/05_taxa_cartao_por_posicao.png", dpi=200)
    plt.close()
    print("✅ Gráfico salvo: figures/05_taxa_cartao_por_posicao.png")

else:
    print("\n⚠️  Aviso: Colunas necessárias para análise de eventos não encontradas.")

# ============================================================
# RESUMO FINAL
# ============================================================
print("\n" + "="*60)
print("📋 RESUMO DA ANÁLISE EXPLORATÓRIA (FIELD PLAYERS ONLY)")
print("="*60)

if "player_position" in df.columns:
    print("\n📊 DISTRIBUIÇÃO DE JOGADORES POR POSIÇÃO:")
    dist_posicao = df.drop_duplicates('playerId')['player_position'].value_counts()
    for pos, count in dist_posicao.items():
        print(f"  {pos}: {count} jogadores ({count/len(dist_posicao)*100:.1f}%)")

if "playerank_acumulativo_media_percentil" in df.columns:
    print(f"\n🎯 PERFORMANCE GERAL:")
    print(f"  Média geral: {df['playerank_acumulativo_media_percentil'].mean():.3f}")
    print(f"  Mediana geral: {df['playerank_acumulativo_media_percentil'].median():.3f}")
    print(f"  Desvio padrão: {df['playerank_acumulativo_media_percentil'].std():.3f}")

print(f"\n📈 TOTAL DE OBSERVAÇÕES ANALISADAS: {len(df):,}")
print(f"👥 JOGADORES ÚNICOS: {df['playerId'].nunique():,}")
print(f"⚽ PARTIDAS ANALISADAS: {df['matchId'].nunique():,}")

print("\n✅ EDA Focada Concluída!")
