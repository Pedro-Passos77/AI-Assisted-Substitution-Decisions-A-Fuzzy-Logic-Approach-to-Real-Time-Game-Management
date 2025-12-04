#!/usr/bin/env python3
"""
Playerank enrichment — versão robusta (v4 - Final Modular).

Entrada (padrão):
 - dataset_playerank_intervals.csv
 - data/players.csv
 - data/matches_*.csv
 - data/events_*.csv
Saída:
 - playerank_enriquecido.csv

Melhorias v4:
- Lógica de Gols Modular (Tag 101 - Own Goal 102).
- Lógica de Assistências Modular (Tag 301).
- Cálculos Cumulativos (0 -> T).
- Taxa de Momentum (Janela de 15 min).
"""
import pandas as pd
import numpy as np
import glob
import os
import ast
import re
import sys
from datetime import datetime

# -------------------------
# Configurações
# -------------------------
INTERVALO_SEG = 300  # segundos (5 min)
MOMENTUM_WINDOW_SIZE = 3 # Janela de 15 minutos (3 * 5 min)

PATH_INTERVALS_IN = 'dataset_playerank_intervals.csv'
PATH_PLAYERS_IN = 'data/players.csv'
PATH_MATCHES_IN = 'data/matches_*.csv'
PATH_EVENTS_IN = 'data/events_*.csv'
PATH_OUTPUT = 'playerank_enriquecido.csv'

# -------------------------
# Helpers Gerais
# -------------------------
def ensure_columns(df, cols, name):
    miss = [c for c in cols if c not in df.columns]
    if miss:
        raise KeyError(f"Arquivo {name} faltando colunas: {miss}")

def _get_total_seconds_vectorized(df: pd.DataFrame) -> pd.Series:
    ensure_columns(df, ['eventSec', 'matchPeriod'], 'events')
    event_sec = pd.to_numeric(df['eventSec'], errors='coerce').fillna(0.0)
    period = df['matchPeriod'].astype(str).str.strip().str.upper()

    conditions = [
        period.isin(['2H', '2', 'SECONDHALF']),
        period.isin(['E1', 'EXTRA1']),
        period.isin(['E2', 'EXTRA2'])
    ]
    choices = [
        event_sec + 2700.0,
        event_sec + 5400.0,
        event_sec + 6300.0
    ]
    return np.select(conditions, choices, default=event_sec)

def _map_position_vectorized(series: pd.Series) -> pd.Series:
    def get_code(role_str):
        try:
            d = ast.literal_eval(str(role_str))
            return d.get('code2', 'UNK')
        except Exception:
            m = re.search(r"['\"]?code2['\"]?\s*[:=]\s*['\"]?([A-Z]{2})['\"]?", str(role_str))
            return m.group(1) if m else 'UNK'
    codes = series.apply(get_code)
    return pd.Series(np.select(
        [codes == 'GK', codes == 'DF', codes == 'MD', codes == 'FW'],
        ['Goleiro', 'Defensor', 'Meio-campista', 'Atacante'],
        default='Desconhecido'
    ), index=series.index)

def _calculate_age(birth_date_str, match_date_str):
    try:
        birth = pd.to_datetime(birth_date_str, errors='coerce')
        match = pd.to_datetime(match_date_str, errors='coerce')
        if pd.isna(birth) or pd.isna(match):
            return None
        return match.year - birth.year - ((match.month, match.day) < (birth.month, birth.day))
    except Exception:
        return None

def parse_intervalo(tempo_partida_str: str, intervalo_seg: int) -> int:
    if pd.isna(tempo_partida_str):
        return 0
    s = str(tempo_partida_str)
    if ':' in s:
        mm = s.split(':')[0]
        try:
            minuto = float(mm)
        except:
            minuto = float(re.findall(r"[\d\.]+", s)[0]) if re.findall(r"[\d\.]+", s) else 0.0
    else:
        m = re.search(r"[\d\.]+", s)
        minuto = float(m.group(0)) if m else 0.0
    intervalo_min = intervalo_seg / 60.0
    return int(minuto // intervalo_min)

# ==================================================================
# LÓGICAS ROBUSTAS DE DETECÇÃO (GOLS E ASSISTÊNCIAS)
# ==================================================================

def apply_robust_goal_logic(df_events: pd.DataFrame) -> pd.Series:
    """
    Identifica GOLS válidos (exclui gols contra).
    Retorna Series Booleana.
    """
    print("[INFO] Detectando Gols (Tag 101 - Tag 102)...")
    
    if 'eventName' not in df_events.columns:
        return pd.Series(False, index=df_events.index)
        
    # Filtra apenas eventos de Chute (Shot) ou situações de gol
    # (Alguns datasets marcam gol em Free Kick, então olhamos tags primeiro)
    
    # Máscara base
    is_goal = pd.Series(False, index=df_events.index)
    
    if 'tags' in df_events.columns:
        tags_str = df_events['tags'].astype(str)
        # Tag 101: Goal
        has_goal_tag = tags_str.str.contains(r"id['\"]?\s*:\s*101", regex=True)
        # Tag 102: Own Goal (Gol Contra)
        is_own_goal = tags_str.str.contains(r"id['\"]?\s*:\s*102", regex=True)
        
        # É gol se tiver tag 101 E NÃO tiver tag 102
        is_goal = has_goal_tag & (~is_own_goal)
    
    # Fallback textual se tags falharem (opcional, mas mantido por segurança)
    if not is_goal.any():
        goal_indicators = ['goal', 'golo']
        for col in ['subEventName', 'shot_outcome', 'outcome']:
            if col in df_events.columns:
                is_goal |= df_events[col].astype(str).str.lower().str.contains('|'.join(goal_indicators), na=False)
                
    return is_goal

def apply_robust_assist_logic(df_events: pd.DataFrame) -> pd.Series:
    """
    Identifica ASSISTÊNCIAS válidas (Tag 301).
    Retorna Series Booleana.
    """
    print("[INFO] Detectando Assistências (Tag 301)...")
    
    if 'tags' not in df_events.columns:
        print("[WARN] Coluna 'tags' ausente. Assistências = 0.")
        return pd.Series(False, index=df_events.index)
    
    tags_str = df_events['tags'].fillna('').astype(str)
    
    # Tag 301: Assist
    # Regex busca 'id': 301 ou variações de json
    mask_assist = tags_str.str.contains(r"id['\"]?\s*:\s*301", regex=True)
    
    return mask_assist

# ==================================================================
# PIPELINE PRINCIPAL
# ==================================================================

# 1. Load Events
event_files = glob.glob(PATH_EVENTS_IN)
if not event_files:
    raise FileNotFoundError(f"Nenhum arquivo de evento em '{PATH_EVENTS_IN}'")

print(f"[INFO] Carregando {len(event_files)} arquivos de eventos...")
df_events = pd.concat((pd.read_csv(f, low_memory=False) for f in event_files), ignore_index=True)

# Sanity check
for col in ['eventSec','matchPeriod','matchId','playerId']:
    if col not in df_events.columns:
        raise KeyError(f"Coluna '{col}' faltando em events.")

# Prepara tempo
print("[INFO] Calculando tempo contínuo...")
df_events['total_seconds'] = _get_total_seconds_vectorized(df_events)
df_events['intervalo'] = (df_events['total_seconds'] // INTERVALO_SEG).astype(int)

# -------------------------
# 2. Agregação de GOLS (Robusta)
# -------------------------
goal_mask = apply_robust_goal_logic(df_events)
# Deduplica para evitar contar o mesmo gol múltiplas vezes (erro comum em datasets sujos)
df_goals_unique = df_events[goal_mask].drop_duplicates(subset=["matchId", "playerId", "total_seconds"])
print(f"      -> Total Gols Únicos: {len(df_goals_unique)}")

df_goals_count = df_goals_unique.groupby(["matchId","playerId","intervalo"]).size().reset_index(name="goals_scored")

# -------------------------
# 3. Agregação de ASSISTÊNCIAS (Robusta)
# -------------------------
assist_mask = apply_robust_assist_logic(df_events)
# Deduplica assistências também
df_assists_unique = df_events[assist_mask].drop_duplicates(subset=["matchId", "playerId", "total_seconds"])
print(f"      -> Total Assistências Únicas: {len(df_assists_unique)}")

df_assists_count = df_assists_unique.groupby(["matchId","playerId","intervalo"]).size().reset_index(name="assists")

# -------------------------
# 4. Load Datasets Base
# -------------------------
print(f"[INFO] Carregando intervals: {PATH_INTERVALS_IN}")
df_intervals = pd.read_csv(PATH_INTERVALS_IN)

print(f"[INFO] Carregando players e matches...")
df_players = pd.read_csv(PATH_PLAYERS_IN)
df_matches = pd.concat((pd.read_csv(f, low_memory=False) for f in glob.glob(PATH_MATCHES_IN)), ignore_index=True)

# Normaliza nomes de colunas
if 'wyId' in df_matches.columns: df_matches.rename(columns={'wyId':'matchId'}, inplace=True)
if 'dateutc' in df_matches.columns: df_matches.rename(columns={'dateutc':'match_date'}, inplace=True)
if 'matchDate' in df_matches.columns: df_matches.rename(columns={'matchDate':'match_date'}, inplace=True)
if 'wyId' in df_players.columns: df_players.rename(columns={'wyId':'playerId'}, inplace=True)

# Tipos numéricos para IDs
for df in [df_intervals, df_players, df_matches, df_goals_count, df_assists_count]:
    for c in ['playerId','matchId']:
        if c in df.columns: df[c] = pd.to_numeric(df[c], errors='coerce')

df_intervals = df_intervals.dropna(subset=['playerId','matchId'])
df_intervals[['playerId','matchId']] = df_intervals[['playerId','matchId']].astype(int)

# -------------------------
# 5. Merges e Enriquecimento
# -------------------------
print("[INFO] Realizando Merges...")
# Matches
df = df_intervals.merge(df_matches[['matchId','match_date']], on='matchId', how='left')
# Players
df = df.merge(df_players[['playerId','birthDate','role']], on='playerId', how='left')

# Features Extras
df['player_age'] = df.apply(lambda r: _calculate_age(r.get('birthDate'), r.get('match_date')), axis=1)
df['player_position'] = _map_position_vectorized(df['role'].fillna("{'code2':'UNK'}"))
df['intervalo'] = df['Tempo_Partida'].apply(lambda x: parse_intervalo(x, INTERVALO_SEG))

# -------------------------
# 6. Merge Gols/Assistências
# -------------------------
# Merge usando o intervalo calculado ou original (preferência pelo original se consistente)
merge_keys = ['matchId','playerId','intervalo']
df_final = df.merge(df_goals_count, on=merge_keys, how='left')
df_final = df_final.merge(df_assists_count, on=merge_keys, how='left')

df_final['goals_scored'] = df_final['goals_scored'].fillna(0).astype(int)
df_final['assists'] = df_final['assists'].fillna(0).astype(int)

# -------------------------
# 7. CÁLCULO CUMULATIVO (0 -> T)
# -------------------------
print("[INFO] Calculando Acumulados (Gols/Assists)...")
df_final.sort_values(by=['matchId', 'playerId', 'intervalo'], inplace=True)

df_final['goals_scored_acum'] = df_final.groupby(['matchId', 'playerId'])['goals_scored'].cumsum().astype(int)
df_final['assists_acum'] = df_final.groupby(['matchId', 'playerId'])['assists'].cumsum().astype(int)

# Substitui as colunas originais pelas acumuladas para o output final
df_final['goals_scored'] = df_final['goals_scored_acum']
df_final['assists'] = df_final['assists_acum']

# =================================================================
# 8. MOMENTUM (DIFERENÇA DE PERCENTIL)
# =================================================================
print("[INFO] Calculando Momentum (Diferença de Percentil)...")

# Define qual coluna usar (Prioridade: Percentil, Fallback: Raw)
metric_col = 'playerank_fatia_percentil'

# Fallback de segurança caso o percentil não tenha sido calculado antes
if metric_col not in df_final.columns:
    print(f"[WARN] Coluna '{metric_col}' não encontrada. Usando 'playerank_fatia_raw'.")
    metric_col = 'playerank_fatia_raw'
else:
    print(f"      -> Usando base: {metric_col}")

# Garante a ordem temporal correta (Partida -> Jogador -> Intervalo)
df_final.sort_values(by=['matchId', 'playerId', 'intervalo'], inplace=True)

# Calcula a diferença simples: Percentil do Intervalo T - Percentil do Intervalo T-1
# fillna(0.0) garante que a primeira fatia do jogador não fique vazia (Momentum inicial = 0)
df_final['momentum_rate'] = df_final.groupby(['matchId', 'playerId'])[metric_col].diff().fillna(0.0)
# -------------------------
# Output
# -------------------------
drop_cols = ['birthDate','role','match_date', 'rolling_mean', 'saldo_gols', 'goals_scored_acum', 'assists_acum', 'intervalo', 'total_seconds']
df_final.drop(columns=[c for c in drop_cols if c in df_final.columns], inplace=True)

df_final.to_csv(PATH_OUTPUT, index=False)
print(f"\n[SUCESSO] Arquivo gerado: {PATH_OUTPUT}")
print(df_final[['matchId','playerId','goals_scored','assists','momentum_rate']].head(5).to_string(index=False))