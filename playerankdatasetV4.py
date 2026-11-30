#!/usr/bin/env python3
#playerank_full_aprimorado_v11.py
# (Modificado para v11 - Lógica de Receptor de Passe Refinada)

#Script que implementa features de estado e cumulativas (usando MÉDIA), com
#normalização por PERCENTIL/RANK DENTRO DE CADA PARTIDA.
#- REQUER: pip install pandas numpy scikit-learn tqdm networkx

#Implementa a lógica de agregação por BLOCOS de 5 minutos:
#- A fatia de tempo (slice) base é de 5 minutos (300s).

#Integração de Grafos:
#- Usa Eigenvector Centrality ('pg_ec') como 'Centralidade_de_Rede'
#- Usa outras métricas (bc, cc, degree) como features no 'Score_Técnico'
#- Fórmula: Score = (1 - alpha_net) * Score_Técnico + alpha_net * Centralidade_de_Rede
#- Lógica de Receptor (v11): Baseada no próximo evento de posse do time.

import os
import glob
import json
import difflib
import unicodedata
import sys
import argparse
from typing import Tuple, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler 
import networkx as nx # Importação para grafos

try:
    from tqdm.auto import tqdm
    tqdm.pandas(desc="[Pandas] Progresso")
except ImportError:
    print("Biblioteca 'tqdm' não encontrada. Barras de progresso não serão exibidas.", file=sys.stderr)
    print("Para instalar, execute: pip install tqdm", file=sys.stderr)
    
    def tqdm(iterable, *args, **kwargs):
        return iterable
    
    class TqdmPandas:
        def pandas(self, *args, **kwargs):
            pass
    tqdm = TqdmPandas()

# ================= FUNÇÕES DE PROCESSAMENTO DE EVENTOS =================
# ======================================================
# FUNÇÃO — Lógica Robusta de Detecção de Gols
# ======================================================
def apply_robust_goal_logic(df_events: pd.DataFrame) -> pd.Series:
    if 'eventName' not in df_events.columns:
        raise KeyError("Coluna 'eventName' ausente em df_events")

    shot_mask = df_events['eventName'].astype(str).str.lower() == 'shot'
    df_shots = df_events[shot_mask].copy()
    if df_shots.empty:
        return pd.Series(False, index=df_events.index)

    df_shots['is_goal_temp'] = 0

    # Tags robustas
    if 'tags' in df_shots.columns:
        goal_tag_mask = df_shots['tags'].astype(str).str.contains(r"id['\"]?\s*:\s*101", regex=True)
        own_goal_mask  = df_shots['tags'].astype(str).str.contains(r"id['\"]?\s*:\s*102", regex=True)
        df_shots.loc[goal_tag_mask, 'is_goal_temp'] = 1

    # Texto alternativo
    goal_indicators = ['goal','golo']
    for col in ['subEventName','outcome','result']:
        if col in df_shots.columns:
            df_shots.loc[
                df_shots[col].astype(str).str.lower().str.contains('|'.join(goal_indicators), na=False),
                'is_goal_temp'
            ] = 1

    # Remover gols contra
    if 'tags' in df_shots.columns:
        df_shots.loc[own_goal_mask, 'is_goal_temp'] = 0

    goal_mask = pd.Series(False, index=df_events.index)
    goal_mask.loc[df_shots[df_shots['is_goal_temp']==1].index] = True

    return goal_mask


def normalize_name(s: str) -> str:
    if pd.isna(s):
        return ""
    s = str(s).strip().lower()
    s = unicodedata.normalize('NFKD', s)
    s = ''.join(c for c in s if not unicodedata.combining(c))
    for ch in [' ', '_', '-', ':', '.','/','\\','(',')','*']:
        s = s.replace(ch, '')
    return s

def load_event_csvs(folder: str) -> pd.DataFrame:
    files = glob.glob(os.path.join(folder, "*.csv"))
    if not files:
        print(f"ERRO: nenhum CSV encontrado em '{folder}'.", file=sys.stderr)
        sys.exit(1)
    
    dfs = []
    print(f"[INFO] Encontrados {len(files)} arquivos CSV.")
    
    for f in tqdm(files, desc="[ETAPA 1/7] Carregando CSVs", unit="file"):
        try:
            df = pd.read_csv(f, low_memory=False)
            df['_source_file'] = os.path.basename(f)
            dfs.append(df)
        except Exception as e:
            print(f"Falha ao ler {f}: {e}", file=sys.stderr)
            
    if not dfs:
        print("ERRO: nenhum CSV válido carregado.", file=sys.stderr)
        sys.exit(1)
    
    print("[INFO] Concatenando arquivos...")
    df_all = pd.concat(dfs, ignore_index=True)
    print(f"[INFO] Carregados {len(df_all)} eventos de {len(files)} arquivos.")
    return df_all

def preprocess_events(df: pd.DataFrame, intervalo_seg: int) -> pd.DataFrame:
    """
    Função unificada para calcular tempo, fatias, features e cartões.
    """
    print(f"[INFO] [ETAPA 2/7] Pré-processando eventos (Tempo, Features, Cartões)...")
    
    required_cols = ['eventSec', 'matchPeriod']
    if not all(col in df.columns for col in required_cols):
        print(f"ERRO: colunas {required_cols} não encontradas.", file=sys.stderr)
        sys.exit(1)

    df['eventSec'] = pd.to_numeric(df['eventSec'], errors='coerce')
    df = df.dropna(subset=['eventSec', 'matchPeriod']).copy()
    
    period = df['matchPeriod'].astype(str).str.strip().str.upper()
    
    conditions = [
        period.isin(['2H', '2', 'SECONDHALF']),
        period.isin(['E1', 'EXTRA1']),
        period.isin(['E2', 'EXTRA2'])
    ]
    choices = [
        df['eventSec'] + 2700.0,
        df['eventSec'] + 5400.0,
        df['eventSec'] + 6300.0
    ]
    
    df['total_seconds'] = np.select(conditions, choices, default=df['eventSec'])
    # Arredonda para cima para garantir que o intervalo 0 cubra 0s
    df['intervalo'] = (df['total_seconds'] // intervalo_seg).astype(int)
    
    df['eventName'] = df.get('eventName','').fillna('').astype(str)
    df['subEventName'] = df.get('subEventName','').fillna('').astype(str)
    df['tags'] = df.get('tags', '').fillna('[]').astype(str) 

    df['feature_raw'] = df['eventName'] + '-' + df['subEventName']
    
    print("[INFO] Normalizando nomes de features (pode demorar)...")
    df['feature_norm'] = df['feature_raw'].progress_apply(normalize_name)

    # Golos (is_goal)
   # === Substituído por lógica robusta ===
    goal_mask = apply_robust_goal_logic(df)
    df['is_goal'] = goal_mask.astype(int)
    df['is_own_goal'] = 0
    if 'tags' in df.columns:
        df['is_own_goal'] = df['tags'].astype(str).str.contains("'id': 102").astype(int)
    
    # Cartão Amarelo (is_yellow_card) - tag '1702'
    df['is_yellow_card'] = df['tags'].str.contains("'id': 1702").astype(int)

    # Deduplicar eventos de gol por (matchId, teamId, playerId, total_seconds)
    if 'total_seconds' in df.columns:
        df = df.drop_duplicates(subset=['matchId', 'teamId', 'playerId', 'total_seconds'])

            
    return df

def create_scaffold_dataframe(df_events: pd.DataFrame) -> pd.DataFrame:
    """
    Cria um DataFrame "denso" com uma linha para cada jogador
    em cada intervalo de cada partida que jogou.
    """
    print(f"[INFO] [ETAPA 3/7] Criando scaffold denso de jogador-intervalo...")
    
    player_match_teams = df_events[['matchId', 'playerId', 'teamId']].drop_duplicates()
    player_match_teams = player_match_teams[player_match_teams['playerId'] != 0] 

    max_intervals_per_match = df_events.groupby('matchId')['intervalo'].max()
    
    scaffold_list = []
    for match_id, max_interval in tqdm(max_intervals_per_match.items(), desc="  - Construindo scaffold", unit="match"):
        players_in_match = player_match_teams[player_match_teams['matchId'] == match_id]
        if players_in_match.empty:
            continue
            
        intervals = np.arange(0, max_interval + 1)
        
        df_match_scaffold = pd.MultiIndex.from_product(
            [players_in_match['matchId'].unique(), players_in_match['playerId'].unique(), intervals],
            names=['matchId', 'playerId', 'intervalo']
        ).to_frame(index=False)
        
        df_match_scaffold = df_match_scaffold.merge(
            players_in_match[['playerId', 'teamId']].drop_duplicates(),
            on='playerId',
            how='left'
        )
        scaffold_list.append(df_match_scaffold)
    
    if not scaffold_list:
        print("ERRO: Nenhum scaffold pôde ser criado. Verifique os dados de entrada.", file=sys.stderr)
        sys.exit(1)
        
    df_scaffold = pd.concat(scaffold_list, ignore_index=True)
    df_scaffold = df_scaffold.dropna(subset=['teamId'])
    df_scaffold['teamId'] = df_scaffold['teamId'].astype(int)
    
    return df_scaffold.set_index(['matchId', 'playerId', 'teamId', 'intervalo'])


def aggregate_events_to_scaffold(df_scaffold: pd.DataFrame, df_events: pd.DataFrame) -> pd.DataFrame:
    """
    Agrega os eventos do DataFrame de eventos (esparso)
    para o DataFrame scaffold (denso).
    """
    print(f"[INFO] [ETAPA 4/7] Agregando eventos para o scaffold...")
    
    # 1. Contagem de Features
    print("  - (Agregação) 1/4: Contagem de features...")
    group_cols_features = ['matchId', 'playerId', 'teamId', 'intervalo', 'feature_norm']
    df_events_features = df_events.dropna(subset=['matchId', 'playerId', 'teamId', 'intervalo'])
    df_events_features['teamId'] = df_events_features['teamId'].astype(int)
    
    df_features_sparse = df_events_features.groupby(group_cols_features).size().unstack(fill_value=0)
    
    # 2. Contagem de Golos por jogador
    print("  - (Agregação) 2/4: Contagem de golos (por jogador)...")
    group_cols_events = ['matchId', 'playerId', 'teamId', 'intervalo']
    df_goals_sparse = df_events_features.groupby(group_cols_events)['is_goal'].sum()
    df_goals_sparse.name = 'gols_no_intervalo'
    
    # 3. Contagem de Cartões Amarelos
    print("  - (Agregação) 3/4: Contagem de cartões amarelos...")
    df_yellow_cards_sparse = df_events_features.groupby(group_cols_events)['is_yellow_card'].sum()
    df_yellow_cards_sparse.name = 'cartao_amarelo_evento' 
    
    # 4. Cálculo do Saldo de Golos
    print("  - (Agregação) 4/4: Cálculo do saldo de golos...")
    
    df_all_goals = df_events_features[
        (df_events_features['is_goal'] == 1) | (df_events_features['is_own_goal'] == 1)
    ][['matchId', 'teamId', 'intervalo', 'is_goal', 'is_own_goal']]
    
    gols_marcados_delta = df_all_goals[df_all_goals['is_goal'] == 1].groupby(['matchId', 'teamId', 'intervalo']).size()
    gols_sofridos_contra_delta = df_all_goals[df_all_goals['is_own_goal'] == 1].groupby(['matchId', 'teamId', 'intervalo']).size()
    
    df_goal_deltas = pd.DataFrame({
        'gols_marcados_delta': gols_marcados_delta,
        'gols_sofridos_contra_delta': gols_sofridos_contra_delta
    }).fillna(0)
    
    teams_in_match = df_events_features[['matchId', 'teamId']].drop_duplicates()
    
    df_goal_deltas = df_goal_deltas.reset_index()
    df_goal_deltas = df_goal_deltas.merge(
        teams_in_match.rename(columns={'teamId': 'opponentId'}),
        on='matchId'
    )
    df_goal_deltas = df_goal_deltas[df_goal_deltas['teamId'] != df_goal_deltas['opponentId']]
    
    gols_sofridos_adv_delta = df_goal_deltas.merge(
        gols_marcados_delta.rename('gols_sofridos_adv_delta'),
        left_on=['matchId', 'opponentId', 'intervalo'],
        right_index=True,
        how='left'
    )[['matchId', 'teamId', 'intervalo', 'gols_sofridos_adv_delta']].fillna(0)
    
    gols_sofridos_adv_delta = gols_sofridos_adv_delta.groupby(['matchId', 'teamId', 'intervalo']).sum()

    df_saldo_calc = df_goal_deltas.set_index(['matchId', 'teamId', 'intervalo'])
    df_saldo_calc = df_saldo_calc.join(gols_sofridos_adv_delta, how='outer').fillna(0)
    
    df_saldo_calc['gols_marcados_delta'] = df_saldo_calc.get('gols_marcados_delta', 0)
    df_saldo_calc['gols_sofridos_delta'] = df_saldo_calc.get('gols_sofridos_contra_delta', 0) + \
                                           df_saldo_calc.get('gols_sofridos_adv_delta', 0)
    
    df_saldo_final_deltas = df_saldo_calc[['gols_marcados_delta', 'gols_sofridos_delta']]
    
    # --- Junção Final no Scaffold ---
    print("[INFO] Juntando todos os dados agregados no scaffold...")
    
    df_full = df_scaffold.join(df_features_sparse, how='left')
    df_full = df_full.join(df_goals_sparse, how='left')
    df_full = df_full.join(df_yellow_cards_sparse, how='left')
    df_full = df_full.join(df_saldo_final_deltas, how='left')
    df_full = df_full.fillna(0)
    
    return df_full

# ================= NOVA ETAPA: CÁLCULO DE GRAFOS =================
# (FUNÇÃO SUBSTITUÍDA)
def compute_pass_graph_features(df_events: pd.DataFrame, df_full: pd.DataFrame) -> pd.DataFrame:
    print(f"[INFO] [ETAPA 5/8] Calculando métricas de grafos de passe (com receptor refinado)...")

    # Ordena para permitir busca sequencial correta
    # Assegura que playerId e total_seconds existam para a lógica
    df_sorted = df_events.sort_values(
        ["matchId","teamId","intervalo","total_seconds"]
    ).reset_index(drop=True)
    
    df_sorted['playerId'] = pd.to_numeric(df_sorted['playerId'], errors='coerce')
    df_sorted = df_sorted.dropna(subset=['playerId'])
    df_sorted['playerId'] = df_sorted['playerId'].astype(int)

    # Seleciona passes candidatos (evento 'Pass')
    mask_pass = df_sorted['eventName'].str.lower() == 'pass'
    passes = df_sorted[mask_pass].copy()

    receivers = []
    
    # Itera sobre os passes candidatos
    for idx, row in tqdm(passes.iterrows(), desc="  - Buscando receptores", total=len(passes), unit="pass"):
        match = row.matchId
        team = row.teamId
        player = row.playerId
        interval = row.intervalo
        t = row.total_seconds

        # Filtra eventos após o passe, no mesmo intervalo
        # Busca sequencial otimizada (usando loc[idx+1:])
        df_next_all = df_sorted.loc[idx+1:]
        
        df_next = df_next_all.loc[
            (df_next_all.matchId == match) &
            (df_next_all.teamId == team) &
            (df_next_all.intervalo == interval)
        ]

        # Remove eventos inválidos como disputas e tackles
        df_next = df_next[
            ~df_next['eventName'].str.lower().isin(['duel','interception','tackle'])
        ]

        # Agora pega o primeiro evento de outro jogador do mesmo time
        df_next = df_next[df_next.playerId != player]

        if len(df_next) > 0:
            receiver = int(df_next.iloc[0].playerId)
        else:
            receiver = None
        
        receivers.append(receiver)

    passes['receiver'] = receivers
    passes = passes.dropna(subset=['receiver'])
    passes['receiver'] = passes['receiver'].astype(int)

    graph_features = []
    # Agrupa os passes válidos (com receptor)
    grouped = passes.groupby(['matchId','teamId','intervalo'])

    for (match, team, interval), df_slice in tqdm(grouped, desc="  - Construindo grafos", unit="slice"):
        G = nx.DiGraph()
        for _, r in df_slice.iterrows():
            G.add_edge(r['playerId'], r['receiver'], weight=G.get_edge_data(r['playerId'], r['receiver'], {}).get('weight',0)+1)

        if not G.nodes:
            continue

        bc = nx.betweenness_centrality(G, weight='weight', normalized=True)
        cc = nx.closeness_centrality(G)

        try:
            ec = nx.eigenvector_centrality_numpy(G, weight='weight')
        except:
            ec = {n:0 for n in G.nodes}

        for n in G.nodes:
            graph_features.append({
                'matchId': match,
                'teamId': team,
                'intervalo': interval,
                'playerId': n,
                'pg_degree_out': G.out_degree(n, weight='weight'),
                'pg_degree_in': G.in_degree(n, weight='weight'),
                'pg_bc': bc.get(n,0),
                'pg_cc': cc.get(n,0),
                'pg_ec': ec.get(n,0),
            })

    if not graph_features:
        print("[WARN] Nenhuma feature de grafo pôde ser calculada (verifique eventos de passe).")
        cols_vazias = ['pg_degree_out','pg_degree_in','pg_bc','pg_cc','pg_ec']
        for col in cols_vazias:
            df_full[col] = 0.0
        return df_full

    df_graph = pd.DataFrame(graph_features)
    df_full_reset = df_full.reset_index()
    df_merged = df_full_reset.merge(df_graph, on=['matchId','teamId','playerId','intervalo'], how='left')
    graph_cols = ['pg_degree_out','pg_degree_in','pg_bc','pg_cc','pg_ec']
    df_merged[graph_cols] = df_merged[graph_cols].fillna(0)

    return df_merged.set_index(['matchId','playerId','teamId','intervalo'])

# ================= FUNÇÕES DE PESOS E TREINO =================

def load_weights_if_exists(weights_file_path: str) -> Dict[str,float]:
    if not os.path.exists(weights_file_path):
        print(f"[INFO] Arquivo de pesos não encontrado em {weights_file_path} (seguiremos sem).")
        return {}
    try:
        with open(weights_file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception as e:
        print(f"Falha ao ler {weights_file_path}: {e}", file=sys.stderr)
        return {}

    weights_norm = {}
    if isinstance(data, dict):
        weights_norm = { normalize_name(k): float(v) for k,v in data.items() }
    elif isinstance(data, list):
        for item in data:
            if isinstance(item, dict) and 'feature_name' in item and 'weight' in item:
                weights_norm[normalize_name(item['feature_name'])] = float(item['weight'])
                
    print(f"[INFO] Carregados {len(weights_norm)} pesos do arquivo '{weights_file_path}'.")
    return weights_norm

def fuzzy_map_weights_to_event_features(weights_norm: Dict[str,float], event_feature_norms: set, cutoff=0.70):
    eventcol_to_weight = {}
    unmapped = []
    
    for w_norm, w_value in tqdm(weights_norm.items(), desc="[ETAPA 6/8] Mapeando pesos", unit="weight"):
        if w_norm in event_feature_norms:
            eventcol_to_weight[w_norm] = w_value
            continue
            
        matches = difflib.get_close_matches(w_norm, list(event_feature_norms), n=1, cutoff=cutoff)
        if matches:
            eventcol_to_weight[matches[0]] = w_value
        else:
            unmapped.append(w_norm)
            
    num_mapped = len(eventcol_to_weight)
    print(f"[INFO] {num_mapped}/{len(weights_norm)} pesos mapeados para features.")
    if unmapped:
        print(f"[INFO] {len(unmapped)} pesos não mapeados. Exemplos: {unmapped[:10]}")
        
    return eventcol_to_weight

def apply_heuristic_weights(event_feature_norms: set) -> Dict[str, float]:
    print("[WARN] [ETAPA 6/8] Nenhum peso disponível — usando pesos padrões heurísticos.")
    heur = {
        'passsimplepass': 0.35, 'passsmartpass': 0.35, 'shotshot': 0.30,
        'duelwon': 0.20, 'duellost': -0.20, 'balllost-balllost': -0.25,
        'foulfoul': -0.15, 'possessionlost-possessionlost': -0.25,
        # Pesos heurísticos para grafos (exceto pg_ec)
        'pg_degree_out': 0.10, 'pg_degree_in': 0.05,
        'pg_bc': 0.20, 'pg_cc': 0.15
    }
    
    eventcol_to_weight = {}
    for h_norm, w in heur.items():
        if h_norm in event_feature_norms: # Checagem direta primeiro
            eventcol_to_weight[h_norm] = w
            continue
        matches = difflib.get_close_matches(h_norm, list(event_feature_norms), n=1, cutoff=0.6)
        if matches:
            eventcol_to_weight[matches[0]] = w
            
    print(f"[INFO] Heurística atribuiu {len(eventcol_to_weight)} pesos.")
    return eventcol_to_weight

def train_weights_via_regression(
    df_full: pd.DataFrame, 
    match_results_path: str
) -> Dict[str, float]:
    print(f"[INFO] [ETAPA 6/8] Tentando treinar pesos...")
    
    df_match_sum = df_full.reset_index().groupby(['matchId', 'playerId', 'teamId']).sum()
    df_match_sum = df_match_sum.drop(columns=['intervalo'], errors='ignore')

    if 'teamId' not in df_match_sum.index.names:
        print("[WARN] 'teamId' não encontrado. Não é possível treinar pesos.")
        return {}

    if not os.path.exists(match_results_path):
        print(f"[WARN] Arquivo {match_results_path} não encontrado.")
        return {}

    try:
        df_results = pd.read_csv(match_results_path)
        required = ['matchId', 'teamId', 'win']
        if any(c not in df_results.columns for c in required):
            print(f"[WARN] {match_results_path} precisa das colunas {required}.")
            return {}
    except Exception as e:
        print(f"[WARN] Falha ao ler {match_results_path}: {e}")
        return {}

    print("  - (Treino) Agregando features por time...")
    # Usar .mean() para features por time
    features_per_team = df_match_sum.reset_index().groupby(['matchId', 'teamId']).mean()
    
    # Garantir que os tipos de ID são compatíveis para o merge
    df_results['matchId'] = df_results['matchId'].astype(str)
    df_results['teamId'] = df_results['teamId'].astype(str)
    features_per_team = features_per_team.astype({'matchId': str, 'teamId': str})

    print("  - (Treino) Juntando features e resultados...")
    df_train = features_per_team.merge(
        df_results, 
        on=['matchId', 'teamId'], 
        how='inner'
    )
    
    if len(df_train) == 0:
        print("[WARN] Nenhum dado de treino sobreviveu ao merge.")
        return {}

    excluded_cols = [
        'matchId', 'playerId', 'teamId', 'win', 'minutes_played', 
        'gols_no_intervalo', 'cartao_amarelo_evento',
        'gols_marcados_delta', 'gols_sofridos_delta',
        'is_goal', 'is_own_goal', 'is_yellow_card',
        'pg_ec' # EXCLUÍDO: pg_ec é tratado separadamente pelo alpha_network
    ]
    feature_cols = [col for col in df_train.columns if col not in excluded_cols and col in df_full.columns]
    
    X = df_train[feature_cols].fillna(0)
    y = df_train['win']

    if len(X) == 0 or X.shape[1] == 0:
        print(f"[WARN] Dados de treino (X) estão vazios. Colunas usadas: {feature_cols}")
        return {}

    print("  - (Treino) Ajustando modelo de regressão...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    model = LogisticRegression(C=0.1, max_iter=1000, class_weight='balanced')
    model.fit(X_scaled, y)
    
    if not hasattr(model, 'coef_'):
        print("[WARN] Modelo treinado não tem coeficientes.")
        return {}
        
    weights = model.coef_[0]
    total_importance = np.sum(np.abs(weights))
    
    if total_importance == 0:
        print("[WARN] Importância total dos pesos é zero.")
        return {}
        
    normalized_weights = weights / total_importance
    
    trained_weights_norm = {
        feature_name: weight 
        for feature_name, weight in zip(feature_cols, normalized_weights)
    }
    
    print(f"[INFO] Treinamento concluído. {len(trained_weights_norm)} pesos aprendidos.")
    return trained_weights_norm

# ================= FUNÇÕES DE CÁLCULO DE SCORE =================

def compute_scores_and_features(
    df_full: pd.DataFrame, 
    eventcol_to_weight: Dict[str, float], 
    alpha_goal: float,
    alpha_network: float, # Novo parâmetro
    intervalo_seg: int 
) -> pd.DataFrame:
    """
    Calcula o playerank_fatia_raw (combinando score técnico e de rede)
    e as features cumulativas (MÉDIA CUMULATIVA da fatia_raw) e de estado.
    """
    print(f"[INFO] [ETAPA 7/8] Calculando scores e features cumulativas...")
    df = df_full.copy()
    
    # --- 1. Calcular score_tecnico_fatia (Score Técnico Linear) ---
    print("  - (Score) 1/5: Calculando score técnico (eventos + grafos)...")
    df['score_linear_events'] = 0.0
    feature_cols_in_df = set(df.columns)
    
    # Lista de features para o score linear (exclui pg_ec)
    linear_feature_weights = {
        col: weight for col, weight in eventcol_to_weight.items() 
        if col != 'pg_ec' and col in feature_cols_in_df
    }

    for col, weight in linear_feature_weights.items():
        df['score_linear_events'] += df[col].astype(float) * float(weight)

    # Score técnico combina eventos lineares + golos
    df['score_tecnico_fatia'] = (
        df['score_linear_events'] * (1.0 - alpha_goal) + 
        df['gols_no_intervalo'] * alpha_goal
    )
    
    # --- 2. Calcular score_rede_fatia (Centralidade de Rede) ---
    print("  - (Score) 2/5: Extraindo score de rede (pg_ec)...")
    # Usa pg_ec diretamente, conforme a fórmula
    df['score_rede_fatia'] = df.get('pg_ec', 0.0)

    # --- 3. Combinar scores para 'playerank_fatia_raw' ---
    print("  - (Score) 3/5: Combinando scores (alpha_network)...")
    df['playerank_fatia_raw'] = (
        df['score_tecnico_fatia'] * (1.0 - alpha_network) + 
        df['score_rede_fatia'] * alpha_network
    )
    
    # --- 4. Agrupar e Calcular Features Cumulativas ---
    print("  - (Score) 4/5: Agrupando e calculando features cumulativas...")
    
    df = df.sort_index(level=['matchId', 'playerId', 'teamId', 'intervalo'])
    grouped_player = df.groupby(level=['matchId', 'playerId', 'teamId'])

    # MÉTODO ALTERADO: Usa a MÉDIA CUMULATIVA do 'playerank_fatia_raw'
    print("    -> Calculando Score Cumulativo por 'Média de Fatia' (cumsum(fatia_raw) / N)...")
    
    player_cum_score = grouped_player['playerank_fatia_raw'].cumsum()
    player_cum_count = grouped_player.cumcount().add(1) # +1 para evitar divisão por 0
    
    # (usar .values para evitar problemas de alinhamento de índice)
    df['playerank_acumulativo_media'] = (player_cum_score / player_cum_count).values
    
    # cartao_amarelo (estado persistente)
    df['cartao_amarelo'] = grouped_player['cartao_amarelo_evento'].expanding().max().values
    
    # saldo_gols (estado persistente)
    gols_marcados_acum = grouped_player['gols_marcados_delta'].cumsum()
    gols_sofridos_acum = grouped_player['gols_sofridos_delta'].cumsum()
    df['saldo_gols'] = (gols_marcados_acum - gols_sofridos_acum).values
    
    # --- 5. Calcular minutes_played (baseado no último evento) ---
    print("  - (Score) 5/5: Calculando 'minutes_played' (estimado)...")
    
    # Usar apenas features de eventos (não de grafo) para estimar tempo
    event_feature_cols = [
        col for col in linear_feature_weights.keys() 
        if not col.startswith('pg_')
    ]
    # Se não houver, usar todas as features lineares
    if not event_feature_cols:
        event_feature_cols = list(linear_feature_weights.keys())
        
    # Adicionar gols/cartões para garantir que capturamos atividade
    event_feature_cols.extend(['gols_no_intervalo', 'cartao_amarelo_evento'])
    event_feature_cols = list(set(event_feature_cols).intersection(df.columns))


    # Encontra o último intervalo em que o jogador teve uma AÇÃO
    df_reset = df.reset_index()
    
    if not event_feature_cols:
         print("[WARN] Nenhuma coluna de evento encontrada para estimar 'minutes_played'. Será 0.")
         df_reset['max_interval'] = np.nan
    else:
        player_max_interval = df_reset.loc[
            df_reset[event_feature_cols].sum(axis=1) != 0
        ].groupby(['matchId', 'playerId'])['intervalo'].max()
        player_max_interval.name = 'max_interval'
        df_reset = df_reset.merge(player_max_interval, on=['matchId', 'playerId'], how='left')
    
    df_reset['minutes_played'] = (df_reset['max_interval'] + 1) * (intervalo_seg / 60.0)
    df_reset['minutes_played'] = df_reset['minutes_played'].fillna(0)
    
    return df_reset.set_index(['matchId', 'playerId', 'teamId', 'intervalo'])


# ==================================================================
# APRIMORAMENTO (Normalização por Rank/Partida)
# ==================================================================
def normalize_ratings_per_match(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aplica a normalização por PERCENTIL (RANK) DENTRO DE CADA PARTIDA.
    """
    print(f"[INFO] [ETAPA 8/8] Normalizando ratings (Rank por Partida)...")
    
    # Percentil provisório, por fatia e partida. A normalização role-aware final
    # ocorre em limpezafinal.py depois da junção das posições e da limpeza.
    print("  - (Normalize) Calculando playerank_fatia_percentil provisório...")
    df['playerank_fatia_percentil'] = (
        df.groupby(['matchId', 'intervalo'])['playerank_fatia_raw']
          .transform(lambda x: x.rank(pct=True) if len(x) > 1
                     else pd.Series(0.5, index=x.index))
    )

    # Mesmo no arquivo intermediário, P_cum nunca é rank da média bruta.
    print("  - (Normalize) Calculando média dos percentis de fatia...")
    df = df.sort_index(level=['matchId', 'playerId', 'teamId', 'intervalo'])
    df['playerank_acumulativo_media_percentil'] = (
        df.groupby(level=['matchId', 'playerId'])['playerank_fatia_percentil']
          .transform(lambda x: x.expanding().mean())
    )
    
    print(f"  - (Normalize) Normalização por rank concluída.")
    
    # Lida com NaNs que o rank(pct=True) pode gerar se todos os valores
    # no grupo forem idênticos (ex: todos 0 no intervalo 0)
    df['playerank_acumulativo_media_percentil'] = df['playerank_acumulativo_media_percentil'].fillna(0.5) 
    df['playerank_fatia_percentil'] = df['playerank_fatia_percentil'].fillna(0.5) 

    return df

# ==================================================================


def aggregate_per_match(df_full: pd.DataFrame) -> pd.DataFrame:
    """Agrega os ratings de intervalo para um rating médio por partida."""
    print(f"[INFO] Agregando ratings por partida...")
    
    # Pega a última linha de cada jogador (que contém o valor final)
    df_final_state = df_full.reset_index().groupby(['matchId', 'playerId', 'teamId']).last()
    
    # Pega a média do desempenho por fatia (agora usamos o percentil da fatia)
    df_mean_performance = df_full.groupby(['matchId', 'playerId', 'teamId'])[[
        'playerank_fatia_raw', 'playerank_fatia_percentil',
        'score_tecnico_fatia', 'score_rede_fatia' # Adiciona para análise
    ]].mean()
    
    # Combina
    df_agg = df_final_state.join(df_mean_performance, rsuffix='_mean')
    
    df_agg = df_agg.reset_index()
    
    if 'minutes_played' in df_agg.columns:
        df_agg['Tempo_Total_min'] = df_agg['minutes_played'].round(1)
        
    return df_agg

# ================= FUNÇÃO PRINCIPAL =================

def main(args):
    print(f"=== PlayerRank Full Pipeline (Aprimorado v11 - Receptor Refinado) ===")
    print(f"Fatia de Tempo: {args.intervalo_seg}s ({args.intervalo_seg/60} min)")
    print(f"Alpha Goal: {args.alpha_goal}, Alpha Network: {args.alpha_network}, Treino: {args.use_regression}")

    # 1) Carregar eventos CSV
    df_events = load_event_csvs(args.data_folder)

    # 2) Preprocessar eventos (tempo, fatias, features, cartões)
    df_events = preprocess_events(df_events, args.intervalo_seg)

    # 3) Criar DataFrame "denso" (scaffold)
    df_scaffold = create_scaffold_dataframe(df_events)

    # 4) Agregar eventos (esparsos) no scaffold (denso)
    df_full = aggregate_events_to_scaffold(df_scaffold, df_events)
    
    # 5) (NOVO) Calcular features de grafo e juntar ao df_full
    df_full = compute_pass_graph_features(df_events, df_full)

    # 6) Carregar ou Treinar Pesos
    eventcol_to_weight = {}
    
    excluded_cols = [
        'gols_no_intervalo', 'cartao_amarelo_evento',
        'gols_marcados_delta', 'gols_sofridos_delta'
    ]
    # Agora inclui 'pg_ec', 'pg_bc' etc.
    event_feature_norms = set(df_full.columns) - set(excluded_cols)

    if args.use_regression:
        trained_weights = train_weights_via_regression(df_full, args.match_results_file)
        if trained_weights:
            eventcol_to_weight = fuzzy_map_weights_to_event_features(
                trained_weights, event_feature_norms, cutoff=0.8
            )
            
    if not eventcol_to_weight and args.weights_file:
        weights_norm = load_weights_if_exists(args.weights_file)
        if weights_norm:
            eventcol_to_weight = fuzzy_map_weights_to_event_features(
                weights_norm, event_feature_norms, cutoff=0.68
            )

    if not eventcol_to_weight:
        eventcol_to_weight = apply_heuristic_weights(event_feature_norms)

    if not eventcol_to_weight:
        print("[ERRO] Nenhum peso foi carregado, treinado ou aplicado. Encerrando.", file=sys.stderr)
        sys.exit(1)
        
    # (Opcional) Adicionar peso para pg_ec se não for treinado/carregado
    if 'pg_ec' not in eventcol_to_weight:
        # Se pg_ec for usado no alpha_network, não precisa de peso aqui
        pass 
        

    # 7) Calcular Scores e Features Cumulativas (agora com alpha_network)
    df_scores = compute_scores_and_features(
        df_full, 
        eventcol_to_weight, 
        args.alpha_goal,
        args.alpha_network, # Novo argumento
        args.intervalo_seg
    )

    # 8) Normalizar scores (Rank por Partida)
    df_scores = normalize_ratings_per_match(df_scores)

    # 9) Salvar dataset de intervalos
    print(f"[INFO] Salvando dataset de intervalos...")
    df_out = df_scores.reset_index()
    intervalo_min = args.intervalo_seg / 60.0
    df_out['Tempo_Partida'] = (df_out['intervalo'] * intervalo_min).astype(str) + f" min"
    
    out_cols_interval = [
        'matchId', 'playerId', 'teamId', 'Tempo_Partida', 'minutes_played',
        'playerank_fatia_raw', # Score bruto (combinado) da fatia de 5min
        'playerank_acumulativo_media', # Score cumulativo (média 0->t)
        'playerank_fatia_percentil', # NOVO (Rank da Fatia)
        'playerank_acumulativo_media_percentil', # Média cumulativa dos percentis por fatia
        'cartao_amarelo', 'saldo_gols', # Estado
        'score_tecnico_fatia', 'score_rede_fatia', # Componentes do score
        'pg_ec', 'pg_bc' # Exemplo de métricas de grafo
    ]
    out_cols_interval = [c for c in out_cols_interval if c in df_out.columns]
    
    df_out[out_cols_interval].to_csv(args.output_intervals, index=False)
    print(f"[OK] Dataset de intervalos salvo em '{args.output_intervals}' ({len(df_out)} linhas).")

    # 10) Salvar dataset agregado por partida
    print(f"[INFO] Salvando dataset por partida...")
    df_per_match = aggregate_per_match(df_scores)
    
    out_cols_match = [
        'matchId', 'playerId', 'teamId', 'Tempo_Total_min',
        'playerank_fatia_percentil_mean', # Média do rank da fatia
        'playerank_acumulativo_media_percentil', # Média cumulativa final dos percentis
        'cartao_amarelo', 'saldo_gols', # Estado final
        'score_tecnico_fatia_mean', 'score_rede_fatia_mean' # Componentes médios
    ]
    out_cols_match = [c for c in out_cols_match if c in df_per_match.columns]
    
    df_per_match[out_cols_match].to_csv(args.output_per_match, index=False)
    print(f"[OK] Dataset por partida salvo em '{args.output_per_match}' ({len(df_per_match)} linhas).")

    print("\n" + "="*20 + " FIM " + "="*20)
    print("\nAmostra (intervals):")
    print(df_out[out_cols_interval].head(10).to_string(index=False))

# ================= PONTO DE SCRIPT =================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Calcula PlayerRank por fatias de 5min com média cumulativa e rank por partida.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument('--data-folder', type=str, default="data/",
                        help="Pasta onde os CSVs de eventos estão.")
    
    parser.add_argument('--weights-file', type=str, 
                        default=os.path.join("data", "features_weigths.json"),
                        help="Caminho para o JSON de pesos (opcional).")
    
    parser.add_argument('--output-intervals', type=str, default="dataset_playerank_intervals.csv",
                        help="Arquivo de saída para os dados de intervalo.")
    parser.add_argument('--output-per-match', type=str, default="dataset_playerank_per_match.csv",
                        help="Arquivo de saída para os dados agregados por partida.")
    
    # AJUSTE: O padrão agora é 300s (5 min) conforme solicitado
    parser.add_argument('--intervalo-seg', type=int, default=300,
                        help="Tamanho da fatia de tempo (bloco) em segundos (padrão: 300s = 5min).")
    
    parser.add_argument('--alpha-goal', type=float, default=0.2,
                        help="Importância do golo no score TÉCNICO (0.0 a 1.0; padrão: 0.2).")
    
    # NOVO ARGUMENTO
    parser.add_argument('--alpha-network', type=float, default=0.25,
                        help="Importância da centralidade de rede (pg_ec) no score FINAL (0.0 a 1.0; padrão: 0.25).")
    
    parser.add_argument('--use-regression', action='store_true',
                        help="Tentar treinar pesos via regressão (requer --match-results-file).")
    parser.add_argument('--match-results-file', type=str, default=os.path.join("data", "match_results.csv"),
                        help="Caminho para CSV com resultados (matchId, teamId, win).")
    
    cli_args = parser.parse_args()
    
    main(cli_args)