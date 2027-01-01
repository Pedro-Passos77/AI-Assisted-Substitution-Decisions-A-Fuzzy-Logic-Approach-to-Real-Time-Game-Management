#!/usr/bin/env python3
# Player performance and pass networks in five-minute intervals.
# This implementation infers the pass recipient from subsequent events.

# The auxiliary pipeline tracks a running mean of window contributions.
# It ranks players within a match before the replay applies role-specific ranks.
# Dependencies are listed in the repository requirements file.

# The base time unit for aggregation is one five-minute window.
# Each window spans 300 seconds.

# Pass networks
# Weighted PageRank (pg_pagerank) supplies the network component.
# Degree, betweenness and closeness can also contribute to the linear component.
# The final contribution combines the technical and network components.
# Infer the receiver from subsequent actions by the same team.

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
import networkx as nx # Directed pass graphs and centrality measures.

try:
    from tqdm.auto import tqdm
    tqdm.pandas(desc="Processing rows")
except ImportError:
    print("The tqdm package is missing. Progress bars are disabled.", file=sys.stderr)
    print("Install it with pip install tqdm.", file=sys.stderr)
    
    def tqdm(iterable, *args, **kwargs):
        return iterable
    
    class TqdmPandas:
        def pandas(self, *args, **kwargs):
            pass
    tqdm = TqdmPandas()

# Event processing

# Detect goals using event tags and text.

def apply_robust_goal_logic(df_events: pd.DataFrame) -> pd.Series:
    if 'eventName' not in df_events.columns:
        raise KeyError("The event table requires an eventName column.")

    shot_mask = df_events.subEventName.isin(['Shot','Free kick shot','Penalty'])
    df_shots = df_events[shot_mask].copy()
    if df_shots.empty:
        return pd.Series(False, index=df_events.index)

    df_shots['is_goal_temp'] = 0

    # Read scoring and own-goal tags.
    if 'tags' in df_shots.columns:
        goal_tag_mask = df_shots['tags'].astype(str).str.contains(r"id['\"]?\s*:\s*101", regex=True)
        own_goal_mask  = df_shots['tags'].astype(str).str.contains(r"id['\"]?\s*:\s*102", regex=True)
        df_shots.loc[goal_tag_mask, 'is_goal_temp'] = 1

    # Use the event description when tags are unavailable.
    goal_indicators = ['goal','golo']
    for col in ['subEventName','outcome','result']:
        if col in df_shots.columns:
            df_shots.loc[
                df_shots[col].astype(str).str.lower().str.contains('|'.join(goal_indicators), na=False),
                'is_goal_temp'
            ] = 1

    # Exclude own goals from the scorer's tally.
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
        print(f"ERROR: No CSV files found in '{folder}'.", file=sys.stderr)
        sys.exit(1)
    
    dfs = []
    print(f"[INFO] Found {len(files)} CSV files.")
    
    for f in tqdm(files, desc="[1/8] Reading event files", unit="file"):
        try:
            df = pd.read_csv(f, low_memory=False)
            df['_source_file'] = os.path.basename(f)
            dfs.append(df)
        except Exception as e:
            print(f"Could not read {f}: {e}", file=sys.stderr)
            
    if not dfs:
        print("ERROR: No readable event files.", file=sys.stderr)
        sys.exit(1)
    
    print("[INFO] Combining the event tables.")
    df_all = pd.concat(dfs, ignore_index=True)
    print(f"[INFO] Loaded {len(df_all)} events from {len(files)} files.")
    return df_all

def completed_passes(events):
    """Only tagged completions earn credit. An explicit error takes precedence."""
    tags = events['tags'].astype(str)
    return (events['eventName'].str.lower().eq('pass')
            & tags.str.contains(r'\b1801\b') & ~tags.str.contains(r'\b1802\b'))


def weighted_pagerank(graph):
    """Solve the damped pass transition system on a single team window."""
    nodes = sorted(graph)
    n = len(nodes)
    if not n:
        return {}
    adjacency = nx.to_numpy_array(graph, nodelist=nodes, weight="weight", dtype=float)
    if not np.isfinite(adjacency).all() or (adjacency < 0).any():
        raise ValueError("Pass weights must be finite and nonnegative")
    totals = adjacency.sum(axis=1, keepdims=True)
    transition = np.divide(adjacency, totals, where=totals > 0,
                           out=np.full_like(adjacency, 1 / n))
    damping = 0.85
    restart = np.full(n, (1 - damping) / n)
    shares = np.linalg.solve(np.eye(n) - damping * transition.T, restart)
    if not np.isfinite(shares).all() or (shares < 0).any():
        raise ArithmeticError("Invalid PageRank probabilities")
    if abs(shares.sum() - 1) > 1e-12:
        raise ArithmeticError("PageRank mass differs from one")
    shares /= shares.sum()
    residual = shares - (restart + damping * transition.T @ shares)
    if np.max(np.abs(residual)) > 1e-12:
        raise ArithmeticError("PageRank fixed-point check failed")
    return dict(zip(nodes, shares))


WINDOW = ['matchId', 'teamId', 'intervalo']


def scaled_network(technical, shares):
    """Sum signed technical scores within each team window, then floor the total at zero."""
    if not technical.index.equals(shares.index):
        raise ValueError("Technical scores and PageRank must refer to the same players")
    if not np.isfinite(technical).all() or not np.isfinite(shares).all() or (shares < 0).any():
        raise ValueError("Invalid technical score or PageRank")
    mass = shares.groupby(level=WINDOW).transform('sum')
    if not np.allclose(mass, 1, rtol=0, atol=1e-12):
        raise ArithmeticError("PageRank must sum to one in each team window")
    team_total = technical.groupby(level=WINDOW).transform('sum').clip(lower=0)
    allocated = shares * team_total
    if not np.isfinite(allocated).all():
        raise ArithmeticError("Invalid network allocation")
    return allocated


def preprocess_events(df: pd.DataFrame, intervalo_seg: int) -> pd.DataFrame:
    """Normalize event labels, time windows, goals and cards."""


    print(f"[INFO] [2/8] Preparing timestamps, features and card flags.")
    
    required_cols = ['eventSec', 'matchPeriod']
    if not all(col in df.columns for col in required_cols):
        print(f"ERROR: Missing columns: {required_cols}.", file=sys.stderr)
        sys.exit(1)

    df['eventSec'] = pd.to_numeric(df['eventSec'], errors='coerce')
    df = df.dropna(subset=['eventSec', 'matchPeriod']).copy()
    
    df = df.loc[df.matchPeriod.ne('P')].copy()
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
    # Assign events at time zero to the first interval.
    df['intervalo'] = (df['total_seconds'] // intervalo_seg).astype(int)
    
    df['eventName'] = df.get('eventName','').fillna('').astype(str)
    df['subEventName'] = df.get('subEventName','').fillna('').astype(str)
    df['tags'] = df.get('tags', '').fillna('[]').astype(str) 

    df['feature_raw'] = df['eventName'] + '-' + df['subEventName']
    
    print("[INFO] Normalizing feature names.")
    df['feature_norm'] = df['feature_raw'].progress_apply(normalize_name)
    # Retain the action for chronology, but exclude it from the linear weights.
    rejected = df['eventName'].str.lower().eq('pass') & ~completed_passes(df)
    df.loc[rejected, 'feature_norm'] = 'uncredited_pass'

    # Identify credited goals.
   # Check tags before using the text description.
    goal_mask = apply_robust_goal_logic(df)
    df['is_goal'] = goal_mask.astype(int)
    df['is_own_goal'] = 0
    if 'tags' in df.columns:
        df['is_own_goal'] = df['tags'].astype(str).str.contains("'id': 102").astype(int)
    
    # Tag 1702 indicates a yellow card.
    df['is_yellow_card'] = df['tags'].str.contains("'id': 1702").astype(int)

    return df

def create_scaffold_dataframe(df_events: pd.DataFrame) -> pd.DataFrame:
    """Create one row for each player and window in each eligible match."""


    print(f"[INFO] [3/8] Building the player-window grid.")
    
    player_match_teams = df_events[['matchId', 'playerId', 'teamId']].drop_duplicates()
    player_match_teams = player_match_teams[player_match_teams['playerId'] != 0] 

    max_intervals_per_match = df_events.groupby('matchId')['intervalo'].max()
    
    scaffold_list = []
    for match_id, max_interval in tqdm(max_intervals_per_match.items(), desc="  - Building the grid", unit="match"):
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
        print("ERROR: Could not construct the player-window grid. Check the input files.", file=sys.stderr)
        sys.exit(1)
        
    df_scaffold = pd.concat(scaffold_list, ignore_index=True)
    df_scaffold = df_scaffold.dropna(subset=['teamId'])
    df_scaffold['teamId'] = df_scaffold['teamId'].astype(int)
    
    return df_scaffold.set_index(['matchId', 'playerId', 'teamId', 'intervalo'])


def aggregate_events_to_scaffold(df_scaffold: pd.DataFrame, df_events: pd.DataFrame) -> pd.DataFrame:
    """Join sparse event counts to the complete player-window grid."""


    print(f"[INFO] [4/8] Assigning events to player windows.")
    
    # Count actions by type.
    print("  - Counting events by type.")
    group_cols_features = ['matchId', 'playerId', 'teamId', 'intervalo', 'feature_norm']
    df_events_features = df_events.dropna(subset=['matchId', 'playerId', 'teamId', 'intervalo'])
    df_events_features['teamId'] = df_events_features['teamId'].astype(int)
    
    df_features_sparse = df_events_features.groupby(group_cols_features).size().unstack(fill_value=0)
    
    # Count goals by player.
    print("  - Counting goals by player.")
    group_cols_events = ['matchId', 'playerId', 'teamId', 'intervalo']
    df_goals_sparse = df_events_features.groupby(group_cols_events)['is_goal'].sum()
    df_goals_sparse.name = 'gols_no_intervalo'
    
    # Count yellow cards.
    print("  - Counting yellow cards.")
    df_yellow_cards_sparse = df_events_features.groupby(group_cols_events)['is_yellow_card'].sum()
    df_yellow_cards_sparse.name = 'cartao_amarelo_evento' 
    
    # Calculate the goal difference.
    print("  - Calculating goal difference.")
    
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
    
    # Join the aggregated observations to the complete player-window grid.
    print("[INFO] Adding the aggregated features to the player windows.")
    
    df_full = df_scaffold.join(df_features_sparse, how='left')
    df_full = df_full.join(df_goals_sparse, how='left')
    df_full = df_full.join(df_yellow_cards_sparse, how='left')
    df_full = df_full.join(df_saldo_final_deltas, how='left')
    df_full = df_full.fillna(0)
    
    return df_full

# Pass network features
# Infer recipients within each completed block.
def compute_pass_graph_features(df_events: pd.DataFrame, df_full: pd.DataFrame) -> pd.DataFrame:
    print(f"[INFO] [5/8] Inferring recipients and computing pass network metrics.")

    # Sort events before looking for the next eligible teammate.
    # Check the identifiers and timestamps used in the receiver search.
    df_sorted = df_events.sort_values(
        ["matchId","teamId","intervalo","total_seconds"], kind="stable"
    ).reset_index(drop=True)
    
    df_sorted['playerId'] = pd.to_numeric(df_sorted['playerId'], errors='coerce')
    df_sorted = df_sorted.loc[df_sorted.playerId.gt(0)]
    df_sorted['playerId'] = df_sorted['playerId'].astype(int)

    # Consider passes as candidate edges.
    mask_pass = completed_passes(df_sorted)
    passes = df_sorted[mask_pass].copy()

    # Search backward to find the next event by a different teammate.
    # Retain the next two distinct players per team and window to skip the passer.
    receivers = {}
    for _, block in df_sorted.groupby(['matchId','teamId','intervalo'], sort=False):
        first = second = None
        for row in reversed(list(block.itertuples())):
            kind = str(row.eventName).lower()
            if kind == 'pass':
                receivers[row.Index] = first if first != row.playerId else second
            if kind not in ('duel', 'interception', 'tackle') and first != row.playerId:
                first, second = row.playerId, first
    passes['receiver'] = passes.index.map(receivers)
    passes = passes.dropna(subset=['receiver'])
    passes['receiver'] = passes['receiver'].astype(int)

    graph_features = []
    # Group passes for which a recipient could be inferred.
    grouped = passes.groupby(['matchId','teamId','intervalo'])

    for (match, team, interval), df_slice in tqdm(grouped, desc="  - Building pass networks", unit="slice"):
        G = nx.DiGraph()
        for _, r in df_slice.iterrows():
            G.add_edge(r['playerId'], r['receiver'], weight=G.get_edge_data(r['playerId'], r['receiver'], {}).get('weight',0)+1)

        if not G.nodes:
            continue

        for _, _, edge in G.edges(data=True):
            edge['distance'] = 1 / edge['weight']
        bc = nx.betweenness_centrality(G, weight='distance', normalized=True)
        cc = nx.closeness_centrality(G, distance='distance')

        shares = weighted_pagerank(G)

        for n in G.nodes:
            graph_features.append({
                'matchId': match,
                'teamId': team,
                'intervalo': interval,
                'playerId': n,
                'pg_degree_out': G.out_degree(n, weight='weight') / len(df_slice),
                'pg_degree_in': G.in_degree(n, weight='weight') / len(df_slice),
                'pg_bc': bc.get(n,0),
                'pg_cc': cc.get(n,0),
                'pg_pagerank': shares[n],
            })

    graph_cols = ['pg_degree_out', 'pg_degree_in', 'pg_bc', 'pg_cc', 'pg_pagerank']
    result = df_full.copy()
    if graph_features:
        features = pd.DataFrame(graph_features).set_index(result.index.names)
        result = result.join(features, how='left', validate='one_to_one')
    else:
        result[graph_cols] = 0.0
    result[graph_cols] = result[graph_cols].fillna(0.0)
    # With no inferred edge, the directed graph contains only dangling nodes.
    # Uniform redistribution is then the exact PageRank on observed players.
    ranks = result['pg_pagerank'].groupby(level=WINDOW)
    no_edges = ranks.transform('sum').eq(0)
    result.loc[no_edges, 'pg_pagerank'] = 1 / ranks.transform('size')[no_edges]
    return result


def load_weights_if_exists(weights_file_path: str) -> Dict[str,float]:
    if not os.path.exists(weights_file_path):
        print(f"[INFO] No weights at {weights_file_path}. Continuing without a weights file.")
        return {}
    try:
        with open(weights_file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception as e:
        print(f"Could not read {weights_file_path}: {e}", file=sys.stderr)
        return {}

    weights_norm = {}
    if isinstance(data, dict):
        weights_norm = { normalize_name(k): float(v) for k,v in data.items() }
    elif isinstance(data, list):
        for item in data:
            if isinstance(item, dict) and 'feature_name' in item and 'weight' in item:
                weights_norm[normalize_name(item['feature_name'])] = float(item['weight'])
                
    print(f"[INFO] Loaded {len(weights_norm)} weights from '{weights_file_path}'.")
    return weights_norm

def fuzzy_map_weights_to_event_features(weights_norm: Dict[str,float], event_feature_norms: set, cutoff=0.70):
    eventcol_to_weight = {}
    unmapped = []
    
    for w_norm, w_value in tqdm(weights_norm.items(), desc="[6/8] Matching weights to features", unit="weight"):
        if w_norm in event_feature_norms:
            eventcol_to_weight[w_norm] = w_value
            continue
            
        matches = difflib.get_close_matches(w_norm, list(event_feature_norms), n=1, cutoff=cutoff)
        if matches:
            eventcol_to_weight[matches[0]] = w_value
        else:
            unmapped.append(w_norm)
            
    num_mapped = len(eventcol_to_weight)
    print(f"[INFO] Matched {num_mapped} of {len(weights_norm)} weights to features.")
    if unmapped:
        print(f"[INFO] Unmatched weights: {len(unmapped)}. Examples: {unmapped[:10]}")
        
    return eventcol_to_weight

def apply_heuristic_weights(event_feature_norms: set) -> Dict[str, float]:
    print("[WARN] [6/8] Using heuristic weights because no fitted weights are available.")
    heur = {
        'passsimplepass': 0.35, 'passsmartpass': 0.35, 'shotshot': 0.30,
        'duelwon': 0.20, 'duellost': -0.20, 'balllost-balllost': -0.25,
        'foulfoul': -0.15, 'possessionlost-possessionlost': -0.25,
        # Assign graph weights separately from PageRank.
        'pg_degree_out': 0.10, 'pg_degree_in': 0.05,
        'pg_bc': 0.20, 'pg_cc': 0.15
    }
    
    eventcol_to_weight = {}
    for h_norm, w in heur.items():
        if h_norm in event_feature_norms: # Try the exact feature name before approximate matching.
            eventcol_to_weight[h_norm] = w
            continue
        matches = difflib.get_close_matches(h_norm, list(event_feature_norms), n=1, cutoff=0.6)
        if matches:
            eventcol_to_weight[matches[0]] = w
            
    print(f"[INFO] Assigned {len(eventcol_to_weight)} heuristic weights.")
    return eventcol_to_weight

def train_weights_via_regression(
    df_full: pd.DataFrame, 
    match_results_path: str
) -> Dict[str, float]:
    print(f"[INFO] [6/8] Estimating feature weights.")
    
    df_match_sum = df_full.reset_index().groupby(['matchId', 'playerId', 'teamId']).sum()
    df_match_sum = df_match_sum.drop(columns=['intervalo'], errors='ignore')

    if 'teamId' not in df_match_sum.index.names:
        print("[WARN] Cannot estimate weights without teamId.")
        return {}

    if not os.path.exists(match_results_path):
        print(f"[WARN] File not found: {match_results_path}.")
        return {}

    try:
        df_results = pd.read_csv(match_results_path)
        required = ['matchId', 'teamId', 'win']
        if any(c not in df_results.columns for c in required):
            print(f"[WARN] Required columns for {match_results_path}: {required}.")
            return {}
    except Exception as e:
        print(f"[WARN] Cannot read {match_results_path}: {e}")
        return {}

    print("  - Aggregating features by team.")
    # Average the player features by team.
    features_per_team = df_match_sum.reset_index().groupby(['matchId', 'teamId']).mean()
    
    # Match identifier types before joining the tables.
    df_results['matchId'] = df_results['matchId'].astype(str)
    df_results['teamId'] = df_results['teamId'].astype(str)
    features_per_team = features_per_team.astype({'matchId': str, 'teamId': str})

    print("  - Joining team features with results.")
    df_train = features_per_team.merge(
        df_results, 
        on=['matchId', 'teamId'], 
        how='inner'
    )
    
    if len(df_train) == 0:
        print("[WARN] No training observations matched the results.")
        return {}

    excluded_cols = [
        'matchId', 'playerId', 'teamId', 'win', 'minutes_played', 
        'gols_no_intervalo', 'cartao_amarelo_evento',
        'gols_marcados_delta', 'gols_sofridos_delta',
        'is_goal', 'is_own_goal', 'is_yellow_card',
        'pg_pagerank' # The network term already includes PageRank.
    ]
    feature_cols = [col for col in df_train.columns if col not in excluded_cols and col in df_full.columns]
    
    X = df_train[feature_cols].fillna(0)
    y = df_train['win']

    if len(X) == 0 or X.shape[1] == 0:
        print(f"[WARN] Empty training matrix. Selected columns: {feature_cols}")
        return {}

    print("  - Fitting the regression model.")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    model = LogisticRegression(C=0.1, max_iter=1000, class_weight='balanced')
    model.fit(X_scaled, y)
    
    if not hasattr(model, 'coef_'):
        print("[WARN] The fitted model has no coefficients.")
        return {}
        
    weights = model.coef_[0]
    total_importance = np.sum(np.abs(weights))
    
    if total_importance == 0:
        print("[WARN] The feature weights sum to zero.")
        return {}
        
    normalized_weights = weights / total_importance
    
    trained_weights_norm = {
        feature_name: weight 
        for feature_name, weight in zip(feature_cols, normalized_weights)
    }
    
    print(f"[INFO] Training complete. Estimated {len(trained_weights_norm)} weights.")
    return trained_weights_norm

# Player contributions

def compute_scores_and_features(
    df_full: pd.DataFrame, 
    eventcol_to_weight: Dict[str, float], 
    alpha_goal: float,
    alpha_network: float, # Weight assigned to the network score.
    intervalo_seg: int 
) -> pd.DataFrame:
    """Combine technical and network contributions and track running means."""


    print(f"[INFO] [7/8] Calculating contributions and their running means.")
    df = df_full.copy()
    
    # Calculate the linear technical contribution in this window.
    print("  - Combining technical events and graph features.")
    df['score_linear_events'] = 0.0
    feature_cols_in_df = set(df.columns)
    
    # Exclude PageRank from the linear term.
    linear_feature_weights = {
        col: weight for col, weight in eventcol_to_weight.items() 
        if col != 'pg_pagerank' and col in feature_cols_in_df
    }

    for col, weight in linear_feature_weights.items():
        df['score_linear_events'] += df[col].astype(float) * float(weight)

    # Combine event weights with the goal contribution for this window.
    df['score_tecnico_fatia'] = (
        df['score_linear_events'] * (1.0 - alpha_goal) + 
        df['gols_no_intervalo'] * alpha_goal
    )
    
    df['score_rede_fatia'] = scaled_network(df['score_tecnico_fatia'], df['pg_pagerank'])

    # Blend the two contributions before constructing the history.
    print("  - Combining the two components.")
    df['playerank_fatia_raw'] = (
        df['score_tecnico_fatia'] * (1.0 - alpha_network) + 
        df['score_rede_fatia'] * alpha_network
    )
    
    # Order observations and update the player's running totals.
    print("  - Updating player histories.")
    
    df = df.sort_index(level=['matchId', 'playerId', 'teamId', 'intervalo'])
    grouped_player = df.groupby(level=['matchId', 'playerId', 'teamId'])

    # Average the raw contributions observed since entry.
    print("  - Computing the running mean of window contributions.")
    
    player_cum_score = grouped_player['playerank_fatia_raw'].cumsum()
    player_cum_count = grouped_player.cumcount().add(1) # Count the current observation before dividing.
    
    # Assign by position to preserve the current row order.
    df['playerank_acumulativo_media'] = (player_cum_score / player_cum_count).values
    
    # Carry the yellow card forward.
    df['cartao_amarelo'] = grouped_player['cartao_amarelo_evento'].expanding().max().values
    
    # Retain the cumulative goal difference.
    gols_marcados_acum = grouped_player['gols_marcados_delta'].cumsum()
    gols_sofridos_acum = grouped_player['gols_sofridos_delta'].cumsum()
    df['saldo_gols'] = (gols_marcados_acum - gols_sofridos_acum).values
    
    # Estimate exposure using the latest recorded action.
    print("  - Estimating minutes played from activity.")
    
    # Use event counts to locate the last action.
    event_feature_cols = [
        col for col in linear_feature_weights.keys() 
        if not col.startswith('pg_')
    ]
    # Fall back to all linear features if event columns are absent.
    if not event_feature_cols:
        event_feature_cols = list(linear_feature_weights.keys())
        
    # Include goals and cards when locating the last action.
    event_feature_cols.extend(['gols_no_intervalo', 'cartao_amarelo_evento'])
    event_feature_cols = list(set(event_feature_cols).intersection(df.columns))


    # Find the last interval with a recorded contribution.
    df_reset = df.reset_index()
    
    if not event_feature_cols:
         print("[WARN] No event columns found to estimate minutes played.")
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


# Within-match rank transformation

def normalize_ratings_per_match(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate relative performance within the current match and window."""


    print(f"[INFO] [8/8] Ranking contributions within each match.")
    
    # This initial rank pools positions within the same match and window.
    # The temporal replay applies role-specific ranking after checking eligibility.
    print("  - Computing preliminary window percentiles.")
    df['playerank_fatia_percentil'] = (
        df.groupby(['matchId', 'intervalo'])['playerank_fatia_raw']
          .transform(lambda x: x.rank(pct=True) if len(x) > 1
                     else pd.Series(0.5, index=x.index))
    )

    # Average the window percentiles directly.
    print("  - Averaging the window percentiles.")
    df = df.sort_index(level=['matchId', 'playerId', 'teamId', 'intervalo'])
    df['playerank_acumulativo_media_percentil'] = (
        df.groupby(level=['matchId', 'playerId'])['playerank_fatia_percentil']
          .transform(lambda x: x.expanding().mean())
    )
    
    print(f"  - Completed the rank transformation.")
    
    # Handle missing percentile ranks explicitly.
    # Equal contributions receive the average of their tied ranks.
    df['playerank_acumulativo_media_percentil'] = df['playerank_acumulativo_media_percentil'].fillna(0.5) 
    df['playerank_fatia_percentil'] = df['playerank_fatia_percentil'].fillna(0.5) 

    return df


def aggregate_per_match(df_full: pd.DataFrame) -> pd.DataFrame:
    """Summarize player windows at match level."""
    print(f"[INFO] Summarizing player ratings by match.")
    
    # Keep the final observation per player.
    df_final_state = df_full.reset_index().groupby(['matchId', 'playerId', 'teamId']).last()
    
    # Average the contributions across observed windows.
    df_mean_performance = df_full.groupby(['matchId', 'playerId', 'teamId'])[[
        'playerank_fatia_raw', 'playerank_fatia_percentil',
        'score_tecnico_fatia', 'score_rede_fatia' # Include the component means for inspection.
    ]].mean()
    
    # Join player summaries to the final observations.
    df_agg = df_final_state.join(df_mean_performance, rsuffix='_mean')
    
    df_agg = df_agg.reset_index()
    
    if 'minutes_played' in df_agg.columns:
        df_agg['Tempo_Total_min'] = df_agg['minutes_played'].round(1)
        
    return df_agg

# Standalone feature export

def main(args):
    print(f"=== PlayerRank | Inferred pass recipients ===")
    print(f"Window length: {args.intervalo_seg}s ({args.intervalo_seg/60} minutes)")
    print(f"Goal weight: {args.alpha_goal}, network weight: {args.alpha_network}, fit weights: {args.use_regression}")

    # Load event CSV files.
    df_events = load_event_csvs(args.data_folder)

    # Prepare timestamps, windows, features and card flags.
    df_events = preprocess_events(df_events, args.intervalo_seg)

    # Construct the complete player-window grid.
    df_scaffold = create_scaffold_dataframe(df_events)

    # Join observed events to the grid.
    df_full = aggregate_events_to_scaffold(df_scaffold, df_events)
    
    # Add pass network features.
    df_full = compute_pass_graph_features(df_events, df_full)

    # Load weights or estimate them from recorded outcomes.
    eventcol_to_weight = {}
    
    excluded_cols = [
        'gols_no_intervalo', 'cartao_amarelo_evento',
        'gols_marcados_delta', 'gols_sofridos_delta'
    ]
    # Include graph features alongside event counts.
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
        print("[ERROR] No usable feature weights. Stopping.", file=sys.stderr)
        sys.exit(1)
        
    # Compute contributions and running features with the selected network weight.
    df_scores = compute_scores_and_features(
        df_full, 
        eventcol_to_weight, 
        args.alpha_goal,
        args.alpha_network, # Network contribution to the final score.
        args.intervalo_seg
    )

    # Rank contributions within each match.
    df_scores = normalize_ratings_per_match(df_scores)

    # Save the window table.
    print(f"[INFO] Saving player windows.")
    df_out = df_scores.reset_index()
    intervalo_min = args.intervalo_seg / 60.0
    df_out['Tempo_Partida'] = (df_out['intervalo'] * intervalo_min).astype(str) + f" min"
    
    out_cols_interval = [
        'matchId', 'playerId', 'teamId', 'Tempo_Partida', 'minutes_played',
        'playerank_fatia_raw', # Raw contribution in the current five-minute window.
        'playerank_acumulativo_media', # Running mean of raw contributions since entry.
        'playerank_fatia_percentil', # Window percentile.
        'playerank_acumulativo_media_percentil', # Running mean of window percentiles.
        'cartao_amarelo', 'saldo_gols', # Cumulative match context.
        'score_tecnico_fatia', 'score_rede_fatia', # Technical and network components.
        'pg_pagerank', 'pg_bc' # Example graph measurements.
    ]
    out_cols_interval = [c for c in out_cols_interval if c in df_out.columns]
    
    df_out[out_cols_interval].to_csv(args.output_intervals, index=False)
    print(f"[OK] Saved {len(df_out)} rows to '{args.output_intervals}'.")

    # Save the player-match summary.
    print(f"[INFO] Saving player-match summaries.")
    df_per_match = aggregate_per_match(df_scores)
    
    out_cols_match = [
        'matchId', 'playerId', 'teamId', 'Tempo_Total_min',
        'playerank_fatia_percentil_mean', # Average window rank.
        'playerank_acumulativo_media_percentil', # Final running mean of role fractions.
        'cartao_amarelo', 'saldo_gols', # Final state.
        'score_tecnico_fatia_mean', 'score_rede_fatia_mean' # Average component values.
    ]
    out_cols_match = [c for c in out_cols_match if c in df_per_match.columns]
    
    df_per_match[out_cols_match].to_csv(args.output_per_match, index=False)
    print(f"[OK] Saved {len(df_per_match)} rows to '{args.output_per_match}'.")

    print("\n" + "="*20 + " END " + "="*20)
    print("\nPreview of player windows:")
    print(df_out[out_cols_interval].head(10).to_string(index=False))

# Command-line entry point

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Calculate player performance in five-minute windows and summarize it by match.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument('--data-folder', type=str, default="data/",
                        help="Folder containing event CSVs.")
    
    parser.add_argument('--weights-file', type=str, 
                        default=os.path.join("data", "features_weigths.json"),
                        help="Optional JSON file containing feature weights.")
    
    parser.add_argument('--output-intervals', type=str, default="dataset_playerank_intervals.csv",
                        help="Output CSV for player windows.")
    parser.add_argument('--output-per-match', type=str, default="dataset_playerank_per_match.csv",
                        help="Output CSV for player-match summaries.")
    
    # Default to a five-minute block.
    parser.add_argument('--intervalo-seg', type=int, default=300,
                        help="Window duration in seconds. The default is 300 seconds.")
    
    parser.add_argument('--alpha-goal', type=float, default=0.2,
                        help="Weight of goals in the technical contribution, from 0 to 1.")
    
    # Configure the network contribution separately.
    parser.add_argument('--alpha-network', type=float, default=0.25,
                        help="Weight of PageRank in the combined contribution, from 0 to 1.")
    
    parser.add_argument('--use-regression', action='store_true',
                        help="Estimate weights by regression. Requires --match-results-file.")
    parser.add_argument('--match-results-file', type=str, default=os.path.join("data", "match_results.csv"),
                        help="Results CSV with matchId, teamId and win.")
    
    cli_args = parser.parse_args()
    
    main(cli_args)
