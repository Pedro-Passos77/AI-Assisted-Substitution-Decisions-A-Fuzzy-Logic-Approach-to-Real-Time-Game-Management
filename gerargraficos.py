import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import glob
import os
import sys
import ast  # To process dictionary strings (e.g., in matches_Spain.csv)
from typing import Optional, Dict

# --- Path Configuration ---
# ATUALIZADO: Ler o arquivo limpo, e não o original
INTERVALS_FILE = 'Dataset_limpo_final.csv'

PLAYERS_FILE = os.path.join('data', 'players.csv')
# The script will look for 'matches_*.csv' inside this folder
MATCHES_FOLDER = 'data'
# ---------------------------------

def load_player_map(players_file: str) -> Dict[int, str]:
    """Loads players.csv and creates an ID to Name map."""
    if not os.path.exists(players_file):
        print(f"ERROR: Player file '{players_file}' not found.", file=sys.stderr)
        sys.exit(1)
        
    try:
        df_players = pd.read_csv(players_file)
        # Map 'wyId' (Player ID) to 'shortName' (Short Name)
        player_map = df_players.set_index('wyId')['shortName'].to_dict()
        print(f"[INFO] {len(player_map)} player map loaded from '{players_file}'.")
        return player_map
    except Exception as e:
        print(f"ERROR reading {players_file}: {e}", file=sys.stderr)
        sys.exit(1)

def load_match_data(matches_folder: str, match_id: int) -> Optional[Dict]:
    """Loads all 'matches_*.csv' and finds the specific match."""
    
    # Use wildcard * as requested
    files = glob.glob(os.path.join(matches_folder, "matches_*.csv"))
    if not files:
        print(f"ERROR: No 'matches_*.csv' files found in '{matches_folder}'.", file=sys.stderr)
        sys.exit(1)
        
    print(f"[INFO] Reading {len(files)} match file(s)...")
    
    try:
        # Load all match CSVs into a single DataFrame
        df_matches = pd.concat(
            (pd.read_csv(f, low_memory=False) for f in files),
            ignore_index=True
        )
    except Exception as e:
        print(f"ERROR reading or concatenating match files: {e}", file=sys.stderr)
        sys.exit(1)

    # Find the specific match row
    # Convert 'wyId' to numeric to ensure matching
    df_matches['wyId'] = pd.to_numeric(df_matches['wyId'], errors='coerce')
    match_row = df_matches[df_matches['wyId'] == match_id]
    
    if match_row.empty:
        print(f"ERROR: Match {match_id} not found in any CSV file.", file=sys.stderr)
        return None

    # Get the first (and only) match row
    match_data = match_row.iloc[0]

    try:
        # 'teamsData' column is a string that looks like a dictionary
        teams_data = ast.literal_eval(match_data['teamsData'])
        
        home_team_id = None
        away_team_id = None
        
        for team_id_str, data in teams_data.items():
            if data.get('side') == 'home':
                home_team_id = int(data.get('teamId', team_id_str))
            elif data.get('side') == 'away':
                away_team_id = int(data.get('teamId', team_id_str))
        
        if home_team_id is None or away_team_id is None:
            print(f"ERROR: Could not identify 'home' and 'away' side in 'teamsData' for match {match_id}.", file=sys.stderr)
            return None

        label = match_data['label']
        
        return {
            'home_team_id': home_team_id,
            'away_team_id': away_team_id,
            'label': label
        }
        
    except Exception as e:
        print(f"ERROR processing 'teamsData' or 'label' for match {match_id}: {e}", file=sys.stderr)
        return None

def extract_time_float(tempo_str: str) -> float:
    """DEPRECATED: Converts '15 min' to 15.0 for correct sorting."""
    try:
        return float(tempo_str.replace(' min', ''))
    except:
        return 0.0

def create_plot(df: pd.DataFrame, title: str, y_column: str, y_axis_label: str) -> go.Figure:
    """Creates an interactive line chart with Plotly."""
    
    # MODIFICADO: Criar colunas de tempo a partir de 'intervalo'
    if 'intervalo' not in df.columns:
        print(f"AVISO: A coluna 'intervalo' não foi encontrada.", file=sys.stderr)
        if 'Tempo_Partida' in df.columns:
            print("Usando 'Tempo_Partida' (arquivo antigo)...", file=sys.stderr)
            df['Tempo_Num'] = df['Tempo_Partida'].apply(lambda x: float(str(x).replace(' min', '')))
            df = df.sort_values(by='Tempo_Num')
            x_col = 'Tempo_Partida'
            x_label = 'Match Minute'
        else:
            raise ValueError(f"Não foi possível encontrar 'intervalo' ou 'Tempo_Partida' no arquivo {INTERVALS_FILE}")
    else:
        df['Tempo_Num'] = df['intervalo'] * 5.0
        df['Tempo_Partida'] = df['Tempo_Num'].astype(str) + ' min'
        df = df.sort_values(by='Tempo_Num')
        x_col = 'Tempo_Partida'
        x_label = 'Match Minute (5 min Interval)'
    
    # --- MODIFICAÇÃO: Preparar dados para o Hover ---
    hover_data_cols = []
    
    # Lista de colunas opcionais que queremos no tooltip se existirem
    optional_cols = [
        'momentum_rate', 
        'goals_scored', 
        'assists', 
        'player_age', 
        'cartao_amarelo', 
        'player_position', 
        'minutes_played', 
        'saldo_gols'
    ]
    
    for col in optional_cols:
        if col in df.columns:
            hover_data_cols.append(col)
        
    fig = px.line(
        df,
        x=x_col,
        y=y_column,
        color='PlayerName',
        title=title,
        labels={
            x_col: x_label,
            y_column: y_axis_label,
            'PlayerName': 'Player',
            # Adicionei as vírgulas que faltavam abaixo:
            'momentum_rate': 'Momentum Rate',
            'goals_scored': 'Gols marcados',
            'assists': 'Assistências',
            'player_age': 'Idade',
            'cartao_amarelo': 'Cartão Amarelo',
            'position': 'Posição',
            'minutes_played': 'Minutos Jogados',
            'saldo_gols': 'Saldo de Gols'
        },
        markers=True,
        hover_data=hover_data_cols 
    )
    
    fig.update_layout(
        yaxis_range=[0, 1], 
        xaxis_title=x_label,
        yaxis_title=y_axis_label,
        legend_title="Players"
    )
    
    fig.update_xaxes(type='category')
    
    return fig

def main():
    print("--- Match Visualization Script (CSV Version) ---")
    
    # 1. Load interval data
    try:
        df_intervals = pd.read_csv(INTERVALS_FILE)
    except FileNotFoundError:
        print(f"ERROR: File '{INTERVALS_FILE}' not found.", file=sys.stderr)
        print("Por favor, execute o script 'processar_playerank.py' primeiro para gerar este arquivo.", file=sys.stderr)
        sys.exit(1)
        
    # Check for required columns
    required_plot_cols = ['teamId', 'playerank_fatia_percentil', 'playerank_acumulativo_media_percentil', 'intervalo']
    if not all(col in df_intervals.columns for col in required_plot_cols):
        print(f"ERROR: One of the required columns ({required_plot_cols}) was not found in '{INTERVALS_FILE}'.", file=sys.stderr)
        sys.exit(1)
        
    # Avisos opcionais
    if 'momentum_rate' not in df_intervals.columns:
        print("AVISO: 'momentum_rate' ausente.", file=sys.stderr)
    if 'goals_scored' not in df_intervals.columns:
        print("AVISO: 'goals_scored' ausente.", file=sys.stderr)
        
    # 2. Load player name map
    player_map = load_player_map(PLAYERS_FILE)
    
    # 3. Pegar o Match ID
    match_ids_available = set(df_intervals['matchId'].unique())
    selected_match_id = None
    
    while True: 
        user_input_id = input("Please enter the Match ID to analyze (or 'q' to quit): ")
        
        if user_input_id.lower() == 'q':
            print("Exiting script.")
            sys.exit(0)
            
        try:
            selected_match_id = int(user_input_id)
        except ValueError:
            print("ERROR: Invalid input. Please enter a number.", file=sys.stderr)
            continue
        
        if selected_match_id not in match_ids_available:
            print(f"ERROR: Match ID {selected_match_id} not found in {INTERVALS_FILE}.", file=sys.stderr)
            continue
        
        print(f"\n[INFO] Match selected: {selected_match_id}")
        break 
    
    # 4. Load match data
    match_data = load_match_data(MATCHES_FOLDER, selected_match_id)
    if not match_data:
        sys.exit(1)
        
    # 5. Identify Home and Away
    try:
        home_team_id = match_data['home_team_id']
        away_team_id = match_data['away_team_id']
        home_team_name = match_data['label'].split(' - ')[0].strip()
        away_team_name = match_data['label'].split(' - ')[1].split(',')[0].strip()
        
        print(f"[INFO] Home Team: {home_team_name} (ID: {home_team_id})")
        print(f"[INFO] Away Team: {away_team_name} (ID: {away_team_id})")
    except Exception as e:
        print(f"ERROR: The 'label' for match {selected_match_id} has an unexpected format: {e}", file=sys.stderr)
        sys.exit(1)
        
    # 6. Prepare DataFrames
    df_match = df_intervals[df_intervals['matchId'] == selected_match_id].copy()
    
    # Add player names
    df_match['PlayerName'] = df_match['playerId'].map(player_map).fillna('Unknown')
    
    # Separate Home and Away
    df_home = df_match[df_match['teamId'] == home_team_id]
    df_away = df_match[df_match['teamId'] == away_team_id]
    
    if df_home.empty or df_away.empty:
        print(f"ERROR: teamIds {home_team_id} or {away_team_id} not found in the intervals file.", file=sys.stderr)
        sys.exit(1)

    # 7. Define columns and create the 4 charts
    COL_SNAPSHOT = 'playerank_fatia_percentil'
    COL_CUMULATIVO = 'playerank_acumulativo_media_percentil'
    
    # --- HOME ---
    print(f"[INFO] 1/4 Creating chart [HOME - SNAPSHOT] for {home_team_name}...")
    fig_home_snap = create_plot(
        df_home,
        f"PlayerRank Evolution (5-min Snapshot): {home_team_name} (Home)",
        COL_SNAPSHOT,
        "Performance (Slice Percentile)"
    )
    
    print(f"[INFO] 2/4 Creating chart [HOME - CUMULATIVE] for {home_team_name}...")
    fig_home_cum = create_plot(
        df_home,
        f"PlayerRank Evolution (Cumulative 0->t): {home_team_name} (Home)",
        COL_CUMULATIVO,
        "Performance (Cumulative Percentile)"
    )
    
    # --- AWAY ---
    print(f"[INFO] 3/4 Creating chart [AWAY - SNAPSHOT] for {away_team_name}...")
    fig_away_snap = create_plot(
        df_away,
        f"PlayerRank Evolution (5-min Snapshot): {away_team_name} (Away)",
        COL_SNAPSHOT,
        "Performance (Slice Percentile)"
    )
    
    print(f"[INFO] 4/4 Creating chart [AWAY - CUMULATIVE] for {away_team_name}...")
    fig_away_cum = create_plot(
        df_away,
        f"PlayerRank Evolution (Cumulative 0->t): {away_team_name} (Away)",
        COL_CUMULATIVO,
        "Performance (Cumulative Percentile)"
    )

    # 8. Save charts
    out_home_snap = f'chart_match_{selected_match_id}_home_snapshot.html'
    out_home_cum = f'chart_match_{selected_match_id}_home_cumulative.html'
    out_away_snap = f'chart_match_{selected_match_id}_away_snapshot.html'
    out_away_cum = f'chart_match_{selected_match_id}_away_cumulative.html'
    
    fig_home_snap.write_html(out_home_snap)
    fig_home_cum.write_html(out_home_cum)
    fig_away_snap.write_html(out_away_snap)
    fig_away_cum.write_html(out_away_cum)
    
    print("\n--- SUCCESS! ---")
    print(f"Charts saved for Match {selected_match_id}.")

if __name__ == "__main__":
    main()