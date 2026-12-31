"""Mamdani control system for the football substitution audit.

The 14 rule families in the paper yield 17 executable rules. R08, R10 and
R13 each have two variants. The membership functions and consequents are
those of the archived engine."""


import pandas as pd
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import sys
import warnings
import plotly.express as px
import os

# Suppress warnings from the numerical libraries.
warnings.filterwarnings('ignore')

print("--- Football substitution review | Mamdani engine ---")

# Context weight
ALPHA = 0.25


# Fourteen policy families expand to seventeen executable rules.

FUZZY_RULEBOOK = {
    "R01": "High sustained contribution: P_cum High/VeryHigh => Negative",
    "R02": "Low contribution after long exposure: P_cum Low/VeryLow + Min High => Large Positive",
    "R03": "Early low contribution: P_cum Low/VeryLow + Min Medium => Medium Positive",
    "R04": "Defender on a yellow card: Defender + Yellow Card => Medium Positive",
    "R05": "Rapid decline: P_cum Low/VeryLow + Momentum Falling => Large Positive",
    "R06": "Rising contribution: P_cum High/VeryHigh + Momentum Rising => Medium Negative",
    "R07": "Forward without a goal: Forward + P_cum Low + Goals None => Large Positive",
    "R08": "Forward under pressure: Forward + P_cum Low/Medium + Falling OR High Minutes => Very Large Positive",
    "R09": "Midfielder without an assist: Midfielder + P_cum Low + Assists None => Medium-Large Positive",
    "R10": "Goal or assist: Goals/Assists Some => Medium Negative; Many => Large Negative",
    "R11": "Heavy workload for a veteran: Veteran + High Minutes => Medium Positive",
    "R12": "Young player with a goal contribution: Young + Goals/Assists Some/Many => Very Large Negative",
    "R13": "Scoring contribution: Goals Some => Medium Negative; Many => Large Negative",
    "R14": "Stable performance: P_cum Medium + Momentum Stable => Zero",
}

print("\n--- Rule families ---")
for cod, desc in FUZZY_RULEBOOK.items():
    print(f"[{cod}] {desc}")
print("--------------------------------\n")

RULE_ID_LIST = ['R01', 'R02', 'R03', 'R04', 'R05', 'R06', 'R07', 'R08a', 'R08b', 'R09', 'R10a', 'R10b', 'R11', 'R12', 'R13a', 'R13b', 'R14']
RULE_DESCRIPTIONS = {
    "R01": "High sustained contribution", "R02": "Low contribution after long exposure", "R03": "Early low contribution",
    "R04": "Defender on a yellow card", "R05": "Rapid decline",
    "R06": "Rising contribution", "R07": "Forward without a goal",
    "R08a": "Forward under pressure (trend)", "R08b": "Forward under pressure (minutes)",
    "R09": "Midfielder without an assist", "R10a": "Goal or assist",
    "R10b": "Multiple goal contributions", "R11": "Heavy workload for a veteran",
    "R12": "Young player with a goal contribution", "R13a": "Goal protection",
    "R13b": "Multiple-goal protection", "R14": "Stable performance",
}


def descricoes_regras_ativadas(sim, sistema):
    """List the active rules in the same order as the Mamdani control system."""
    result = []
    for rule in sistema.rules:
        strength = rule.aggregate_firing[sim]
        if strength is not None and float(strength) > 1e-9:
            result.append(f"{rule.label}: {RULE_DESCRIPTIONS[rule.label]}")
    return result


# Membership functions and rule definitions

print("Initializing the Mamdani control system.")

# Antecedents
P_cum = ctrl.Antecedent(np.arange(0, 1.01, 0.01), 'P_cum')
Momentum = ctrl.Antecedent(np.arange(-1, 1.01, 0.01), 'Momentum')

Card_Y = ctrl.Antecedent(np.arange(0, 1.01, 0.1), 'Card_Y')
is_Defender = ctrl.Antecedent(np.arange(0, 1.01, 0.1), 'is_Defender')
is_Forward = ctrl.Antecedent(np.arange(0, 1.01, 0.1), 'is_Forward')
is_Midfielder = ctrl.Antecedent(np.arange(0, 1.01, 0.1), 'is_Midfielder')

Min_played = ctrl.Antecedent(np.arange(0, 101, 1), 'Min_played')
Age = ctrl.Antecedent(np.arange(15, 46, 1), 'Age')
Goals = ctrl.Antecedent(np.arange(0, 11, 1), 'Goals')
Assists = ctrl.Antecedent(np.arange(0, 11, 1), 'Assists')

# Input membership functions
P_cum['Low'] = fuzz.trapmf(P_cum.universe, [0.0, 0.0, 0.10, 0.35])
P_cum['Medium'] = fuzz.trimf(P_cum.universe, [0.25, 0.50, 0.75])
P_cum['High'] = fuzz.trapmf(P_cum.universe, [0.65, 0.90, 1.0, 1.0])
P_cum['VeryHigh'] = fuzz.trapmf(P_cum.universe, [0.95, 0.98, 1.0, 1.0])
P_cum['VeryLow'] = fuzz.trapmf(P_cum.universe, [0, 0, 0.03, 0.05])

Momentum['Falling'] = fuzz.trapmf(Momentum.universe, [-1.0, -1.0, -0.03, -0.01])
Momentum['Stable']  = fuzz.trimf(Momentum.universe, [-0.05, 0.0, 0.05]) 
Momentum['Rising']  = fuzz.trapmf(Momentum.universe, [0.01, 0.03, 1.0, 1.0])

Card_Y['Yes'] = fuzz.trapmf(Card_Y.universe, [0.5, 1.0, 1.0, 1.5])
is_Defender['Yes'] = fuzz.trapmf(is_Defender.universe, [0.5, 1, 1, 1.5])
is_Forward['Yes'] = fuzz.trapmf(is_Forward.universe, [0.5, 1, 1, 1.5])
is_Midfielder['Yes'] = fuzz.trapmf(is_Midfielder.universe, [0.5, 1, 1, 1.5])

Min_played['Low'] = fuzz.trapmf(Min_played.universe, [0, 0, 20, 45])
Min_played['Medium'] = fuzz.trapmf(Min_played.universe, [40, 50, 70, 80]) 
Min_played['High'] = fuzz.trapmf(Min_played.universe, [70, 80, 100, 100])

Age['Young'] = fuzz.trapmf(Age.universe, [15, 15, 21, 23])
Age['Peak'] = fuzz.trapmf(Age.universe, [22, 25, 29, 32])
Age['Veteran'] = fuzz.trapmf(Age.universe, [30, 33, 45, 45])

Goals['None'] = fuzz.trimf(Goals.universe, [0, 0, 1])
Goals['Some'] = fuzz.trapmf(Goals.universe, [0, 1, 2, 3])
Goals['Many'] = fuzz.trapmf(Goals.universe, [2, 3, 10, 10])

Assists['None'] = fuzz.trimf(Assists.universe, [0, 0, 1])
Assists['Some'] = fuzz.trapmf(Assists.universe, [0, 1, 2, 3])
Assists['Many'] = fuzz.trapmf(Assists.universe, [2, 3, 10, 10])

# Output membership functions
Modifier_Value = ctrl.Consequent(np.arange(-100, 101, 1), 'Modifier_Value')
Modifier_Value['VLN'] = fuzz.trimf(Modifier_Value.universe, [-100, -100, -90]) 
Modifier_Value['LN_70'] = fuzz.trimf(Modifier_Value.universe, [-80, -70, -60]) 
Modifier_Value['LN_60'] = fuzz.trimf(Modifier_Value.universe, [-70, -60, -50]) 
Modifier_Value['MN_40'] = fuzz.trimf(Modifier_Value.universe, [-50, -40, -30]) 
Modifier_Value['ZERO'] = fuzz.trimf(Modifier_Value.universe, [-5, 0, 5])       
Modifier_Value['MP_40'] = fuzz.trimf(Modifier_Value.universe, [30, 40, 50])    
Modifier_Value['MP_50'] = fuzz.trimf(Modifier_Value.universe, [40, 50, 60])    
Modifier_Value['LP_60'] = fuzz.trimf(Modifier_Value.universe, [50, 60, 70])    
Modifier_Value['LP_70'] = fuzz.trimf(Modifier_Value.universe, [60, 70, 80])    

# Executable rules in inference order
rules = [
    # R01. High cumulative performance lowers priority.
    ctrl.Rule(P_cum['High'] | P_cum['VeryHigh'], Modifier_Value['LN_60']),

    # R02. Low performance with high exposure.
    ctrl.Rule((P_cum['Low'] | P_cum['VeryLow']) & Min_played['High'], Modifier_Value['LP_60']),
    ctrl.Rule((P_cum['Low'] | P_cum['VeryLow']) & Min_played['Medium'], Modifier_Value['MP_40']),

    # R03. Low performance with moderate exposure.
    ctrl.Rule(is_Defender['Yes'] & Card_Y['Yes'], Modifier_Value['MP_40']),

    # R04. A yellow card raises a defender's review priority.
    ctrl.Rule((P_cum['Low'] | P_cum['VeryLow']) & Momentum['Falling'], Modifier_Value['LP_60']),
    
    # R05. Low performance with a falling running mean.
    
    # R06. High performance with a rising running mean.

    # The next premise uses current role and recorded goals.
    ctrl.Rule((P_cum['High'] | P_cum['VeryHigh']) & Momentum['Rising'], Modifier_Value['MN_40']),

    # R07 and R08. Review forwards using goals, trend and exposure.
    ctrl.Rule(is_Forward['Yes'] & P_cum['Low'] & Goals['None'], Modifier_Value['LP_60']),
    ctrl.Rule(is_Forward['Yes'] & (P_cum['Low'] | P_cum['Medium']) & Momentum['Falling'], Modifier_Value['LP_70']),
    ctrl.Rule(is_Forward['Yes'] & (P_cum['Low'] | P_cum['Medium']) & Min_played['High'], Modifier_Value['LP_70']),

    # R09. Low midfield performance without an assist.
    ctrl.Rule(is_Midfielder['Yes'] & P_cum['Low'] & Assists['None'], Modifier_Value['MP_50']),

    # R10. Goals and assists can lower priority.
    ctrl.Rule(Assists['Some'] | Goals['Some'], Modifier_Value['MN_40']),
    ctrl.Rule(Assists['Many'] | Goals['Many'], Modifier_Value['LN_60']),

    # R11. High exposure for an older player.
    ctrl.Rule(Age['Veteran'] & Min_played['High'], Modifier_Value['MP_40']),

    # R12. Protect a young player with a goal contribution.
    ctrl.Rule(Age['Young'] & (Goals['Some'] | Goals['Many'] | Assists['Some'] | Assists['Many']), Modifier_Value['LN_70']),

    # R13. Use separate consequents for the two scoring levels.
    ctrl.Rule(Goals['Some'], Modifier_Value['MN_40']),
    ctrl.Rule(Goals['Many'], Modifier_Value['LN_60']),

    # R14. A stable, mid-range trajectory has a neutral adjustment.
    ctrl.Rule(P_cum['Medium'] & Momentum['Stable'], Modifier_Value['ZERO'])
]

for rule, rid in zip(rules, RULE_ID_LIST):
    rule.label = rid
modifier_ctrl_sys = ctrl.ControlSystem(rules)


# Single-player inference and diagnostic trace


def calculate_atomic(row_dict):
    try:
        pid = row_dict.get('playerId')
        pname = row_dict.get('shortName') 
        if not pname or pd.isna(pname): pname = f"Player {pid}"
        
        p_cum = float(row_dict.get('playerank_acumulativo_media_percentil', 0.5))
        mom = float(row_dict.get('momentum_rate', 0.0))
        card = float(row_dict.get('card_y_f', 0.0))
        min_val = float(row_dict.get('minutes_played', 0.0))
        age_val = float(row_dict.get('player_age', 25.0))
        g_val = int(row_dict.get('goals_scored', 0))
        a_val = int(row_dict.get('assists', 0))
        
        is_def = float(row_dict.get('is_Defender_f', 0.0))
        is_mid = float(row_dict.get('is_Midfielder_f', 0.0))
        is_fwd = float(row_dict.get('is_Forward_f', 0.0))
        
    except Exception as e:
        raise ValueError(f"Invalid inputs for playerId={row_dict.get('playerId', 'Unk')}: {e}") from e

    min_safe = np.clip(min_val, 0, 100)
    age_safe = np.clip(age_val, 15, 45)
    g_safe = np.clip(g_val, 0, 10)
    a_safe = np.clip(a_val, 0, 10)

    sim = ctrl.ControlSystemSimulation(modifier_ctrl_sys)
    
    sim.input['P_cum'] = p_cum
    sim.input['Momentum'] = mom
    sim.input['Card_Y'] = card
    sim.input['Min_played'] = min_safe 
    sim.input['Age'] = age_safe       
    sim.input['Goals'] = g_safe       
    sim.input['Assists'] = a_safe
    sim.input['is_Defender'] = is_def
    sim.input['is_Forward'] = is_fwd
    sim.input['is_Midfielder'] = is_mid
    
    mod_val = 0.0
    try:
        sim.compute()
        fallback = 'Modifier_Value' not in sim.output
        if fallback:
            if 'F' not in os.getenv('JBCS_FIXES', 'PGTF'):
                raise KeyError('Modifier_Value')
            if any(float(rule.aggregate_firing[sim] or 0) > 0 for rule in rules):
                raise RuntimeError("An active rule produced no Mamdani output.")
            # Retain the inverse mean when no antecedent fires.
            mod_val = 0.0
        else:
            mod_val = sim.output['Modifier_Value']
    except Exception as e:
        raise RuntimeError(f"Mamdani inference failed for playerId={pid}: {e}") from e
        
    baseline = 100.0 * (1.0 - p_cum)
    final = np.clip(baseline + (mod_val * ALPHA), 0, 100)
    
    # Report only the rules with positive firing strengths.
    activated = descricoes_regras_ativadas(sim, modifier_ctrl_sys)
    if fallback:
        activated = ["No rule fired. The baseline priority is unchanged."]
    elif not activated:
        activated = ["No active rules."]

    exp_text = "<br>".join(activated)
    
    card_str = "🟨 Yes" if card > 0 else "No"
    mom_str = f"{mom:+.2f}"
    
    tooltip = (
        f"<b>{pname}</b> (Pos: {row_dict.get('player_position')})<br>"
        f"Age: {int(age_val)} | Minutes: {int(min_val)}'<br>"
        f"------------------------------<br>"
        f"<b>PRIORITY: {final:.1f}</b> (Base: {baseline:.1f} | Mod: {mod_val:.1f})<br>"
        f"------------------------------<br>"
        f"<b>Inputs:</b><br>"
        f"• Momentum: <b>{mom_str}</b><br>"
        f"• Yellow card: <b>{card_str}</b><br>"
        f"• Goals: {g_val} | Assists: {a_val}<br>"
        f"------------------------------<br>"
        f"<b>Rule explanation:</b><br>{exp_text}<br>"
    )
    
    return final, mod_val, tooltip, pname


# Prepare the standalone player view.


def preparar_jogadores(df, players_file):
    df = df.copy()
    df['player_age'] = pd.to_numeric(df['player_age'], errors='coerce').fillna(25)
    df['goals_scored'] = pd.to_numeric(df['goals_scored'], errors='coerce').fillna(0).astype(int)
    df['assists'] = pd.to_numeric(df['assists'], errors='coerce').fillna(0).astype(int)
    df['minutes_played'] = pd.to_numeric(df['minutes_played'], errors='coerce').fillna(0)
    df['momentum_rate'] = pd.to_numeric(df['momentum_rate'], errors='coerce').fillna(0.0).clip(-1, 1)
    df = df[df['player_position'] != 'Goleiro'].copy()
    
    df['is_Defender_f'] = (df['player_position'] == 'Defensor').astype(float)
    df['is_Midfielder_f'] = (df['player_position'] == 'Meio-campista').astype(float)
    df['is_Forward_f'] = (df['player_position'] == 'Atacante').astype(float)
    df['card_y_f'] = df['cartao_amarelo'].astype(float)

    player_map = {}
    if os.path.exists(players_file):
        try:
            pm = pd.read_csv(players_file)
            player_map = pm.set_index('wyId')['shortName'].to_dict()
        except: pass
    
    if 'shortName' not in df.columns:
        df['shortName'] = df['playerId'].map(player_map)
        df['shortName'] = df['shortName'].fillna("ID: " + df['playerId'].astype(str))

    records = df.to_dict('records')
    print(f"Scoring {len(records)} observations.")
    
    return df


if __name__ == "__main__":
    INPUT_FILE = "Dataset_limpo_final.csv"
    PLAYERS_FILE = os.path.join('data', 'players.csv') 
    
    print(f"\nReading {INPUT_FILE}...")
    try:
        df_full = pd.read_csv(INPUT_FILE)
    except Exception as e:
        print(f"Could not load the input table: {e}")
        sys.exit(1)

    unique_matches = df_full['matchId'].unique()
    
    while True:
        mid_input = input("Enter the match ID or press Enter to finish: ")
        if not mid_input: sys.exit(0)
        try:
            mid = int(mid_input)
            if mid in unique_matches: break
            print("Unknown match ID.")
        except: pass
        
    print(f"Reviewing match {mid}.")
    df = df_full[df_full['matchId'] == mid].copy()

    # Prepare a fresh copy of the selected team data.
    df = preparar_jogadores(df, PLAYERS_FILE)
    records = df.to_dict('records')
    final_results = []
    
    for row in records:
        f, m, t, name = calculate_atomic(row)
        row['Final_Priority'] = f
        row['Modifier'] = m
        row['Explanation'] = t
        row['PlayerName'] = name
        final_results.append(row)

    print("\nRendering the chart.")
    df_final = pd.DataFrame(final_results)
    
    teams = df_final['teamId'].unique()
    
    for tid in teams:
        dft = df_final[df_final['teamId'] == tid].copy()
        dft = dft.sort_values(by=['playerId', 'intervalo'])
        dft['Tempo'] = (dft['intervalo'].astype(int) * 5 + 5).astype(str) + " min"
        
        fig = px.line(
            dft, 
            x='Tempo', 
            y='Final_Priority', 
            color='PlayerName',
            title=f'Tactical Analysis - Team {tid} (Match {mid})',
            labels={'Final_Priority': 'Substitution priority', 'Tempo': 'Match Minute'},
            markers=True,
            custom_data=['Explanation']
        )
        
        fig.update_traces(hovertemplate="%{customdata[0]}<extra></extra>")
        
        fig.add_hline(y=70, line_dash="dash", line_color="red", annotation_text="Risk Zone")
        fig.add_hline(y=25, line_dash="dash", line_color="green", annotation_text="Safe Zone")
        
        fname = f"Tactical_v22_M{mid}_T{tid}.html"
        fig.write_html(fname)
        print(f"Saved {fname}")

    print("\nDone.")
