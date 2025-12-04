"""
visualizador_tatico_v22.py
Status: FINAL - MOMENTUM PROPORCIONAL (INTENSIFICADOR).

Mudanças v22:
1. Remoção das Regras R05 e R06: O sistema ignora oscilações (Ruim subindo ou Bom caindo).
2. Lógica Proporcional: Momentum agora só atua como intensificador do estado atual (P_cum).
   - Só afeta se: (Ruim + Caindo) ou (Bom + Subindo).
"""

import pandas as pd
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import sys
import warnings
import plotly.express as px
import os

# Suprimir avisos de biblioteca
warnings.filterwarnings('ignore')

print("--- VISUALIZADOR TÁTICO v22 (MOMENTUM PROPORCIONAL) ---")

# --- CALIBRAÇÃO ---
ALPHA = 0.25

###########################################################################
# 0. RULEBOOK (SIMPLIFICADO v22)
###########################################################################

###########################################################################
# FUZZY RULEBOOK – VERSION 22 (SUMMARY)
#
# R01 – UNTOUCHABLE STAR
#   P_cum High or VeryHigh → Modifier –60
#
# R02a – CRITICAL FATIGUE
#   Low/VeryLow P_cum + High Minutes → +60
#
# R02b – EARLY FATIGUE
#   Low/VeryLow P_cum + Medium Minutes → +40
#
# R03 – DEFENSIVE RISK
#   Defender + Yellow Card → +40
#
# R04 – FAST DECLINE (Momentum Intensifier)
#   Low/VeryLow P_cum + Falling Momentum → +60
#
# R07 – POSITIVE MOMENTUM BOOST
#   High/VeryHigh P_cum + Rising Momentum → –40
#
# R08 – INEFFECTIVE STRIKER
#   Forward + Low P_cum + 0 goals → +60
#
# R09 – OFFENSIVE PRESSURE (two triggers)
#   Forward + (Low/Medium P_cum) + Falling Momentum → +70
#   OR Forward + (Low/Medium P_cum) + High Minutes → +70
#
# R10 – INVISIBLE MIDFIELDER
#   Midfielder + Low P_cum + 0 assists → +50
#
# R11 – PLAYMAKER CONTRIBUTION
#   Some Goals/Assists → –40
#   Many Goals/Assists → –60
#
# R12 – VETERAN FATIGUE
#   Veteran + High Minutes → +40
#
# R13 – YOUNG TALENT
#   Young + Any Goal/Assist → –70
#
# R14 – GOAL PROTECTION (dual rule)
#   Goals Some  → –40
#   Goals Many  → –60
#
# R15 – NEUTRAL STABILITY
#   P_cum Medium + Momentum Stable → 0
#
# Notes:
# - R05 and R06 removed in v22.
# - Momentum only acts as intensifier (no standalone incentive).
###########################################################################
FUZZY_RULEBOOK = {
    "R01": "P_cum High or VeryHigh → Modifier –60",
    "R02a": "Low/VeryLow P_cum + High Minutes → +60",
    "R02b": "Low/VeryLow P_cum + Medium Minutes → +40",
    "R03": "Defender + Yellow Card → +40",
    "R04": "Low/VeryLow P_cum + Falling Momentum → +60",
    "R07": "High/VeryHigh P_cum + Rising Momentum → –40",
    "R08": "Forward + Low P_cum + 0 goals → +60",
    "R09": "Forward + (Low/Medium P_cum) + Falling Momentum → +70 OR Forward + (Low/Medium P_cum) + High Minutes → +70",
    "R10": "Midfielder + Low P_cum + 0 assists → +50",
    "R11": "Some Goals/Assists → –40; Many Goals/Assists → –60",
    "R12": "Veteran + High Minutes → +40",
    "R13": "Young + Any Goal/Assist → –70",
    "R14": "Goals Some  → –40; Goals Many  → –60",
    "R15": "P_cum Medium + Momentum Stable → 0"
}

print("\n--- REGRAS ATIVAS (v22) ---")
for cod, desc in FUZZY_RULEBOOK.items():
    print(f"[{cod}] {desc}")
print("--------------------------------\n")

###########################################################################
# 1. DEFINIÇÃO DAS REGRAS TÉCNICAS
###########################################################################
print("Compilando lógica fuzzy v22...")

# --- ANTECEDENTES (INPUTS) ---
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

# --- FUNÇÕES DE PERTINÊNCIA ---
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
Goals['Some'] = fuzz.trimf(Goals.universe, [1, 2, 3])
Goals['Many'] = fuzz.trapmf(Goals.universe, [2, 3, 10, 10])

Assists['None'] = fuzz.trimf(Assists.universe, [0, 0, 1])
Assists['Some'] = fuzz.trimf(Assists.universe, [1, 2, 3])
Assists['Many'] = fuzz.trapmf(Assists.universe, [2, 3, 10, 10])

# --- CONSEQUENTE ---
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

# --- REGRAS (v22 - SEM R05/R06) ---
rules = [
    # R01
    ctrl.Rule(P_cum['High'] | P_cum['VeryHigh'], Modifier_Value['LN_60']),

    # R02a & R02b
    ctrl.Rule((P_cum['Low'] | P_cum['VeryLow']) & Min_played['High'], Modifier_Value['LP_60']),
    ctrl.Rule((P_cum['Low'] | P_cum['VeryLow']) & Min_played['Medium'], Modifier_Value['MP_40']),

    # R03
    ctrl.Rule(is_Defender['Yes'] & Card_Y['Yes'], Modifier_Value['MP_40']),

    # R04: Apenas INTENSIFICA o negativo (Ruim + Caindo)
    ctrl.Rule((P_cum['Low'] | P_cum['VeryLow']) & Momentum['Falling'], Modifier_Value['LP_60']),
    
    # R05 (Recuperação) -> REMOVIDO
    
    # R06 (Queda Leve) -> REMOVIDO

    # R07: Apenas INTENSIFICA o positivo (Bom + Subindo)
    ctrl.Rule((P_cum['High'] | P_cum['VeryHigh']) & Momentum['Rising'], Modifier_Value['MN_40']),

    # R08/R09
    ctrl.Rule(is_Forward['Yes'] & P_cum['Low'] & Goals['None'], Modifier_Value['LP_60']),
    ctrl.Rule(is_Forward['Yes'] & (P_cum['Low'] | P_cum['Medium']) & Momentum['Falling'], Modifier_Value['LP_70']),
    ctrl.Rule(is_Forward['Yes'] & (P_cum['Low'] | P_cum['Medium']) & Min_played['High'], Modifier_Value['LP_70']),

    # R10
    ctrl.Rule(is_Midfielder['Yes'] & P_cum['Low'] & Assists['None'], Modifier_Value['MP_50']),

    # R11
    ctrl.Rule(Assists['Some'] | Goals['Some'], Modifier_Value['MN_40']),
    ctrl.Rule(Assists['Many'] | Goals['Many'], Modifier_Value['LN_60']),

    # R12
    ctrl.Rule(Age['Veteran'] & Min_played['High'], Modifier_Value['MP_40']),

    # R13
    ctrl.Rule(Age['Young'] & (Goals['Some'] | Goals['Many'] | Assists['Some'] | Assists['Many']), Modifier_Value['LN_70']),

    # R14 – Proteção por Gol
    ctrl.Rule(Goals['Some'], Modifier_Value['MN_40']),
    ctrl.Rule(Goals['Many'], Modifier_Value['LN_60']),

    # R15
    ctrl.Rule(P_cum['Medium'] & Momentum['Stable'], Modifier_Value['ZERO'])
]

modifier_ctrl_sys = ctrl.ControlSystem(rules)

###########################################################################
# 2. FUNÇÃO ATÔMICA (DIAGNÓSTICO LIMPO v22)
###########################################################################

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
        return 50.0, 0.0, f"Erro Dados: {e}", str(row_dict.get('playerId', 'Unk'))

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
        mod_val = sim.output['Modifier_Value']
    except:
        mod_val = 0.0
        
    baseline = 100.0 * (1.0 - p_cum)
    final = np.clip(baseline + (mod_val * ALPHA), 0, 100)
    
    # --- Diagnóstico completo R01–R15 ---
    activated = []

    # R01 – Untouchable Star
    if p_cum > 0.85: activated.append("💎 R01: Craque Intocável")

    # R02a – Critical Fatigue
    if p_cum < 0.25 and min_val > 75: activated.append(f"🛑 R02a: Fadiga Crítica (+{int(min_val)}min)")
    
    # R02b – Early Fatigue
    if p_cum < 0.30 and 45 < min_val <= 75: activated.append(f"⚠️ R02b: Fadiga Precoce (+{int(min_val)}min)")
    
    # R03 – Defensive Risk
    if is_def and card > 0: activated.append("🔴 R03: Risco Defensivo (Cartão Amarelo)")

    # R04 – Rapid Decline
    if p_cum < 0.4 and mom < -0.02: activated.append("📉 R04: Queda Rápida (Crítico)")

    # R07 – Positive Momentum Boost
    if p_cum > 0.6 and mom > 0.02: activated.append("🚀 R07: Impulso Positivo")

    # R08 – Ineffective Forward
    if is_fwd and p_cum < 0.4 and g_val == 0: activated.append("🆘 R08: Atacante Ineficaz")

    # R09 – Offensive Pressure
    if is_fwd and (p_cum < 0.5) and (mom < -0.02 or min_val > 75):
        activated.append("🔥 R09: Pressão Ofensiva")

    # R10 – Invisible Midfielder
    if is_mid and p_cum < 0.4 and a_val == 0: activated.append("😶 R10: Meia Sumido")

    # R11 – Creator Bonus
    if (1 <= g_val <= 3) or (1 <= a_val <= 3):
        activated.append("🎯 R11: Criador em Ação (Alguma Contribuição)")
    if g_val > 3 or a_val > 3:
        activated.append("💥 R11: Criador em Alta (Muita Contribuição)")

    # R12 – Veteran Fatigue
    if age_val >= 33 and min_val > 70: activated.append("⏳ R12: Fadiga Veterano")

    # R13 – Young Talent Protection
    if age_val <= 23 and (g_val > 0 or a_val > 0): activated.append("🌟 R13: Jovem Talento")

    # R14 – Goal Protection
    if g_val >= 1: activated.append(f"⚽ R14: Proteção de Gol ({g_val})")
    if a_val >= 1: activated.append(f"🅰️ R14: Proteção de Assistência ({a_val})")

    # R15 – Neutral State
    if p_cum >= 0.3 and p_cum <= 0.8 and -0.02 <= mom <= 0.02:
        activated.append("⚪ R15: Estado Neutro")

    # Se nada ativado
    if not activated:
        if p_cum > 0.8: activated.append("✅ Desempenho Sólido")
        elif p_cum < 0.3: activated.append("⚠️ Desempenho Abaixo da Média")

    exp_text = "<br>".join(activated)
    
    card_str = "🟨 SIM" if card > 0 else "Não"
    mom_str = f"{mom:+.2f}"
    
    tooltip = (
        f"<b>{pname}</b> (Pos: {row_dict.get('player_position')})<br>"
        f"Idade: {int(age_val)} | Tempo: {int(min_val)}'<br>"
        f"------------------------------<br>"
        f"<b>PRIORIDADE: {final:.1f}</b> (Base: {baseline:.1f} | Mod: {mod_val:.1f})<br>"
        f"------------------------------<br>"
        f"<b>Métricas:</b><br>"
        f"• Momentum: <b>{mom_str}</b><br>"
        f"• Cartão: <b>{card_str}</b><br>"
        f"• Gols: {g_val} | Assist: {a_val}<br>"
        f"------------------------------<br>"
        f"<b>Diagnóstico:</b><br>{exp_text}<br>"
    )
    
    return final, mod_val, tooltip, pname


###########################################################################
# 3. EXECUÇÃO PRINCIPAL
###########################################################################

if __name__ == "__main__":
    INPUT_FILE = "Dataset_limpo_final.csv"
    PLAYERS_FILE = os.path.join('data', 'players.csv') 
    
    print(f"\nLendo dataset: {INPUT_FILE}...")
    try:
        df_full = pd.read_csv(INPUT_FILE)
    except Exception as e:
        print(f"ERRO CRÍTICO: {e}")
        sys.exit(1)

    unique_matches = df_full['matchId'].unique()
    
    while True:
        mid_input = input("Digite o Match ID (ou Enter para sair): ")
        if not mid_input: sys.exit(0)
        try:
            mid = int(mid_input)
            if mid in unique_matches: break
            print("ID não encontrado.")
        except: pass
        
    print(f"Processando partida {mid}...")
    df = df_full[df_full['matchId'] == mid].copy()

    # Limpeza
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
    if os.path.exists(PLAYERS_FILE):
        try:
            pm = pd.read_csv(PLAYERS_FILE)
            player_map = pm.set_index('wyId')['shortName'].to_dict()
        except: pass
    
    if 'shortName' not in df.columns:
        df['shortName'] = df['playerId'].map(player_map)
        df['shortName'] = df['shortName'].fillna("ID: " + df['playerId'].astype(str))

    records = df.to_dict('records')
    print(f"Calculando {len(records)} registros...")
    
    final_results = []
    
    for row in records:
        f, m, t, name = calculate_atomic(row)
        row['Final_Priority'] = f
        row['Modifier'] = m
        row['Explanation'] = t
        row['PlayerName'] = name
        final_results.append(row)

    print("\nGerando Visualização...")
    df_final = pd.DataFrame(final_results)
    
    teams = df_final['teamId'].unique()
    
    for tid in teams:
        dft = df_final[df_final['teamId'] == tid].copy()
        dft = dft.sort_values(by=['playerId', 'intervalo'])
        dft['Tempo'] = (dft['intervalo'] * 5).astype(str) + " min"
        
        fig = px.line(
            dft, 
            x='Tempo', 
            y='Final_Priority', 
            color='PlayerName',
            title=f'Tactical Analysis - Team {tid} (Match {mid})',
            labels={'Final_Priority': 'Substituition Priority', 'Tempo': 'Match Minute'},
            markers=True,
            custom_data=['Explanation']
        )
        
        fig.update_traces(hovertemplate="%{customdata[0]}<extra></extra>")
        
        fig.add_hline(y=70, line_dash="dash", line_color="red", annotation_text="Risk Zone")
        fig.add_hline(y=25, line_dash="dash", line_color="green", annotation_text="Safe Zone")
        
        fname = f"Tactical_v22_M{mid}_T{tid}.html"
        fig.write_html(fname)
        print(f"-> Salvo: {fname}")

    print("\n--- Concluído ---")