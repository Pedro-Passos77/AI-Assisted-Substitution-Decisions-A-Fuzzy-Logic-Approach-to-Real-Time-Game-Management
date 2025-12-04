import pandas as pd
import os
import sys

# Configuração do arquivo
FILE_INPUT = "Dataset_limpo_final.csv"
FILE_OUTPUT = "Dataset_limpo_final.csv" # Salva no mesmo arquivo (sobrescreve)

def recalcular_momentum():
    if not os.path.exists(FILE_INPUT):
        print(f"[ERRO] Arquivo '{FILE_INPUT}' não encontrado.")
        return

    print(f"--- Lendo arquivo: {FILE_INPUT} ---")
    df = pd.read_csv(FILE_INPUT)

    # Coluna alvo para o cálculo
    col_base = 'playerank_acumulativo_media_percentil'

    # Verificação de segurança
    if col_base not in df.columns:
        print(f"[ERRO] A coluna '{col_base}' não existe no dataset.")
        print("Certifique-se de ter rodado o script de limpeza/normalização antes.")
        return

    print("1. Ordenando dados (Match -> Player -> Intervalo)...")
    # É crucial ordenar para que o .diff() pegue o intervalo anterior correto
    df = df.sort_values(by=['matchId', 'playerId', 'intervalo'])

    print(f"2. Calculando Momentum Rate (Diferença de '{col_base}')...")
    # Agrupa por partida e jogador para não misturar dados
    # Calcula a diferença entre a linha atual e a anterior
    # fillna(0.0) define o momentum do primeiro intervalo como 0
    df['momentum_rate'] = df.groupby(['matchId', 'playerId'])[col_base].diff().fillna(0.0)

    print(f"3. Salvando arquivo atualizado em: {FILE_OUTPUT}")
    df.to_csv(FILE_OUTPUT, index=False)
    
    print("\n--- Concluído! Amostra do novo Momentum: ---")
    print(df[['matchId', 'playerId', 'intervalo', col_base, 'momentum_rate']].head(10).to_string(index=False))

if __name__ == "__main__":
    recalcular_momentum()