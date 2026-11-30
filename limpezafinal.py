import pandas as pd

# Defina o caminho do arquivo de entrada
# Certifique-se de que o arquivo CSV esteja no mesmo diretório
# ou forneça o caminho correto.
file_path = "playerank_final.csv"

# Defina o nome do arquivo de saída
output_file = "Dataset_limpo_final.csv"

try:
    # Carregar o arquivo
    df = pd.read_csv(file_path)

    print(f"--- Carregando dados de: {file_path} ---")

    # --- Início das Alterações ---

    # Garantir a ordem correta dos dados para cálculos cumulativos
    # Ordenamos por partida, jogador e depois pelo intervalo de tempo
    df = df.sort_values(by=['matchId', 'playerId', 'intervalo'])

    # 1. Ajustar 'Tempo_Partida'
    # A coluna 'Tempo_Partida' original é (intervalo * 5).
    # O pedido é somar 5 min (marcando o fim do intervalo).
    # Nova lógica: (intervalo * 5) + 5
    df['Tempo_Partida'] = (df['intervalo'] * 5) + 5
    print("Passo 1: 'Tempo_Partida' ajustado.")

    # 2. Ajustar 'minutes_played'
    # Deve ser o tempo cumulativo em campo (5, 10, 15...)
    # Agrupamos por partida e jogador, usamos cumcount() (que começa em 0) + 1,
    # e multiplicamos por 5.
    df['minutes_played'] = (df.groupby(['matchId', 'playerId']).cumcount() + 1) * 5
    print("Passo 2: 'minutes_played' recalculado.")

    # 3. Ajustar 'playerank_acumulativo_media' e percentis
    
    # 3a. Renomear a coluna
    df = df.rename(columns={'playerank_acumulativo_media': 'playerank_acumulativo_media_raw'})
    print("Passo 3a: Coluna renomeada para 'playerank_acumulativo_media_raw'.")

    # 3b. Recalcular 'playerank_acumulativo_media_raw'
    # Usamos transform() com expanding().mean() para aplicar a média cumulativa
    # (expansiva) dentro de cada grupo (partida/jogador).
    df['playerank_acumulativo_media_raw'] = df.groupby(['matchId', 'playerId'])['playerank_fatia_raw'] \
                                              .transform(lambda x: x.expanding().mean())
    print("Passo 3b: 'playerank_acumulativo_media_raw' recalculado como média expansiva.")

    # 3c. Recalcular os percentis POR PARTIDA, FATIA ENCERRADA e POSIÇÃO
    
    # Validação: exige posição real, para evitar grupos fictícios na normalização.
    if 'player_position' not in df.columns:
        raise KeyError("Coluna 'player_position' ausente: é necessária para normalizar por função.")

    # A metodologia PlayeRank normaliza o desempenho comparando jogadores
    # apenas com outros da mesma posição (GL, DF, MF, FW) na mesma fatia,
    # pois diferentes papéis em campo têm diferentes distribuições de desempenho.
    
    print("Passo 3c: Normalizando a fatia atual por partida, intervalo e posição...")

    def _rank_slice(x):
        if len(x) <= 1:
            return pd.Series(0.5, index=x.index)
        return x.rank(pct=True)

    # Apenas jogadores da mesma função e fatia; não utiliza fatias posteriores.
    df['playerank_fatia_percentil'] = (
        df.groupby(['matchId', 'intervalo', 'player_position'])['playerank_fatia_raw']
          .transform(_rank_slice)
    )

    # P_cum = média simples dos percentis normalizados de cada fatia concluída.
    # Não aplicar novo rank à média acumulada.
    df['playerank_acumulativo_media_percentil'] = (
        df.groupby(['matchId', 'playerId'])['playerank_fatia_percentil']
          .transform(lambda x: x.expanding().mean())
    )

    print("Passo 3c: P_cum calculado como média cumulativa dos percentis por fatia.")


    # --- Fim das Alterações ---

    # Salvar o DataFrame modificado em um novo arquivo CSV
    df.to_csv(output_file, index=False)

    print(f"\n--- Processamento Concluído ---")
    print(f"Arquivo modificado salvo como: {output_file}")
    print("\n--- Amostra dos Dados Modificados (head) ---")
    # Mostra as colunas relevantes, incluindo a 'position' usada no cálculo
    print(df[['matchId', 'playerId', 'player_position', 'Tempo_Partida', 'minutes_played', 'playerank_fatia_raw', 'playerank_acumulativo_media_raw', 'playerank_fatia_percentil', 'playerank_acumulativo_media_percentil']].head())


except FileNotFoundError:
    print(f"Erro: O arquivo '{file_path}' não foi encontrado.")
except Exception as e:
    print(f"Ocorreu um erro durante o processamento: {e}")