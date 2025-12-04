import pandas as pd
import os

def limpar_periodos_inativos(df, inactivity_threshold=2):
    """
    Limpa um DataFrame de intervalos de jogo, removendo períodos em que o jogador
    não estava em campo.

    A lógica segue 3 passos para cada jogador em cada partida:
    1. Define "atividade" com base em colunas de score ou eventos.
    2. Encontra o PRIMEIRO e o ÚLTIMO intervalo de atividade. O bloco entre
       eles é considerado o período de atuação. Isso remove fatias
       antes da entrada e após a saída inicial.
    3. Dentro desse bloco, procura por um período longo de INATIVIDADE
       (ex: > 10-15 min) e corta o restante, assumindo ser uma substituição.

    Args:
        df (pd.DataFrame): DataFrame com MultiIndex (matchId, playerId, teamId, intervalo).
        inactivity_threshold (int): Número de fatias inativas consecutivas
                                    (ex: 2 fatias = 10 min) para considerar
                                    uma substituição interna. O corte ocorre
                                    se a inatividade for MAIOR que este valor.

    Returns:
        pd.DataFrame: DataFrame limpo, com o mesmo MultiIndex.
    """
    
    # Colunas que indicam que o jogador estava ativo
    # ATUALIZADO: para corresponder às colunas do seu CSV
    activity_cols = [
        'score_tecnico_fatia',
        'score_rede_fatia',
        'playerank_fatia_raw' # Usamos o playerank_fatia_raw como indicador de atividade
    ]
    
    df_reset = df.reset_index()
    existing_cols = set(df_reset.columns)
    
    activity_cols = [c for c in activity_cols if c in existing_cols]
    
    if not activity_cols:
        missing_activity_cols = set(activity_cols) - existing_cols
        print(f"Aviso: Nenhuma coluna de atividade ({missing_activity_cols}) encontrada. Retornando DF original.")
        return df

    # 1. Indicador de participação real no intervalo
    df_reset['played_interval'] = (df_reset[activity_cols].sum(axis=1) != 0)

    cleaned_subs = []

    # Processa cada jogador individualmente
    group_cols = ['matchId', 'playerId', 'teamId']
    
    if not all(c in df_reset.columns for c in group_cols):
        print(f"Erro: O DataFrame precisa ter as colunas {group_cols} para processar.")
        print(f"Colunas encontradas no DF após reset: {list(df_reset.columns)}")
        return df

    total_groups = len(df_reset.groupby(group_cols, sort=False))
    print(f"Processando {total_groups} grupos de jogador/partida...")

    for i, (_, sub) in enumerate(df_reset.groupby(group_cols, sort=False)):
        
        if (i + 1) % 500 == 0:
            print(f"  ...processado {i+1} / {total_groups} grupos...")

        # ==================================================================
        # === INÍCIO DA ALTERAÇÃO: EXCEÇÃO PARA GOLEIROS ===
        # ==================================================================
        try:
            position = sub['player_position'].iloc[0]
        except (KeyError, IndexError):
            position = 'Desconhecido'

        # Se for Goleiro (GK), pula a limpeza e adiciona o 'sub' original
        if position == 'Goleiro':
            cleaned_subs.append(sub)
            continue # Pula para o próximo jogador
        # ==================================================================
        # === FIM DA ALTERAÇÃO ===
        # ==================================================================

        sub = sub.sort_values('intervalo')
        active_positions = sub.index[sub['played_interval']]

        if len(active_positions) == 0:
            continue

        first_active_idx = active_positions.min()
        last_active_idx = active_positions.max()

        sub = sub.loc[first_active_idx:last_active_idx].copy() 

        is_inactive = sub['played_interval'].eq(False)
        inactive_groups = is_inactive.ne(is_inactive.shift()).cumsum()
        group_sizes = sub.groupby(inactive_groups)['played_interval'].transform('size')
        long_inactive_runs = is_inactive & (group_sizes > inactivity_threshold)

        if long_inactive_runs.any():
            cut_index = long_inactive_runs.idxmax() 
            cut_row_index = sub.loc[cut_index].name
            
            # Encontra a posição do índice de corte
            first_cut_index_pos = sub.index.get_loc(cut_row_index)
            if first_cut_index_pos > 0:
                 # Pega o índice real ANTES do corte começar
                safe_cut_loc = sub.index[first_cut_index_pos - 1]
                sub = sub.loc[:safe_cut_loc]
            else:
                # O corte é no primeiro item, esvazia o sub
                sub = sub.iloc[0:0]


        cleaned_subs.append(sub)

    if not cleaned_subs:
        print("Aviso: Nenhum dado restante após a limpeza.")
        return df.iloc[0:0]

    df_clean = pd.concat(cleaned_subs, ignore_index=True)
    df_clean = df_clean.drop(columns=['played_interval'], errors='ignore')
    
    index_cols = ['matchId', 'playerId', 'teamId', 'intervalo']
    index_cols = [c for c in df_clean.columns if c in index_cols]
    
    # Assegura que o índice existe antes de setar
    if index_cols:
        return df_clean.set_index(index_cols)
    else:
        print("Erro: Colunas de índice não encontradas no DF limpo.")
        return df_clean

# --- Bloco Principal de Execução ---

if __name__ == "__main__":
    
    ARQUIVO_ENTRADA = 'playerank_enriquecido.csv'
    ARQUIVO_SAIDA = 'playerank_final.csv'
    # As colunas que o script PRECISA ter
    COLUNAS_INDICE = ['matchId', 'playerId', 'teamId', 'intervalo']
    COLUNAS_NECESSARIAS = ['matchId', 'playerId', 'teamId', 'Tempo_Partida', 'player_position'] # Adicionado 'player_position'

    print("--- Iniciando Script de Limpeza de Períodos Inativos (v3 - GK Ignorados) ---")

    if not os.path.exists(ARQUIVO_ENTRADA):
        print(f"Erro: Arquivo '{ARQUIVO_ENTRADA}' não encontrado.")
    else:
        try:
            print(f"Lendo arquivo '{ARQUIVO_ENTRADA}'...")
            
            # --- ATUALIZAÇÃO IMPORTANTE ---
            # Tenta ler como CSV (vírgula), se falhar, tenta com (ponto e vírgula)
            df = None
            try:
                # Tentar 1: CSV padrão (vírgula)
                df = pd.read_csv(ARQUIVO_ENTRADA, low_memory=False)
                print("Detectado separador de VÍRGULA.")
            except Exception:
                # Se falhar, não faz nada, deixa o próximo try
                pass

            # Se a leitura com vírgula produziu poucas colunas, 
            # provavelmente é ponto e vírgula.
            if df is None or len(df.columns) < 5:
                 print(f"Leitura com vírgula falhou ou detectou poucas colunas ({len(df.columns)}).")
                 print("Tentando ler com separador de PONTO E VÍRGULA (';')...")
                 try:
                     df = pd.read_csv(ARQUIVO_ENTRADA, sep=';', low_memory=False)
                     print("Lido com sucesso usando separador de PONTO E VÍRGULA.")
                 except Exception as e_semicolon:
                     print(f"Leitura com ponto e vírgula também falhou: {e_semicolon}")
                     print("ERRO CRÍTICO: Não foi possível ler o arquivo. Verifique se ele é um CSV válido.")
                     raise e_semicolon
            
            if df is None:
                raise ValueError("DataFrame não foi carregado.")

            print(f"Leitura concluída. Colunas encontradas: {list(df.columns)}")

            # --- 2. Preparação do DataFrame ---
            
            # Verifica se as colunas base existem
            if not all(c in df.columns for c in COLUNAS_NECESSARIAS):
                missing_cols = [c for c in COLUNAS_NECESSARIAS if c not in df.columns]
                print(f"Erro Crítico: Colunas essenciais estão faltando no CSV: {missing_cols}")
                print("Verifique se o nome das colunas no arquivo está EXATAMENTE correto.")
                raise ValueError(f"Colunas faltando: {missing_cols}")

            print("Coluna 'Tempo_Partida' encontrada. Criando 'intervalo' numérico...")
            try:
                # Converte "5.0 min" -> 5.0 -> 0 (para 0-based index)
                # (5.0 / 5) - 1 = 0
                # (10.0 / 5) - 1 = 1
                df['intervalo'] = (df['Tempo_Partida'].str.replace(' min', '', regex=False).astype(float) / 5 - 1).astype(int)
                print("Coluna 'intervalo' 0-based criada com sucesso.")
            except Exception as e:
                print(f"Erro crítico ao converter 'Tempo_Partida'. Verifique o formato da coluna. Erro: {e}")
                raise
            
            # Define o índice esperado pela função
            df = df.set_index(COLUNAS_INDICE)
            
            print("Iniciando limpeza de períodos inativos...")
            df_limpo = limpar_periodos_inativos(df)
            print("Limpeza concluída.")

            print(f"Salvando resultado em '{ARQUIVO_SAIDA}'...")
            # Salva como CSV (padrão vírgula) para consistência
            df_limpo.to_csv(ARQUIVO_SAIDA, sep=',') 
            print("--- Processo finalizado com sucesso! ---")

        except Exception as e:
            print(f"Ocorreu um erro inesperado: {e}")