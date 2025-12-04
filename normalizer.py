import pandas as pd

# Carregar o arquivo que tem o problema
df = pd.read_csv("Dataset_limpo_final.csv") 

# 1. Adiciona 1 em todos os intervalos
# (intervalo -1 vira 0, 0 vira 1, 1 vira 2, etc.)
df['intervalo'] = df['intervalo'] + 1
print("Intervalos corrigidos.")
# 2. Adiciona 5 em todo Tempo_Partida
# (Tempo_Partida 0 vira 5, 5 vira 10, etc.)
# Assumindo que a coluna já existe. Se não, você a criaria.
# Se a coluna 'Tempo_Partida' não existir e você quiser criá-la
# a partir do *novo* 'intervalo':
# df['Tempo_Partida'] = df['intervalo'] * 5 
# (Ex: novo intervalo 1 * 5 = 5 min)

# Mas se 'Tempo_Partida' já existe e tem o 0, o código seria:
df['Tempo_Partida'] = df['Tempo_Partida'] + 5

# Salvar o arquivo corrigido
df.to_csv("Dataset_limpo_final.csv", index=False)
print("Tempo_Partida corrigido.")