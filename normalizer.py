import pandas as pd

# Carregar o arquivo que tem o problema
df = pd.read_csv("Dataset_limpo_final.csv") 

# A partir desta versão, todas as etapas já rotulam a fatia por seu minuto
# de ENCERRAMENTO. Este script é apenas uma validação sem alterações nos dados.
expected = (df['intervalo'].astype(int) + 1) * 5
actual = pd.to_numeric(df['Tempo_Partida'], errors='raise')
if not actual.eq(expected).all():
    raise ValueError("Fronteiras temporais inconsistentes: esperava Tempo_Partida=(intervalo+1)*5.")
print("Fronteiras temporais conferidas. Nenhuma coluna foi alterada.")