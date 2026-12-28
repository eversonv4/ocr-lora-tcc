"""
Configuracao da API. Este e o unico arquivo que voce precisa editar.
"""

# ---------------------------------------------------------------------------
# QUAL MODELO USAR: troque para "exp1" ou "exp2" e reinicie o servidor.
#
#   exp1 = treinado com rotulos de convencao mista
#   exp2 = treinado com rotulos canonizados
# ---------------------------------------------------------------------------
MODELO = "exp1"

# Caminho de cada modelo fundido, baixado do Google Drive.
# Windows: use string crua (r"...") ou barras normais.
MODELOS = {
    "exp1": r"C:\Users\Everson\Documents\TCC\FastAPI\modelo_final",
    "exp2": r"C:\Users\Everson\Documents\TCC\FastAPI\modelo_final_canon",
}
# Linux/Mac: caminho normal.
# MODELOS = {
#     "exp1": "/c/Users/Everson/Documents/TCC/FastAPI/modelo_final",
#     "exp2": "/c/Users/Everson/Documents/TCC/FastAPI/modelo_final_canon",
# }

# "auto" escolhe GPU se houver, senao CPU. Force com "cuda" ou "cpu".
DISPOSITIVO = "auto"

# Teto de tokens gerados. 512 e o mesmo valor usado na avaliacao do TCC.
# Bater nesse teto e o principal indicador de colapso de geracao.
MAX_NEW_TOKENS = 512

# Limite de tempo, em segundos, para simplificacao e resolucao no SymPy.
# Sem isso, uma expressao patologica trava o servidor.
LIMITE_SYMPY_S = 3.0

# Porta do servidor.
PORTA = 8000
