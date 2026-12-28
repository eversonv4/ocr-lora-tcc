"""
Montagem do prompt do GOT-OCR 2.0, identica a usada no treinamento.

Por que este arquivo existe: o processador do transformers monta a entrada
a partir de `image_seq_length` declarado na configuracao do modelo, que vale
576. O treinamento usou 256 tokens de imagem, que e o numero que o codificador
visual realmente produz: imagem de 1024x1024 com patch 16 da 64x64 = 4096
posicoes, e os dois conv_upsampler de passo 2 reduzem para 32x32 e depois
16x16 = 256. Montar a entrada pelo caminho padrao usaria 576 e mediria
descasamento de template em vez de qualidade de reconhecimento.

A verificacao em `conferir_template` compara a sequencia montada com a
sequencia exata registrada no log de treinamento. Sao 291 tokens de prompt,
o mesmo numero que aparece no log como `[-100 * 291]` na mascara de rotulos.
"""

N_TOKENS_IMAGEM = 256

SISTEMA = ("        You should follow the instructions carefully "
           "and explain your answers in detail.")
PROMPT_OCR = "OCR with format: "

# Sequencia registrada no log de treinamento do TCC, usada como referencia.
PREFIXO_ESPERADO = [151644, 8948, 198, 286, 1446, 1265, 1795, 279, 11221,
                    15516, 323, 10339, 697, 11253, 304, 7716, 13, 151645,
                    198, 151644, 872, 198, 151857]
TOKEN_IMAGEM = 151859
SUFIXO_ESPERADO = [151858, 198, 93495, 448, 3561, 25, 220, 151645, 198,
                   151644, 77091, 198]
TOTAL_ESPERADO = len(PREFIXO_ESPERADO) + N_TOKENS_IMAGEM + len(SUFIXO_ESPERADO)


def montar_prompt():
    """Texto do prompt, com os marcadores de imagem ja expandidos."""
    img = "<img>" + "<imgpad>" * N_TOKENS_IMAGEM + "</img>"
    return (
        f"<|im_start|>system\n{SISTEMA}<|im_end|>\n"
        f"<|im_start|>user\n{img}\n{PROMPT_OCR}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def conferir_template(tokenizer):
    """Confere que o prompt tokeniza exatamente como no treinamento.

    Levanta RuntimeError com um diagnostico util se divergir, para que a
    falha apareca na inicializacao e nao numa requisicao.
    """
    ids = tokenizer(montar_prompt(), add_special_tokens=False)["input_ids"]
    esperado = PREFIXO_ESPERADO + [TOKEN_IMAGEM] * N_TOKENS_IMAGEM + SUFIXO_ESPERADO

    if len(ids) != TOTAL_ESPERADO:
        raise RuntimeError(
            f"Template divergente: o prompt gerou {len(ids)} tokens, "
            f"o treinamento usou {TOTAL_ESPERADO}. "
            f"Tokens de imagem encontrados: {ids.count(TOKEN_IMAGEM)}."
        )

    if ids != esperado:
        for k, (a, b) in enumerate(zip(ids, esperado)):
            if a != b:
                raise RuntimeError(
                    f"Template divergente na posicao {k}: gerado {a}, "
                    f"esperado {b}. Contexto gerado: {ids[max(0,k-4):k+5]}"
                )

    return len(ids)
