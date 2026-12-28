"""
Canonizacao de marcacao LaTeX: duas expressoes que renderizam a mesma
imagem passam a ter a mesma representacao textual.

  1. macros sem efeito visual: \\left \\right e espacamento fino
  2. involucros de fonte: \\mbox{y} -> y ; \\operatorname{cos} -> \\cos
  3. sinonimos: \\lbrace -> \\{ ; \\neq -> \\ne
  4. chaves em torno de token unico: x ^ { 2 } -> x ^ 2

Cada passada volta ao nivel da string, porque a remocao de macros de
largura (\\mkern e afins) e feita por regex e pode se tornar aplicavel
somente depois que involucros e espacamentos foram removidos. O laco
roda ate ponto fixo, o que garante idempotencia.

Variantes com asterisco: \\operatorname* posiciona os limites embaixo do
operador em vez de ao lado, e \\hspace* impede que o espaco seja
descartado na quebra de linha. Nos dois casos o asterisco altera apenas a
composicao tipografica, nunca o significado matematico, e por isso e
absorvido aqui. Fora dessas posicoes o asterisco continua sendo
multiplicacao e nao e tocado.
"""
import re

TOKEN_RE = re.compile(r'\\[a-zA-Z]+|\\.|[^\s]')

# Macros de largura. Aceita a variante com asterisco e tanto o argumento
# solto (\\kern 3pt) quanto o argumento entre chaves (\\hspace*{1em}).
MKERN = re.compile(
    r'\\(?:mkern|kern|hspace|hskip)\s*\*?\s*'
    r'(?:\{[^{}]*\}'
    r'|(?:~|\\[,!;:>])*\s*[-+]?\s*[\d.]+\s*(?:m\s*u|p\s*t|e\s*m|e\s*x)?)'
)

MAX_PASSADAS = 20

INVISIVEIS = {r'\left', r'\right', r'\!', r'\,', r'\;', r'\:', r'\>', r'\ ', '~',
              r'\quad', r'\qquad', r'\thinspace', r'\negthinspace',
              r'\medspace', r'\thickspace', r'\enspace',
              r'\displaystyle', r'\textstyle', r'\limits', r'\nolimits',
              r'\mkern', r'\kern', r'\hspace', r'\hskip'}

INVOLUCRO = {r'\mbox', r'\text', r'\textrm', r'\textit', r'\textbf',
             r'\mathrm', r'\mathit', r'\mathbf', r'\mathnormal', r'\mathsf',
             r'\operatorname', r'\rm', r'\it', r'\bf', r'\mathop'}

# Involucros que admitem variante com asterisco. Restrito de proposito:
# em \mathrm * x o asterisco seria multiplicacao e precisa sobreviver.
COM_ESTRELA = {r'\operatorname', r'\mathop'}

FUNCOES = {'sin', 'cos', 'tan', 'cot', 'sec', 'csc',
           'sinh', 'cosh', 'tanh', 'coth',
           'arcsin', 'arccos', 'arctan',
           'log', 'ln', 'lg', 'exp', 'lim', 'liminf', 'limsup',
           'max', 'min', 'sup', 'inf', 'det', 'dim', 'deg',
           'gcd', 'ker', 'hom', 'arg', 'Pr'}

SINONIMO = {r'\lbrace': r'\{', r'\rbrace': r'\}',
            r'\lbrack': '[', r'\rbrack': ']',
            r'\vert': '|', r'\mid': '|', r'\ast': '*',
            r'\leq': r'\le', r'\geq': r'\ge', r'\neq': r'\ne',
            r'\rightarrow': r'\to', r'\longrightarrow': r'\to',
            r'\dotsc': r'\dots', r'\ldots': r'\dots', r'\cdots': r'\dots'}


def _resolver_involucros(ts):
    saida, i = [], 0
    while i < len(ts):
        if ts[i] in INVOLUCRO:
            # Pula o asterisco da variante, quando a macro admite uma.
            j = i + 1
            if ts[i] in COM_ESTRELA:
                while j < len(ts) and ts[j] == '*':
                    j += 1

            if j < len(ts) and ts[j] == '{':
                k, prof, corpo = j + 1, 1, []
                while k < len(ts):
                    t = ts[k]
                    if t == '{':
                        prof += 1
                    elif t == '}':
                        prof -= 1
                        if prof == 0:
                            break
                    corpo.append(t)
                    k += 1
                nome = ''.join(corpo)
                if nome in FUNCOES:
                    saida.append('\\' + nome)
                else:
                    saida.extend(corpo)
                i = k + 1
            else:
                # Macro sem argumento entre chaves. Descarta a macro e os
                # asteriscos colados nela; o resto do fluxo segue normal.
                i = j
        else:
            saida.append(ts[i])
            i += 1
    return saida


def _chaves_unitarias(ts):
    mudou = True
    while mudou:
        mudou = False
        saida, i = [], 0
        while i < len(ts):
            if (ts[i] == '{' and i + 2 < len(ts) and ts[i + 2] == '}'
                    and ts[i + 1] not in ('{', '}')):
                saida.append(ts[i + 1])
                i += 3
                mudou = True
            else:
                saida.append(ts[i])
                i += 1
        ts = saida
    return ts


def _passada(s):
    """Uma passada completa, de string para string."""
    ts = TOKEN_RE.findall(MKERN.sub(' ', s))
    ts = [t for t in ts if t not in INVISIVEIS]
    ts = _resolver_involucros(ts)
    ts = [SINONIMO.get(t, t) for t in ts]
    return ' '.join(_chaves_unitarias(ts))


def canonizar(s):
    """Forma canonica, tokens separados por espaco, iterada ate ponto fixo."""
    atual = s or ''
    for _ in range(MAX_PASSADAS):
        novo = _passada(atual)
        if novo == atual:
            break
        atual = novo
    return atual


def tokens(s):
    """Lista de tokens canonicos."""
    return TOKEN_RE.findall(canonizar(s))


def para_cer(s):
    """Forma canonica sem espacos, para distancia de edicao."""
    return ''.join(tokens(s))
