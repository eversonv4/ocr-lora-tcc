"""
Resolucao simbolica com SymPy, isolada em um processo separado.

Por que um processo e nao uma thread: `simplify` e `solve` sao Python puro
e seguram o GIL, entao uma expressao patologica numa thread travaria o
servidor inteiro, e um timeout de thread nao interrompe o calculo. Com um
processo dedicado, o timeout termina o processo e um novo sobe no lugar.

As duas adaptacoes de parsing sao as mesmas da avaliacao do TCC:
  - chaves reinseridas nos argumentos, porque a gramatica ANTLR rejeita
    `\\frac 1 2`;
  - digitos vizinhos concatenados, para que `1 8 . 7 5` vire 18.75, mas com
    o espaco preservado nos demais casos, senao `x y` viraria o simbolo `xy`.
"""
import multiprocessing as mp
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import canonizar as C

TOKEN_RE = re.compile(r'\\[a-zA-Z]+|\\.|[^\s]')
ARIDADE = {'^': 1, '_': 1, r'\frac': 2, r'\sqrt': 1, r'\binom': 2,
           r'\overline': 1, r'\underline': 1, r'\hat': 1, r'\tilde': 1,
           r'\bar': 1, r'\vec': 1, r'\dot': 1, r'\ddot': 1}
DIGITO = set('0123456789.')


def _grupo(ts, i):
    if i >= len(ts):
        return [], i
    if ts[i] != '{':
        return ['{', ts[i], '}'], i + 1
    prof, j, saida = 0, i, []
    while j < len(ts):
        if ts[j] == '{':
            prof += 1
        elif ts[j] == '}':
            prof -= 1
            saida.append(ts[j])
            j += 1
            if prof == 0:
                return saida, j
            continue
        saida.append(ts[j])
        j += 1
    return saida, j


def rebracear(s):
    """Reinsere chaves nos argumentos: \\frac 1 2 -> \\frac{1}{2}."""
    ts = TOKEN_RE.findall(s or '')
    saida, i = [], 0
    while i < len(ts):
        t = ts[i]
        saida.append(t)
        i += 1
        for _ in range(ARIDADE.get(t, 0)):
            g, i = _grupo(ts, i)
            saida.extend(g)
    return ''.join(saida)


def _juntar(ts):
    saida = []
    for t in ts:
        if (saida and saida[-1] and saida[-1][-1] in DIGITO
                and t and t[0] in DIGITO):
            saida.append(t)
        else:
            if saida:
                saida.append(' ')
            saida.append(t)
    return ''.join(saida)


def para_sympy(s):
    """Forma pronta para o parse_latex."""
    return _juntar(TOKEN_RE.findall(rebracear(C.canonizar(s))))


# ---------------------------------------------------------------------------
# Processo trabalhador
# ---------------------------------------------------------------------------

def _trabalhador(pedidos, respostas):
    import warnings
    warnings.filterwarnings('ignore')
    from sympy import Eq, solve, pretty

    while True:
        latex = pedidos.get()
        if latex is None:
            return
        try:
            from sympy.parsing.latex import parse_latex
            texto = para_sympy(latex)
            obj = parse_latex(texto) if texto.strip() else None

            if obj is None:
                respostas.put({"interpretavel": False, "entrada_sympy": texto})
                continue

            r = {"interpretavel": True, "entrada_sympy": texto,
                 "sympy": str(obj), "sympy_formatado": pretty(obj, use_unicode=True)}

            if isinstance(obj, Eq):
                livres = sorted(obj.free_symbols, key=str)
                r["incognitas"] = [str(x) for x in livres]
                if len(livres) == 1:
                    sol = solve(obj, livres[0])
                    r["tipo"] = "equacao"
                    r["solucao"] = [str(x) for x in sol] if sol else []
                else:
                    r["tipo"] = "equacao_multivariada"
                    r["solucao"] = None
            else:
                r["tipo"] = "expressao"
                r["incognitas"] = sorted(str(x) for x in obj.free_symbols)
                r["solucao"] = str(obj.simplify())

            respostas.put(r)
        except Exception as e:
            respostas.put({"interpretavel": False,
                           "erro": f"{type(e).__name__}: {e}"})


class Resolvedor:
    """Mantem um processo trabalhador vivo e o reinicia quando estoura o tempo."""

    def __init__(self, limite_s):
        self.limite_s = limite_s
        self._ctx = mp.get_context("spawn")
        self._proc = None
        self._pedidos = None
        self._respostas = None

    def iniciar(self):
        self._pedidos = self._ctx.Queue()
        self._respostas = self._ctx.Queue()
        self._proc = self._ctx.Process(
            target=_trabalhador, args=(self._pedidos, self._respostas), daemon=True
        )
        self._proc.start()

    def parar(self):
        if self._proc and self._proc.is_alive():
            try:
                self._pedidos.put(None)
                self._proc.join(timeout=2)
            except Exception:
                pass
            if self._proc.is_alive():
                self._proc.terminate()
        self._proc = None

    def _reiniciar(self):
        if self._proc and self._proc.is_alive():
            self._proc.terminate()
            self._proc.join(timeout=2)
        self.iniciar()

    def resolver(self, latex):
        if self._proc is None or not self._proc.is_alive():
            self.iniciar()

        self._pedidos.put(latex)
        try:
            return self._respostas.get(timeout=self.limite_s)
        except Exception:
            # Estouro de tempo: mata o processo preso e sobe outro.
            self._reiniciar()
            return {"interpretavel": False,
                    "erro": f"tempo limite de {self.limite_s}s excedido"}
