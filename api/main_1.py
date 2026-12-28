"""
API do TCC: reconhecimento de expressoes matematicas e resolucao simbolica.

Dois endpoints principais, separados de proposito. O /ocr devolve o LaTeX
que o modelo leu; o /resolver recebe LaTeX, nao imagem. Essa separacao
permite que o estudante confira e corrija a transcricao antes de resolver,
que e a mitigacao para o caso documentado no TCC em que o modelo leu o
fatorial `48!` como `48.1` e o resolvedor devolveria uma resposta errada
com total confianca.

Rodar:  uvicorn main:app --reload --workers 1
Doc:    http://127.0.0.1:8000/docs
"""
import io
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

import canonizar as C
import config
from motor import Motor
from resolver import Resolvedor

estado = {"motor": None, "resolvedor": None}


@asynccontextmanager
async def ciclo(app: FastAPI):
    caminho = config.MODELOS.get(config.MODELO)
    if caminho is None:
        raise RuntimeError(
            f"MODELO='{config.MODELO}' nao esta em MODELOS. "
            f"Opcoes: {list(config.MODELOS)}"
        )

    print(f"[api] carregando modelo '{config.MODELO}' de {caminho} ...")
    motor = Motor(caminho, config.DISPOSITIVO)
    print(f"[api] dispositivo={motor.dispositivo} dtype={motor.dtype}")
    print(f"[api] template conferido: {motor.n_tokens_prompt} tokens de prompt")

    # Teste de fumaca: uma imagem branca passa pelo modelo antes de abrir a porta.
    branca = Image.new("RGB", (320, 96), "white")
    r = motor.reconhecer(branca)
    print(f"[api] teste de fumaca ok em {r['tempo_ms']:.0f} ms")

    resolvedor = Resolvedor(config.LIMITE_SYMPY_S)
    resolvedor.iniciar()
    resolvedor.resolver("x + 1 = 2")          # aquece o import do SymPy
    print("[api] resolvedor pronto")

    estado["motor"] = motor
    estado["resolvedor"] = resolvedor
    yield
    resolvedor.parar()


app = FastAPI(
    title="OCR Matematico",
    description="Reconhecimento de expressoes matematicas em imagens e "
                "resolucao simbolica. TCC de Sistemas de Informacao, UFAL.",
    version="1.0.0",
    lifespan=ciclo,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Esquemas
# ---------------------------------------------------------------------------

class PedidoResolver(BaseModel):
    latex: str = Field(..., examples=["2 \\log ( n ) = \\log ( n ) ^ 2"])


class RespostaOCR(BaseModel):
    latex: str
    latex_canonico: str
    tokens_gerados: int
    suspeita_colapso: bool
    tempo_ms: float
    modelo: str


# ---------------------------------------------------------------------------
# Rotas
# ---------------------------------------------------------------------------

def _abrir(arquivo: bytes) -> Image.Image:
    try:
        return Image.open(io.BytesIO(arquivo))
    except UnidentifiedImageError:
        raise HTTPException(400, "Arquivo nao e uma imagem reconhecivel.")


@app.get("/saude")
def saude():
    m = estado["motor"]
    return {
        "ok": m is not None,
        "modelo": config.MODELO,
        "caminho": config.MODELOS.get(config.MODELO),
        "dispositivo": getattr(m, "dispositivo", None),
        "dtype": str(getattr(m, "dtype", None)),
        "tokens_prompt": getattr(m, "n_tokens_prompt", None),
        "max_new_tokens": config.MAX_NEW_TOKENS,
    }


@app.post("/ocr", response_model=RespostaOCR)
async def ocr(imagem: UploadFile = File(..., description="PNG ou JPEG da expressao")):
    """Le a expressao na imagem e devolve o LaTeX reconhecido."""
    return estado["motor"].reconhecer(_abrir(await imagem.read()))


@app.post("/resolver")
def rota_resolver(pedido: PedidoResolver):
    """Interpreta o LaTeX com o SymPy e resolve ou simplifica.

    Recebe LaTeX, nao imagem, de proposito: permite corrigir a transcricao
    antes de resolver.
    """
    if not pedido.latex.strip():
        raise HTTPException(400, "Campo 'latex' vazio.")
    r = estado["resolvedor"].resolver(pedido.latex)
    return {"latex": pedido.latex,
            "latex_canonico": C.canonizar(pedido.latex), **r}


@app.post("/ocr-e-resolver")
async def ocr_e_resolver(imagem: UploadFile = File(...)):
    """Caminho rapido: reconhece e resolve numa chamada so.

    Quando ha suspeita de colapso de geracao, a resolucao e pulada, porque
    resolver uma leitura sabidamente ruim produz uma resposta errada com
    aparencia de certeza.
    """
    rec = estado["motor"].reconhecer(_abrir(await imagem.read()))
    if rec["suspeita_colapso"]:
        return {**rec, "resolucao": None,
                "aviso": "leitura suspeita, resolucao nao executada"}
    return {**rec, "resolucao": estado["resolvedor"].resolver(rec["latex"])}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=config.PORTA, workers=1)
