# API do TCC — OCR Matemático

Reconhecimento de expressões matemáticas em imagens e resolução simbólica.
Roda localmente, sem ms-swift, usando apenas `transformers`.

## 1. Baixar os modelos

Do Google Drive, em `MyDrive/TCC`, baixe as duas pastas inteiras:

```
modelo_final/         ->  experimento 1
modelo_final_canon/   ->  experimento 2
```

Cada uma tem cerca de 1,1 GB e contém `model.safetensors`, `config.json`,
`preprocessor_config.json`, `tokenizer.json` e os demais arquivos. Não
renomeie nada dentro delas.

Coloque onde preferir, por exemplo `C:\TCC\modelos\`.

## 2. Ambiente

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate
```

Instale o PyTorch primeiro, escolhendo a variante certa.

**Só CPU** (funciona em qualquer máquina, 3 a 6 segundos por imagem):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

**Com GPU NVIDIA** (menos de 1 segundo por imagem). Confira a versão de CUDA
recomendada em https://pytorch.org/get-started/locally/ e use o índice
correspondente, por exemplo:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

Se quiser usar a **GTX 1650**,
note que não existem mais rodas cu121 para torch 2.6 em diante, então troque para cu124:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

Depois o resto:

```bash
pip install -r requirements.txt
```

## 3. Escolher o modelo

Abra `config.py` e edite duas coisas:

```python
MODELO = "exp2"          # troque para "exp1" quando quiser o outro

MODELOS = {
    "exp1": r"C:\TCC\modelos\modelo_final",
    "exp2": r"C:\TCC\modelos\modelo_final_canon",
}
```

A troca exige reiniciar o servidor, porque o modelo é carregado uma única vez
na inicialização.

## 4. Rodar

```bash
uvicorn main:app --reload --host 0.0.0.0 --workers 1
```

Ou simplesmente `python main.py`.

O `--host 0.0.0.0` é necessário para aceitar conexões de outros dispositivos
na mesma rede (por exemplo, um celular rodando o app MathVision pelo Expo
Go). Sem isso, o servidor só aceita conexões da própria máquina
(`127.0.0.1`), e testes com `curl`/`/docs` localmente funcionam normalmente
mesmo que o celular não consiga se conectar.

Use **um único worker**. Cada worker carregaria sua própria cópia do modelo
na memória.

Na inicialização o servidor imprime quatro linhas. A terceira é a mais
importante:

```
[api] carregando modelo 'exp2' de C:\TCC\modelos\modelo_final_canon ...
[api] dispositivo=cuda dtype=torch.float16
[api] template conferido: 291 tokens de prompt
[api] teste de fumaca ok em 412 ms
[api] resolvedor pronto
```

Se o template divergir do usado no treinamento, o servidor **não sobe** e
mostra exatamente em qual posição divergiu.

## 5. Usar

Documentação interativa, com botão de upload: http://127.0.0.1:8000/docs

### Endpoints

| Método | Rota | Entrada | Devolve |
| --- | --- | --- | --- |
| `GET` | `/saude` | — | modelo carregado, dispositivo, dtype |
| `POST` | `/ocr` | imagem | LaTeX reconhecido |
| `POST` | `/resolver` | `{"latex": "..."}` | objeto SymPy e solução |
| `POST` | `/ocr-e-resolver` | imagem | os dois acima |

### Exemplos com curl

```bash
curl -X POST http://127.0.0.1:8000/ocr \
     -F "imagem=@equacao.png"
```

```bash
curl -X POST http://127.0.0.1:8000/resolver \
     -H "Content-Type: application/json" \
     -d "{\"latex\": \"2 \\\\log ( n ) = \\\\log ( n ) ^ 2\"}"
```

## 6. Por que dois endpoints separados

O `/resolver` recebe LaTeX, não imagem. Isso é deliberado.

Nos resultados do TCC há um caso em que o modelo leu `5 0 ! \cdot n = 4 8 !`
como `5 0 ! \cdot n = 4 8 . 1`, trocando o fatorial por um decimal. O SymPy
resolveria essa expressão sem hesitar e devolveria um número errado com
aparência de certeza. O resolvedor é determinístico e confiável, mas propaga
fielmente qualquer erro de reconhecimento que venha antes dele.

Separar os dois passos permite que a interface mostre a transcrição ao
estudante antes de resolver. A arquitetura da API implementa a mitigação
para a limitação identificada na avaliação.

O `/ocr-e-resolver` existe para o caminho rápido, e pula a resolução quando
há suspeita de colapso de geração.

## 7. O campo `suspeita_colapso`

Marca quando a leitura provavelmente falhou. Dois sinais: a geração bateu no
teto de 512 tokens, ou produziu uma sequência longa com diversidade de tokens
abaixo de 15%, que é a assinatura de laço de repetição. No conjunto de teste
isso ocorreu em 1,75% das amostras.

Numa ferramenta para estudante, avisar que a leitura falhou é melhor que
entregar lixo com confiança.

## 8. Arquivos

| Arquivo | Papel |
| --- | --- |
| `config.py` | único arquivo a editar: qual modelo, caminhos, limites |
| `template.py` | monta o prompt e confere contra a sequência do treinamento |
| `motor.py` | carrega o modelo e executa a inferência |
| `resolver.py` | SymPy em processo separado, com limite de tempo |
| `canonizar.py` | canonização de LaTeX, cópia da usada na avaliação |
| `main.py` | rotas FastAPI |

## 9. Problemas comuns

**`Template divergente`** na inicialização. A pasta do modelo não é uma das
geradas pela fusão do LoRA, ou o `tokenizer.json` foi substituído. Baixe a
pasta de novo do Drive, inteira.

**Lentidão em CPU.** Esperado: 3 a 6 segundos por imagem. O gargalo é o
codificador visual processando 1024×1024. Com GPU cai para menos de um
segundo.

**`CUDA out of memory`** numa placa pequena. Force `DISPOSITIVO = "cpu"` em
`config.py`. O modelo ocupa cerca de 1,2 GB em float16, mas a atenção do
codificador visual pede mais durante a passagem.

**Resposta vazia ou sem sentido.** Confira se a imagem tem a expressão
isolada, escura sobre fundo claro. O modelo foi treinado com uma expressão
por imagem, não com páginas inteiras.
