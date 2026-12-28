# Pipeline de reprodução

Código do trabalho **Reconhecimento e Resolução Simbólica de Expressões
Matemáticas: Uma Abordagem Baseada em Fine-Tuning de um Modelo de OCR via
Low-Rank Adaptation (LoRA)**, separado em notebooks por propósito.

Everson Vinicius Soares do Nascimento
Universidade Federal de Alagoas, Campus Arapiraca, Unidade Penedo
Orientador: Prof. Dr. André Magno Costa de Araújo

---

## Ordem de execução

Os notebooks são numerados na ordem em que devem rodar. Cada um declara no
primeiro bloco o que consome e o que produz, e nenhum depende de estado deixado
na memória por outro: tudo o que atravessa a fronteira entre eles passa por
arquivo.

| # | Notebook | Produz | Tempo | GPU |
|---|---|---|---|---|
| 00 | `00_ambiente_e_dados_brutos` | `/content/datasets/` | 15 min | — |
| 01 | `01_preparar_dataset` | `dataset_final/` com 20.000 exemplos | 25 min | — |
| 02 | `02_canonizacao_e_dataset_canonico` | `canonizar.py`, `dataset_final_canon/` | 5 min | — |
| 03 | `03_treinar_experimento_1` | adaptador do experimento 1 | 2 h 11 min | sim |
| 04 | `04_treinar_experimento_2_canonizado` | adaptador do experimento 2 | 2 h 11 min | sim |
| 05 | `05_fundir_e_inferir` | `pred_base`, `pred_ft`, `pred_ft_canon` | 1 h 40 min | sim |
| 06 | `06_metricas_principais` | `metricas_final.json`, `laboratorio_estatistica.csv`, `analise_por_fonte.json` | 3 min | — |
| 07 | `07_avaliacao_end_to_end_sympy` | `avaliacao_e2e.json` | 20 min | — |
| 08 | `08_comparacao_com_ocr_generico` | `comparacao_ocr.json` | 40 min | — |
| 09 | `09_experimento_3_curva_de_escala` | `tabela_escala.json` | 5 h 15 min | sim |
| 10 | `10_analises_e_verificacoes` | `tabela_estratificada.tex` e as triagens | 10 min | — |
| 11 | `11_figuras_do_trabalho` | `curvas-perda.pdf`, `curva-escala.pdf`, `figuras_erros/` | 5 min | — |
| 12 | `12_backup_e_restauracao` | backup no Drive e `restaurar_sessao.py` | 10 min | — |

Somando, cerca de 13 horas, das quais 11 e meia são GPU.

O notebook 12 é transversal: rode a célula de backup depois de cada etapa cara,
não apenas no fim.

### Caminhos mais curtos

Para reproduzir só as métricas, partindo das predições já publicadas: notebooks
06, 07, 10 e 11. Não precisa de GPU e leva menos de uma hora.

Para reproduzir só os experimentos 1 e 2, sem a curva de escala: 00 a 08.

Para reproduzir só a curva de escala, partindo do conjunto já montado: 09.

---

## Ambiente

| Item | Valor exigido |
|---|---|
| Plataforma | Google Colab Pro+ |
| GPU | NVIDIA A100, 40 GB, `compute capability` 8.0 |
| Python | 3.13 |
| `ms-swift` | 4.5.3 |
| `transformers` | 5.16.1 |
| `peft` | 0.20.0 |
| `antlr4-python3-runtime` | 4.11 |
| `torchao` | desinstalado |

As três últimas linhas são as que mais derrubam reproduções:

**`torchao` precisa ser desinstalado.** A versão que o `ms-swift 4.5.3` arrasta
conflita com o PyTorch do Colab e quebra a importação do `swift` com
`AttributeError: module 'torch' has no attribute '_dynamo'`. Os notebooks que
treinam já fazem a desinstalação.

**`antlr4-python3-runtime` precisa ser exatamente 4.11.** O analisador de LaTeX do
SymPy falha na importação com a 4.13, que é o que o `pip` instala por padrão.

**`compute capability` 8.0 ou superior.** O treino usa `bfloat16`. Em uma T4,
cuja capacidade é 7.5, o notebook 00 interrompe de propósito: treinar em
`float16` daria resultados diferentes dos relatados.

Para instalar fora do Colab, use `requirements.txt`, que fixa as versões.

---

## Estrutura esperada no Google Drive

Antes de começar, `/content/drive/MyDrive/TCC/datasets_raw/` precisa conter:

```
datasets_raw/
├── CROHME_full_v2.zip        pacote TC11 da competição CROHME
├── HME100K_train.zip         zip contendo outro zip, com as imagens
└── im2latex-100k/            arquivos parquet
```

Ao final, o Drive terá:

```
TCC/
├── datasets_raw/              pacotes de origem
├── dataset_final.tar          imagens renderizadas
├── datasets_escala.tar.gz     arquivos jsonl de todas as partições
├── adaptador_exp1/            adaptador LoRA, 29 MB
├── modelo_final_canon/        modelo fundido do experimento 2, 1,07 GB
├── escala/                    três treinos da curva de escala
├── scripts/                   os quinze scripts
├── pred_*.jsonl               predições
├── trajetoria_*.csv           curvas de perda
├── metricas_final.json        métricas principais
├── laboratorio_estatistica.csv   tabela por item, 2.000 linhas
├── analise_por_fonte.json     McNemar e intervalos de confiança
├── comparacao_ocr.json        Tesseract e EasyOCR
└── restaurar_sessao.py        remonta a sessão em um Colab limpo
```

---

## Resultados esperados

Se a reprodução estiver correta, estes são os números que devem sair. Divergência
em qualquer um deles indica problema em alguma etapa anterior.

### Conjunto de dados, notebook 01

20.000 expressões no total, divididas em 16.000 de treino, 2.000 de validação e
2.000 de teste. Por fonte: im2latex 10.000, CROHME 8.552, HME100K 1.448. A
filtragem do CROHME vai de 125.968 arquivos para 8.836 e depois para 8.552 após
deduplicação.

### Métricas principais, notebook 06

| Métrica | Base | Experimento 1 | Experimento 2 |
|---|---|---|---|
| Taxa de erro de caractere | 53,07% | 13,24% | 12,29% |
| Correspondência exata | 0,00% | 54,50% | 54,15% |
| Ponta a ponta | 0,00% | 63,96% | 63,66% |
| Saídas analisáveis | 2,71% | 96,81% | 96,39% |
| Colapso de geração | 36,85% | 1,95% | 1,75% |

Por fonte, experimento 1 contra experimento 2:

| Fonte | n | CER exp1 | CER exp2 | EM exp1 | EM exp2 |
|---|---|---|---|---|---|
| im2latex-100k | 1.000 | 4,30% | 4,20% | 64,60% | 63,00% |
| HME100K | 165 | 6,72% | 8,62% | 69,70% | 63,03% |
| CROHME | 835 | 25,22% | 22,70% | 39,40% | 41,80% |

### Testes estatísticos, notebook 06

| Recorte | Discordantes | p de McNemar | IC 95% da diferença de CER |
|---|---|---|---|
| TODAS | 118 contra 111 | 0,6918 | de −1,66 a −0,25 p.p. |
| CROHME | | 0,0901 | de −4,14 a −0,90 p.p. |
| HME100K | 15 contra 4 | 0,0192 | de +0,29 a +3,79 p.p. |
| im2latex-100k | | 0,1011 | de −0,53 a +0,27 p.p. |

Limiar de Bonferroni para três testes: 0,0167.

### Profundidade de aninhamento, notebook 10

CROHME 2,25, HME100K 1,68, im2latex-100k 2,72.

### Curva de escala, notebook 09

| Recorte | 4.000 | 8.000 | 16.000 |
|---|---|---|---|
| TODAS | 19,86% | 16,49% | 13,16% |
| CROHME | 40,22% | 32,92% | 25,33% |
| im2latex-100k | 4,99% | 4,45% | 4,07% |
| HME100K | 7,02% | 6,28% | 6,70% |

### Comparação com OCR genérico, notebook 08

Sobre 500 imagens, sendo 209 do CROHME, 41 do HME100K e 250 do im2latex:

| Sistema | CER LaTeX | CER alfanumérico | Correspondência exata | Ponta a ponta |
|---|---|---|---|---|
| GOT-OCR 2.0 com LoRA | 12,84% | 13,57% | 50,80% | 61,79% |
| Tesseract 5 | 84,58% | 83,90% | 0,40% | 0,94% |
| EasyOCR | 83,01% | 77,74% | 0,00% | 0,71% |

### Estabilidade numérica, notebook 10

Duas execuções da mesma configuração com 22 dias de intervalo: taxa de erro
13,24% contra 13,16%, correspondência exata 54,50% contra 54,80%, colapso 1,95%
contra 2,05%, perda final 0,11310 contra 0,11257, tempo 2h11m24s contra 2h11m33s,
pico de memória 30,06 GiB nas duas, 7,5694M parâmetros treináveis nas duas. Sobre
151 pontos de trajetória, diferença máxima de 0,0014 e média de 0,00026, com 150
dos 151 dentro de 0,001.

---

## O que mudou em relação ao notebook original

O notebook de onde este pipeline veio tinha 219 células e foi escrito ao longo da
pesquisa, com diagnósticos, tentativas abandonadas e recuperações de sessão
intercaladas ao caminho principal. Estas são as mudanças feitas ao separá-lo.

**Identificadores de execução deixaram de ser fixos.** Seis células tinham o
caminho `v0-20261013-132713` escrito no código, que é o nome que o `ms-swift` deu
à pasta daquela execução específica. Qualquer reexecução falharia. Agora a pasta
é descoberta pela data de modificação e o ponto de verificação pelo maior número
de passo com adaptador presente.

**As correções de rótulo saíram do fim e foram para o lugar certo.** A remoção
dos cifrões vazados do CROHME e a retokenização apareciam como remendo depois da
geração do conjunto. Agora formam uma etapa de normalização logo após a geração,
seguida de uma conferência que falha se algum rótulo ainda mudar ao ser
tokenizado de novo. O resultado é byte a byte o mesmo.

**Os hiperparâmetros passaram a ser conferidos.** Os comandos de treino dos
experimentos 1 e 2 passam parte dos argumentos e deixam o restante no padrão da
biblioteca. Os comandos foram mantidos exatamente como estavam, porque foram eles
que produziram os resultados, mas cada um ganhou uma célula que lê o `args.json`
gravado pela execução e compara 33 campos críticos contra os valores documentados
no trabalho, interrompendo se algum divergir. Isso protege contra uma versão
futura do `ms-swift` que mude um padrão em silêncio.

**A tabela por item passou a ser construída aqui.** O arquivo
`laboratorio_estatistica.csv`, que sustenta todos os testes estatísticos e todas
as estratificações, vinha de outra sessão e não tinha produtor no notebook. Agora
o notebook 06 o constrói a partir das predições, com o cálculo de cada coluna
explícito.

**Os testes estatísticos por fonte foram reunidos em um script.** O McNemar
agregado estava no notebook, a análise por fonte não. Os dois agora estão no
notebook 06, com os valores publicados ao lado para conferência. A implementação
reproduz exatamente os p-valores do trabalho: 0,6918 no agregado e 0,0192 no
HME100K.

**A inferência passou a ser explicitamente determinística.** As chamadas agora
passam `--temperature 0` e `--seed 42`. O comportamento é o mesmo de antes, que
já era busca gulosa por padrão, mas agora está declarado, o que importa porque é
disso que depende o pareamento do teste de McNemar.

**O ambiente passou a ser registrado.** Cada treino grava um `ambiente.json` com
as versões de `ms-swift`, `transformers`, `peft`, `torch` e CUDA, mais o modelo e
a capacidade da GPU. O trabalho relata duas execuções separadas por 22 dias sem
ter registro automático do ambiente de cada uma, e essa lacuna fica fechada.

### Células deixadas de lado

Das 138 células de código do original, 67 foram transplantadas ou reescritas e 71
ficaram de fora, nestas categorias:

**Introspecção da biblioteca (células 139, 141, 147, 149, 151, 163).** Despejos
de `--help` e inspeção de `dataclasses` para descobrir os nomes das opções do
`ms-swift`. Duas delas estavam marcadas no original como "apagar depois".

**Localização de arquivos (células 66, 177, 180, 187, 195, 204, 208).** Chamadas
de `find` e `ls` para achar arquivos durante o trabalho. Os caminhos agora são
constantes declaradas.

**Análise exploratória superada (células 45, 47, 50, 51, 52).** A progressão de
métricas que levou à função de canonização. O resultado dela é o `canonizar.py`,
que está no notebook 02. A quantificação do ruído de espaçamento, que é a parte
que gerou número para o texto, foi preservada no notebook 10.

**Recuperação de sessão (células 67 a 74, 87, 96, 113, 118 a 134).** Remontagens
de sessão feitas depois de quedas do Colab. A função delas está consolidada no
`restaurar_sessao.py` do notebook 12.

**Cópias avulsas para o Drive (células 42, 78, 93, 100, 103, 110, 112).** Cópias
pontuais, agora reunidas nas células de backup de cada notebook.

**Diagnósticos pontuais (células 18, 32, 54, 57, 59, 61, 64, 68, 69, 70, 89 em
parte, 181, 186, 201, 202, 203, 209).** Verificações usadas uma vez durante a
pesquisa.

**Código morto (célula 14).** Inteiramente comentada.

Nenhuma célula que corrigia bug ou inconsistência de célula anterior foi
descartada: as duas que faziam isso, a remoção dos cifrões e a retokenização,
estão incorporadas ao notebook 01.

---

## Erros mais prováveis ao reproduzir

**`AttributeError: module 'torch' has no attribute '_dynamo'`** ao importar o
`swift`. O `torchao` não foi desinstalado. Rode `pip uninstall -y torchao` e
reinicie o ambiente de execução.

**`ImportError` no `parse_latex` do SymPy.** Versão errada do ANTLR. Rode
`pip install "antlr4-python3-runtime==4.11"`.

**Falta de memória por volta do passo 900.** Faltou
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` no comando de treino. Ele já
está nos comandos deste pipeline; se você reescreveu o comando, recoloque.

**Metade das imagens não encontrada depois de restaurar a sessão.** O HME100K vem
compactado dentro de outro arquivo compactado e, após extraído, a estrutura de
pastas não bate com os caminhos dos `jsonl`. O `restaurar_sessao.py` cria o
vínculo simbólico que reconcilia as duas, e essa etapa precisa rodar antes de
qualquer inferência.

**`AssertionError` na conferência do notebook 01.** Algum rótulo ainda muda ao
ser tokenizado de novo. Não treine: o conjunto não está estável e os números não
serão reproduzíveis. Rode a célula de normalização mais uma vez e confira de
novo.

**Divergência na célula de conferência de hiperparâmetros.** A sua versão do
`ms-swift` resolve algum padrão de forma diferente. A mensagem nomeia o campo
divergente. Passe aquele valor de forma explícita no comando de treino.
