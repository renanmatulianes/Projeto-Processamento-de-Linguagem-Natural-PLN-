# Classificacao de Documentos Juridicos com PLN

Projeto final da disciplina de Processamento de Linguagem Natural da Universidade Federal de Sao Carlos (UFSCar), campus Sorocaba. O trabalho implementa e compara abordagens de PLN para classificacao automatica de pecas juridicas em portugues.

## Autores

- Joao Augusto Luvizotto - RA 823078
- Pedro Andrade Dorighello - RA 824321
- Renan Matulianes Arnaldo - RA 824743

## Sobre o projeto

O objetivo e classificar documentos juridicos a partir do texto da coluna `Body`, gerando predicoes no formato de submissao `Id,Category`.

As classes consideradas pelo projeto sao:

| Categoria | Classe |
| --- | --- |
| `0` | Acordao |
| `1` | Agravo de Recurso Extraordinario |
| `2` | Despacho |
| `3` | Recurso Extraordinario |
| `4` | Sentenca |

O projeto inclui:

- limpeza e normalizacao de textos juridicos;
- tratamento de problemas de codificacao;
- analise exploratoria dos dados;
- modelos classicos com TF-IDF, SVM, regressao logistica, Naive Bayes e SGD;
- modelos neurais em PyTorch, como TextCNN e BiLSTM;
- experimentos com Transformers/BERTimbau;
- uso de contexto de paginas vizinhas;
- refinadores sequenciais e combinacoes por logits;
- geracao de arquivos de submissao.

## Estrutura

```text
.
+-- IMPLEMENTACAO/
|   +-- main.ipynb
|   +-- requirements.txt
|   +-- READ.ME
|   +-- figs/
|   +-- scripts/
|       +-- analise_exploratoria.py
|       +-- analise_resultados.py
|       +-- experimentos.py
|       +-- preprocessamento.py
|       +-- run_pipeline.py
|       +-- run_context_window_lexical.py
|       +-- run_learned_sequence_refiner.py
|       +-- run_sequence_calibration.py
|       +-- run_transformer_context_window.py
|       +-- run_cache_neighbor_bert_logits.py
|       +-- run_bert_neighbor_sequence_refiner.py
+-- RELATORIO/
    +-- Relatorio.pdf
    +-- Arquivos Latex.zip
```

O notebook `IMPLEMENTACAO/main.ipynb` e o ponto de entrada principal para reproducao do relatorio e dos experimentos.

## Dados esperados

Os scripts esperam os arquivos de dados na raiz do repositorio, um nivel acima de `IMPLEMENTACAO`:

```text
train.csv
test.csv
sample_submission.csv
```

Formato esperado:

- `train.csv`: colunas `Id`, `Body` e `Category`;
- `test.csv`: colunas `Id` e `Body`;
- `sample_submission.csv`: exemplo de submissao no formato `Id,Category`.

Os arquivos de dados nao estao necessariamente versionados neste repositorio. Caso eles sejam grandes ou tenham restricoes de distribuicao, mantenha-os fora do Git e copie-os localmente antes de executar os experimentos.

## Preparacao do ambiente

Entre na pasta de implementacao:

```powershell
cd IMPLEMENTACAO
```

Crie e ative um ambiente virtual:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Instale as dependencias:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Algumas rotinas opcionais usam spaCy para portugues:

```powershell
python -m spacy download pt_core_news_sm
```

## Execucao pelo notebook

Abra o arquivo:

```text
IMPLEMENTACAO/main.ipynb
```

Execute as celulas em ordem. O notebook possui flags para controlar experimentos mais pesados, por exemplo:

```python
EXECUTAR_MODELOS_PESADOS = True
EXECUTAR_VARIANTES_CARAS = False
EXECUTAR_KFOLD = False
```

Ajuste essas flags de acordo com os recursos disponiveis na maquina.

## Execucao pela linha de comando

Os comandos abaixo devem ser executados a partir da pasta `IMPLEMENTACAO`.

Pipeline rapido com modelos classicos:

```powershell
python scripts\run_pipeline.py
```

Modelo lexical com contexto de paginas vizinhas:

```powershell
python scripts\run_context_window_lexical.py --radius 2 --baseline legal_blend --context-mode strict
```

Refinador sequencial aprendido:

```powershell
python scripts\run_learned_sequence_refiner.py
```

Geracao de logits BERTimbau para paginas vizinhas:

```powershell
python scripts\run_cache_neighbor_bert_logits.py
```

Refinador sequencial baseado em logits BERTimbau vizinhos:

```powershell
python scripts\run_bert_neighbor_sequence_refiner.py
```

Todos os scripts executaveis aceitam `--help`:

```powershell
python scripts\run_bert_neighbor_sequence_refiner.py --help
```

## Saidas geradas

Por padrao, os experimentos salvam resultados em `IMPLEMENTACAO/outputs/`, incluindo:

- tabelas e graficos de analise exploratoria;
- metricas de validacao;
- matrizes de confusao e relatorios de classificacao;
- modelos treinados em `.joblib` ou checkpoints;
- caches de logits;
- arquivos de submissao em `outputs/submissions/`.

Entre os artefatos usados pelo notebook final estao:

```text
outputs/submissions/bert_neighbor_sequence_refiner.csv
outputs/submissions/context_window_legal_blend_r2_strict_clean.csv
outputs/submissions/learned_sequence_refiner.csv
outputs/bert_neighbor_sequence_refiner/
outputs/learned_sequence_refiner/
outputs/analise_resultados/cache_logits/
outputs/figs_notebook/
outputs/notebook_execucao/
```

## Relatorio

O relatorio final do trabalho esta disponivel em:

```text
RELATORIO/Relatorio.pdf
```

Os arquivos-fonte em LaTeX estao compactados em:

```text
RELATORIO/Arquivos Latex.zip
```

## Observacoes

- Os experimentos com Transformers podem exigir GPU e bastante espaco em disco para checkpoints e caches.
- O pipeline rapido (`run_pipeline.py`) e a forma mais simples de validar a instalacao.
- Os scripts usam caminhos relativos pensando na execucao a partir de `IMPLEMENTACAO`.
- Caso algum artefato em `outputs/` seja necessario para etapas avancadas, gere-o executando os scripts anteriores na ordem indicada no notebook ou no arquivo `IMPLEMENTACAO/READ.ME`.
