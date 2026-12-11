# arxiv-topic-modelling

Pipeline para montar um corpus de artigos do arXiv (metadados, PDFs, texto e seções), extrair features de PLN e **comparar modelos de tópicos (NMF e LDA)** por área e por período.

O projeto é um trabalho exploratório de PLN. Um projeto-irmão com o corpus grande do OGB está em [arxiv-ogbn-topic-modeling](https://github.com/n-rosenthal/arxiv-ogbn-topic-modeling).

## Visão geral

```
arXiv (API)  ->  manifesto + banco SQLite  ->  download do PDF  ->  GROBID (TEI)
     ->  seções limpas e tokens (spaCy)  ->  BoW / TF-IDF  ->  NMF e LDA  ->  tópicos
```

- **Desenho experimental:** 8 categorias do arXiv (`cs.AI`, `cs.CL`, `cs.CV`, `cs.IR`, `cs.LG`, `cs.NE`, `math.OC`, `stat.ML`) × 7 intervalos de 4 anos (2001–2004 até 2025–2026), ou seja, 56 células. A lista está em `data/corpus/experiments/experiment_design.csv`, e a contagem de artigos por célula em `experiment_counts.csv`.
- **Banco como fila de trabalho:** o SQLite guarda metadados, estado de processamento e ponteiros para features. Cada execução retoma de onde a anterior parou e pode ser interrompida com Ctrl+C.
- **Reprocessamento barato:** o TEI do GROBID é guardado. Se mudar a limpeza, as stopwords ou a lematização, dá para refazer tokens sem PDF e sem GROBID (`--reprocess`).
- **Grafo de citações:** referências extraídas pelo GROBID e pelo Semantic Scholar alimentam um grafo (`data/graph/citation_edges.csv`) e uma expansão do corpus por *snowball*.

## Estrutura

| Caminho | Função |
|---|---|
| `src/pipe.py` | Ciclo por artigo: busca, download, extração com GROBID, limpeza e tokens |
| `src/Pipeline/Extraction/` | Download de PDFs e extratores (GROBID, PyMuPDF) |
| `src/Processing/` | Limpeza de texto científico e pré-processamento de PLN |
| `src/Features/TopicFeatures.py` | Bag-of-words e TF-IDF por artigo |
| `src/Topics/run_topics.py` | NMF (sobre TF-IDF) e LDA (sobre BoW), com coerência NPMI e NMI |
| `src/Graph/` | Citações e expansão do corpus (`snowball`) |
| `src/Storage/Database.py` | Camada SQLite (`papers`, `processing`, `paper_features`) |
| `examples/` | Scripts de coleta, download e ingestão do corpus |
| `data/` | Amostra pequena de dados e saídas (veja abaixo) |

## Como usar

Requer Python 3 e Docker (só para a extração de PDF).

```bash
pip install -r requirements.txt
# opcional, só para lematizar (use depois: python -m src.pipe --spacy-model en_core_web_sm)
python -m spacy download en_core_web_sm
```

**1. Metadados do corpus** (só metadados; não baixa PDFs):

```bash
python -m examples.orchestrate_experiments
```

**2. PDFs e texto.** Suba o GROBID e processe um lote pequeno antes de rodar tudo:

```bash
docker run --rm --init --ulimit core=0 -p 8070:8070 grobid/grobid:0.9.1-crf
curl -f http://localhost:8070/api/isalive     # health check

python -m src.pipe --limit 3                   # teste pequeno
python -m src.pipe --limit 500                 # lote
python -m src.pipe --download-only --limit 500 # só baixar PDFs
python -m src.pipe --reprocess                 # refaz limpeza/tokens a partir dos TEI salvos
```

O banco faz uma migração automática na primeira execução. Faça backup antes (`cp data/corpus/papers.db data/corpus/papers.db.bak`).

**3. Features e tópicos:**

```bash
python -m src.Features.TopicFeatures --min-df 5 --max-df 0.5
python -m src.Topics.run_topics --ks 10 20 30
```

As matrizes documento-tópico saem em `data/topics/{nmf,lda}_k{k}.npy`.

**4. Citações e expansão do corpus (opcional):**

```bash
python -m src.Graph.citations
python -m src.Graph.snowball --depth 1 --min-citations 2 --max-new 500 --dry-run
```

Defina `S2_API_KEY` para usar a chave do Semantic Scholar (opcional, recomendada). Depois do *snowball*, rode `python -m src.pipe` para baixar e extrair os artigos novos.

## Dados no repositório

Só há uma **amostra** em `data/` (alguns PDFs, textos e matrizes de exemplo, ~44 MB). O corpus completo não está versionado: `*.pdf`, `*.jsonl`, `*.npz`, `*.npy`, `*.sqlite3` e similares estão no `.gitignore` e, por isso, rodar o pipeline recria esses arquivos localmente.

## Limitações conhecidas

- `main.py` importa `src.Extractors.Downloader`, que não existe mais (o código foi movido para `src/Pipeline/Extraction/Download/`). Use os scripts de `examples/` e os módulos `python -m src.…` acima até corrigir o import.
- `examples/orchestrate_experiments.py` lê `config/experiments.json` por padrão, mas esse arquivo não está no repositório. Passe um arquivo próprio com `--config`.
- Não há testes automatizados do pipeline.

## Licença

Ainda não definida.
