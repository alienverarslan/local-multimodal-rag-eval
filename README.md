# Local Multimodal RAG Evaluation

Benchmarking RAG architectures **fully locally** on a real, image-only financial PDF —
no external model APIs anywhere in the system. Everything runs on a single workstation
with open models served through [Ollama](https://github.com/ollama/ollama).

The corpus is a public earnings-presentation deck: a hard, chart-heavy PDF where the
numbers that matter are drawn *inside* the graphics rather than written as selectable
text. The question this project answers: **which RAG architecture reads a document like
this best, under a strict local-only constraint?**

## What it compares

Seven pipelines are evaluated on the same 57 questions, scored by the same local judge
(`qwen3:14b`) with [RAGAS](https://github.com/explodinggradients/ragas):

| Pipeline | Retrieval | Generation | Answer correctness |
|---|---|---|---|
| Naive RAG | dense | text | 0.415 |
| Hybrid RAG | dense + BM25 + sparse (RRF) | text | 0.465 |
| Hybrid + ColBERT | hybrid + late-interaction rerank | text | 0.544 |
| Graph RAG | knowledge graph | text | 0.238 |
| ColPali RAG | visual (MaxSim) | text | 0.528 |
| **Vision RAG (qwen3-vl)** | **visual (MaxSim)** | **page image** | **0.823** |
| Vision RAG (gemma4) | visual (MaxSim) | page image | 0.642 |

**Main finding:** charts survive only when the model reads the page as an image. On
chart questions the best text pipeline reaches 0.391 while Vision RAG holds at 0.812.
OCR recovers plain text and tables reasonably well; chart values do not come through.

## Local stack

- **Serving:** Ollama
- **Generation:** `gemma4` (text) / `qwen3-vl:8b` (vision)
- **Judge:** `qwen3:14b` (reasoning disabled)
- **Embeddings:** `BAAI/bge-m3` (dense + sparse), `nomic-embed-text` (RAGAS metrics)
- **Vector store:** ChromaDB
- **Extraction:** Docling + EasyOCR (full-page OCR, TableFormer for tables)
- **Visual retrieval:** ColPali (`vidore/colpali-v1.2`)

## Layout

```
rag_eval/            # library
  core/              # pdf loader, chunkers, embedders, LLM client, stores, schema
  retrieval/         # dense, hybrid (RRF/weighted), ColBERT reranker
  pipelines/         # naive, hybrid, hybrid+ColBERT, graph, ColPali, vision
  colpali/           # ColPali page encoder + retriever
  graph/             # entity/relation extraction, graph builder, communities
  qa_generation/     # QA generator + quality validator
  evaluation/        # harness, RAGAS runner, reporter
scripts/             # ingest, generate_qa, run_eval, run_colpali, run_vision_rag, merge
configs/             # default.yaml, colpali.yaml
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# ColPali / vision pipelines run in a separate env (dependency isolation):
python -m venv venv_colpali && source venv_colpali/bin/activate
pip install -r requirements-colpali.txt
```

Pull the local models with Ollama (e.g. `ollama pull gemma4`, `ollama pull qwen3:14b`,
`ollama pull qwen3-vl:8b`, `ollama pull nomic-embed-text`).

## Usage

```bash
# 1. Extract + index the PDF for the text pipelines
python scripts/ingest.py --render-images

# 2. Generate (or bring your own) QA dataset
python scripts/generate_qa.py --n 50

# 3. Evaluate the text pipelines
python scripts/run_eval.py --pipeline naive_rag hybrid_rag hybrid_colbert_rag graph_rag_v4

# 4. Visual pipelines (in venv_colpali)
python scripts/run_colpali.py
python scripts/run_vision_rag.py --vision-model qwen3-vl:8b

# 5. Merge visual results into the main report
python scripts/merge_colpali.py --colpali-run results/latest --main-run results/run_<ts>
```

Reports (JSON / CSV / Markdown) are written under `results/run_<timestamp>/`.

## Notes

The absolute scores are a floor, not a ceiling — they come from open models on a single
machine, and stronger hardware or larger local models would lift every one of them. What
carries over is the *comparison between architectures* and the measurement lesson: for
multimodal RAG, answer correctness against an independent reference tracks quality, while
faithfulness and the context metrics measure grounding in the extracted **text channel**
and can rank a page-reading pipeline backwards.
