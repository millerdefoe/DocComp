# Document Comparison

In this repository I implemented a RAG pipeline that outputs a consise summary of the differences between two provided document, using Swiss and UK in this example.

## Overview

| Component | Description |
|------------|-------------|
| **Input** | Two PDF documents: `CH.pdf` (Switzerland) and `UK.pdf` (United Kingdom) |
| **Output** | `artifacts/comparison.md` – concise markdown report with differences and citations |
| **Core method** | Retrieval-Augmented Generation (RAG) |
| **Language model** | `mistral:7b-instruct` via [Ollama](https://ollama.ai) |
| **Embeddings** | `intfloat/e5-base-v2` sentence transformer |
| **Retrievers** | Hybrid BM25 (keyword) + semantic embedding rerank |
| **Optional verification** | Natural Language Inference (NLI) check for factual grounding |

| File | Purpose |
|------|----------|
| `compare_acts.py` | Main script that ties everything together — runs the full RAG + NLI pipeline. |
| `src/ingest.py` | Extracts and chunks text from the PDFs. |
| `src/retrieve.py` | Retrieves most relevant text chunks using BM25 + embeddings. |
| `src/answer.py` | Builds prompt and calls the model (`mistral:7b-instruct`). |
| `src/nli_check.py` | Uses `roberta-large-mnli` to verify factual entailment for each cited claim. |
| `artifacts/comparison.md` | Final generated report. |

---

## Usage

1. **Place PDFs** in `./data` as:
   - `CH.pdf` — Switzerland dormant assets
   - `UK.pdf` — United Kingdom dormant assets

2. **Install deps**:
```bash
python -m venv .venv_s3
source .venv_s3/bin/activate
pip install -r requirements.txt
```

3. **Install Ollama** and pull a free local model:
```bash
# https://ollama.com/download
ollama pull mistral:7b-instruct
```

4. **Run**:
```bash
python compare_acts.py --ch data/CH.pdf --uk data/UK.pdf --out artifacts/comparison.md   --llm ollama --model mistral:7b-instruct

# Below has the NLI flag enabled. Will result in longer execution time.

python compare_acts.py --ch data/CH.pdf --uk data/UK.pdf --out artifacts/comparison.md   --llm ollama --model mistral:7b-instruct --nli true
```

5. **Result**: see `artifacts/comparison.md`.

---

## Results

A generated comparison is accessible here.
[comparison.md](artifacts/comparison.md)

Across multiple runs, the RAG system consistently reproduced correct citations and identified key distinctions (e.g., 15-year vs 60-year dormancy).  

Average NLI entailment ≈ 0.60 ± 0.10 for verified claims, reflecting partial but meaningful grounding.

Notice within there are citiations and additionally an NLI component is added to counter verify these citiations to ensure that they are true and exist. For the NLI score a score closer to 1 is better. 

Currently the NLI model I am using has a shortcoming where it is unable to parse pages effectively for the relevant quote resulting in low confidence scores sometimes despite the citiation existing.

---

## How hallucination is minimized

| Problem | Solution |
|------------|-------------|
| Model fabricating content | Use RAG – LLM (Or SLM in this case) only sees retrieved text chunks from PDFs, not internet or memory. |
| Over-broad context window | Limit to top-6 relevant chunks per act (BM25 + embeddings). |
| Unverifiable statements | Each bullet ends with (Doc, p.X) citation. |
| Imaginary Citiations | Post-hoc NLI verification, roberta-large-mnli tests if the cited page entails the claim. |

Additonally, implementation of strict prompt engineering with a structured eight-category format (scope, dormancy, rights, governance, etc.) helps to constrains generation to predefined dimensions, minimizing hallucination and ensuring consistent citation mapping across acts.


---

## Limitations of Free Models 

1. These small models may misinterpret nuanced legal phrasing
2. No full pdf understanding, tables / graphics are ignored
3. Monolingual limitation, english only
4. No fine-tuning, model relies purely on prompt engineering; domain nuance (e.g. legal phrasing) is shallow.
5. NLI robustness, RoBERTa-MNLI is trained on general text, not legal domain; some neutral sentences yield low entailment even when semantically true.

## How paid APIs could enhance the performance

|Enchancement|API Model|Benefit|
|------------|-------------|-------------|
|High-precision retrieval & summarization|OpenAI GPT-4-Turbo / Claude|Better reasoning over longer PDFs (128k+ tokens); fewer truncations.|
|Citation-grounded reasoning|OpenAI ‘text-embedding-3-large’ + GPT-4-RAG pattern|More reliable evidence alignment; lower retrieval noise.|
