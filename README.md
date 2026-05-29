# Equity Research Assistant

This project functions as a Retrieval Augmented Generation (RAG) chatbot over a corpus of 70+ financial documents about a couple of medical technology companies. This particular implementation focuses on **17 documents** on **Boston Scientific (BSX)**

This project, alongside projects similar to this one, will allow financial analysts to get a brief and accurate overview of the company(ies) they are investigating with documents cited to hasten high-yeld investment analyses.

## Architecture

**Extraction pipeline**

* `pdf2image` - rasterizes every PDF page to a 300 DPI image, bypassing the text layer entirely. Most BSX research PDFs use custom font encoding that produces garbled glyph indices (`/0 /1 /2...`) when parsed with conventional extractors, making rasterization the only reliable extraction path.
* `easyocr` (GPU-accelerated) - runs CRAFT text detection and recognition on the rasterized images to recover clean text.

**Indexing & retrieval**

* `BAAI/bge-small-en-v1.5` via HuggingFace - local embedding model, no API cost. Runs on the Colab GPU.
* `ChromaDB` - persists document embeddings to Google Drive so re-embedding is skipped on subsequent sessions (first run: ~30-60 min; subsequent sessions: <2 min).
* `HierarchicalNodeParser` (LlamaIndex) - chunks each document into a three-level hierarchy (1024 / 512 / 256 tokens) and indexes only the leaf nodes for granular retrieval.
* `ObjectIndex` (LlamaIndex) - embeds each document tool's description and retrieves only the most relevant tools per query, keeping the agent context window focused.

**Agent & synthesis**

* LLM: `qwen/qwen3-32b` via Groq - low-latency inference, temperature 0.1 to minimize hallucination.
* `FunctionAgent` (LlamaIndex) - ReAct-style agent limited to 3 tool calls per query.
* `CohereRerank` - post-retrieval reranker that scores 10 candidate chunks against the query and selects the top 4 before synthesis.

**UI**

* `Gradio` - two-tab interface: **Research Brief** (auto-synthesizes the full document library into five analyst sections on page load) and **Chat** (freeform Q&A with in-memory query caching).

## How to Run

This notebook runs on **Google Colab with a GPU runtime** (T4 or better). It is not designed to run locally since the OCR and embedding steps require more VRAM than a typical laptop has.

**1. Get your own API keys**

You need your own accounts for these. Do not use someone else's keys:

- [Groq](https://console.groq.com) - free tier, used for LLM inference (`qwen/qwen3-32b`)
- [Cohere](https://dashboard.cohere.com) - free tier, used for reranking

**2. Set up Google Drive**

Create a folder structure on your Drive. The exact names don't matter as long as you update the paths in the notebook (see step 4):

```
MyDrive/
└── your-folder/
    ├── Papers/          ← drop your PDFs and .md files here
    └── chroma_db/       ← created automatically on first run
```

Save your API keys as plaintext files in `your-folder/`:

```
.groq      ← paste your Groq API key, nothing else
.cohere    ← paste your Cohere API key, nothing else
```

**3. Upload the notebook to Colab**

Set the runtime to GPU: `Runtime → Change runtime type → T4 GPU`.

**4. Update the paths**

In **Cell 3**, update `DOCS_DIR` and `CACHE_DIR`:

```python
DOCS_DIR  = "/content/drive/MyDrive/your-folder/Papers"
CACHE_DIR = "/content/drive/MyDrive/your-folder/index_cache"
```

In **Cell 4**, update `SECRETS_DIR`:

```python
SECRETS_DIR = "/content/drive/MyDrive/your-folder"
```

In **Cell 7**, update `CHROMA_DIR`:

```python
CHROMA_DIR = "/content/drive/MyDrive/your-folder/chroma_db"
```

**5. Run all cells in order**

First run triggers OCR and embedding for every document. Expect 30-60 minutes depending on document count and GPU. Subsequent sessions load from ChromaDB in under 2 minutes.

The document filter in Cell 6 selects files containing `"bsx"` or `"boston"` in the filename. Update that filter to match whatever corpus you are working with.

## GIF Demo

![img](bsxchatbot.gif)
