*This project has been created as part of the 42 curriculum by mkacemi.*

# RAG against the machine

## Description

A language model only knows what it saw during training. Ask it about a private
codebase or a recent library and it will either refuse or invent a convincing but
wrong answer. **Retrieval-Augmented Generation (RAG)** solves this without retraining
the model: at question time, the system first **retrieves** the most relevant passages
from a document collection, then gives them to the model so it can **generate** an
answer grounded in those passages.

This project is a RAG system built from scratch that answers questions about the
**vLLM 0.10.1** codebase. It:

- indexes the useful Python, Markdown and text files of the repository (1,078 files),
- splits them into chunks with two strategies (Python code and Markdown/text),
- indexes them with a hand-written **BM25** lexical index,
- retrieves the top-k sources for a question, as exact `(file, character range)` locations,
- generates an answer with the local **Qwen/Qwen3-0.6B** model,
- measures retrieval quality with **recall@k**.

Everything is exposed through a command-line interface built with Python Fire.

## Instructions

### Requirements

- Python 3.13
- [uv](https://docs.astral.sh/uv/)
- About 2 GB of free disk space (PyTorch CPU build + the Qwen model, downloaded on
  first use into `~/.cache/huggingface`)

On machines with a small home quota, store the model cache elsewhere before the
first run:

```bash
export HF_HOME=/path/with/space/hf
```

### Installation

```bash
make install        # runs `uv sync`
```

On Linux, `pyproject.toml` pins PyTorch to the **CPU-only** wheel index, which avoids
downloading several GB of unused CUDA libraries.

### Data layout

The data is not committed. Place the files provided with the subject as follows:

```
data/
├── raw/vllm-0.10.1/              # the corpus (vllm-0.10.1.zip)
├── datasets/                     # the question datasets (datasets_public.zip)
│   ├── AnsweredQuestions/
│   └── UnansweredQuestions/
├── processed/                    # created by `index`
└── output/                       # created by `search_dataset` / `answer_dataset`
```

### Makefile rules

| Rule | Effect |
|---|---|
| `make install` | Install dependencies with `uv sync` |
| `make run` | Run the program (`uv run python -m src`) |
| `make debug` | Run the program under `pdb` |
| `make clean` | Remove `__pycache__` and `.mypy_cache` |
| `make lint` | Run `flake8` and `mypy` |

## Example usage

```bash
# 1. Build the index (once)
uv run python -m src index --max_chunk_size 2000

# 2. Top-k sources for one question
uv run python -m src search "How to use LoRA with vLLM?" --k 5

# 3. Search a whole dataset
uv run python -m src search_dataset \
    --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
    --k 5 \
    --save_directory data/output/search_results/UnansweredQuestions

# 4. Evaluate recall@k against the ground truth
uv run python -m src evaluate \
    --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json

# 5. Answer one question
uv run python -m src answer "What HTTP endpoint loads a LoRA adapter?" --k 5

# 6. Answer a whole dataset (--limit is optional, useful for quick tests)
uv run python -m src answer_dataset \
    --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    --save_directory data/output/search_results_and_answer/UnansweredQuestions \
    --limit 3
```

Example output:

```
$ uv run python -m src search "What HTTP endpoint is used to dynamically load a LoRA adapter?" --k 3
 40.99  data/raw/vllm-0.10.1/docs/features/lora.md [4695:6100]
 ...

$ uv run python -m src answer "What HTTP endpoint is used to dynamically load a LoRA adapter?"
The HTTP endpoint used to dynamically load a LoRA adapter in vLLM is `/v1/load_lora_adapter`.
```

All paths are CLI arguments with defaults; none are hard-coded. Invalid input
(empty query, `k <= 0`, missing or malformed files, missing index) prints a clear
error message instead of a traceback.

## System architecture

```
                         ┌──────────────── index ─────────────────┐
data/raw ──► loader ──► chunker ──► tokenizer ──► BM25Index.build ──► save (data/processed/index.pkl)

question ──► BM25Index.load ──► search (tokenize + BM25 score + top-k) ──► sources
                                                                             │
                                  build_messages (system + context + question)
                                                                             │
                                                    Generator (Qwen3-0.6B) ──► answer
```

| Module | Role |
|---|---|
| `models.py` | Pydantic models: the contracts between stages (`Document`, `Chunk`, `MinimalSource`, `RagDataset`, `StudentSearchResults`, ...) |
| `loader.py` | Reads the `.py`, `.md` and `.txt` files of the corpus, skipping test, benchmark, example and tool directories and unreadable files |
| `chunker.py` | Splits documents into chunks with exact character positions |
| `tokenizer.py` | Turns text into lowercase alphanumeric tokens |
| `index.py` | `BM25Index`: build, search, save and load |
| `evaluate.py` | IoU between ranges and recall@k |
| `generator.py` | Prompt construction and answer generation with Qwen |
| `cli.py` | The `RagCLI` class exposed by Fire: one method per command |

Indexing and querying are separate commands: the index is built once and saved, then
every search only loads it, which keeps queries fast.

## Chunking strategy

Each chunk stores its `file_path`, `first_character_index`, `last_character_index`
(exclusive, so `content[first:last] == chunk.text`) and its text. No chunk exceeds
`--max_chunk_size` characters (default and maximum: 2000).

- **Markdown and text**: the file is split at every heading (`#` to `######` at the
  start of a line). A section is a heading plus its content, which usually covers one
  topic. Text files such as `CMakeLists.txt` use the same strategy.
- **Python**: the file is split at every top-level `def`, `async def` and `class`.
  Decorators are kept with the function or class they decorate.
- **Fallback**: any section longer than the maximum size is split again into
  fixed-size pieces.

Both strategies share one generic function and differ only by the regular expression
that marks section boundaries. On the vLLM corpus this produces **11,887 chunks**.

**Indexed files**: `.py`, `.md` and `.txt` files (the latter for files such as
`CMakeLists.txt`, which hold build requirements). The top-level `tests/`,
`benchmarks/`, `examples/` and `tools/` directories are skipped: they exercise or
illustrate the code without documenting it, and they ranked above the right answers.
The library package `vllm/benchmarks/` is kept.

**Effect of chunk size**: chunks that are too small split an answer across several
pieces and lose the words that make it findable; with `--max_chunk_size 100` the
corpus becomes about 206,000 chunks. Chunks that are too large dilute the matching
words and lower the overlap (IoU) with the reference span. Section-based chunks with
a 2,000-character limit keep one topic per chunk.

## Retrieval method

Retrieval uses **BM25**, implemented by hand:

- **Tokenization**: lowercase, alphanumeric tokens only. Underscores and punctuation
  are separators, so `load_lora_model` becomes `load`, `lora`, `model`, which lets a
  natural-language question match code identifiers.
- **Path words for Python chunks**: the words of a Python file's path are indexed
  with each of its chunks (e.g. `vllm/lora/models.py` adds `lora` and `models`), since
  a module path summarizes what the code does. Words common to every path, such as
  `vllm`, get a near-zero IDF and do not affect ranking.
- **Index statistics**, computed once at indexing time: the term counts of each chunk
  (TF), the number of chunks containing each term (DF), each chunk length and the
  average chunk length.
- **Score**: for each query term present in a chunk,

  ```
  idf    = log((N - df + 0.5) / (df + 0.5) + 1)
  score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len / avg_len))
  ```

  with `k1 = 2.0` and `b = 0.75`. Rare terms weigh more (IDF), repeated terms help with
  a saturation limit (`k1`), and long chunks are slightly penalized (`b`).
- **Ranking**: chunks are sorted by score and the top-k are returned as sources.

## Performance analysis

Recall@k on the public datasets (k = 5 search results, IoU threshold 0.05):

| Dataset | Recall@1 | Recall@3 | Recall@5 | Required @5 |
|---|---|---|---|---|
| Docs (100 questions) | 0.640 | 0.810 | **0.850** | 0.80 |
| Code (99 questions) | 0.394 | 0.576 | **0.646** | 0.50 |

Evolution of Recall@5 with each retained change:

| Version | Docs | Code |
|---|---|---|
| Initial system (`.py` and `.md`, `k1 = 1.5`) | 0.810 | 0.556 |
| + path words for Python chunks | 0.810 | 0.626 |
| + `.txt` files | 0.810 | 0.626 |
| + skip `tests/` and `benchmarks/` | 0.840 | 0.646 |
| + skip `examples/` and `tools/` | 0.840 | 0.646 |
| + `k1 = 2.0` | **0.850** | **0.646** |

| Measure | Result | Limit |
|---|---|---|
| Indexing (1,078 files) | about 3 seconds | 5 minutes |
| Search, 200 questions | about 6 seconds | 90 s |
| Answer generation (CPU) | about 15 to 25 s per question | none |

Docs questions perform better than code questions: documentation is written in the
same natural language as the questions, while code uses identifiers and abbreviations
that a lexical method cannot always connect to the question words.

## Design decisions

- **BM25 instead of TF-IDF**: it limits the weight of repeated terms and normalizes by
  chunk length, which suits chunks of very different sizes.
- **Splitting `snake_case` identifiers**: essential for code questions, which describe
  functions in plain words.
- **Separate `index` and `search` commands, with a saved index (pickle)**: the costly
  work is done once; each search only loads the index. Pickle keeps the Python objects
  as they are; it is only used on files written by this program.
- **Sources stored as positions, not text**: the output only contains
  `(file, start, end)`, and `answer_dataset` rereads the text from the corpus, with a
  per-file cache so each file is read once.
- **`transformers` + CPU PyTorch rather than vLLM** to run Qwen: the project runs on
  CPU-only machines and processes one question at a time.
- **Qwen "thinking" mode disabled** (`enable_thinking=False`): answers stay clean and
  generation is much faster on CPU.
- **Grounded prompt**: a system instruction asks the model to answer only from the
  provided context and to say it does not know otherwise. Each chunk is labeled with
  its file path.
- **One `Generator` instance per dataset run**: the model is loaded once, then reused
  for every question.
- **Context budget**: chunks are added to the prompt best first until a budget of
  8,000 characters (about 2,000 tokens) is reached, so the context stays within
  the model's token limits and generation stays fast on CPU.
- **Index only what documents the project**: no reference answer lies in the
  top-level `tests/`, `benchmarks/`, `examples/` or `tools/` directories, but their
  files mention every feature and crowded out the documentation. Skipping them raised
  docs Recall@5 from 0.810 to 0.840 and made indexing and search faster.
- **Measured BM25 parameters**: `k1` (1.5, 2.0, 2.5) and `b` (0.5, 0.75, 0.9) were
  compared on the public datasets. `k1 = 2.0` rewards documentation pages that repeat
  their topic; `b = 0.75` was best.
- **Every change measured**: a change was kept only if it did not lower the recall of
  either dataset. Choices were made on the public datasets only.

## Challenges faced

- **Vocabulary gap between questions and code**: questions paraphrase, code uses
  identifiers. Splitting identifiers on underscores and punctuation helped; code
  recall is still lower than docs recall.
- **Exact character positions**: an off-by-one error would shift every source. Chunks
  use exclusive end indices and a test checks `content[first:last] == text` for every
  chunk.
- **Robustness**: every command validates its arguments and catches file, JSON and
  index errors, so it prints an error message instead of crashing.
- **Running a model on CPU with limited disk space**: the default Linux PyTorch build
  includes CUDA libraries (several GB); the project uses the CPU-only build.
- **Qwen3's thinking mode**: by default the model writes its reasoning before
  answering, which polluted answers and slowed generation; it is disabled through the
  chat template.
- **Margins too thin at first**: the first version reached the thresholds on the
  public datasets with only one point of margin on docs, which was not enough on new
  questions. This led to the retrieval improvements described above.
- **Finding why answers were missed**: a diagnostic classified every missed reference
  source as "wrong file", "right file but wrong zone", or "overlap below the IoU
  threshold". Most misses were "wrong file" and none came from chunk size, so the work
  focused on file selection rather than chunking. It also revealed that
  `CMakeLists.txt` held reference answers but was never indexed.
- **Discarded experiments**: splitting CamelCase identifiers everywhere (code 0.677
  but docs 0.780), adding Markdown file names to the index (docs 0.790), the path of
  every file instead of Python files only (docs 0.800), `b = 0.5` or `0.9`, and
  `k1 = 2.5` all lowered recall on one dataset and were not kept.
- **Model cache and disk quota**: on campus machines the 1.5 GB model did not fit in
  the home quota and failed to load; setting `HF_HOME` to a larger disk fixed it.

## Possible improvements

- **Semantic or hybrid retrieval**: embeddings would connect questions and code that
  share a meaning but not the same words, the main remaining cause of misses.
- **CamelCase splitting for code only**, which raised code recall in experiments.
- **Reranking** the top results with a small cross-encoder model.

## Resources

- Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (2020)
- Robertson & Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond* (2009)
- Manning, Raghavan & Schütze, *Introduction to Information Retrieval*, Cambridge
  University Press (chapters on TF-IDF and evaluation)
- [Hugging Face Transformers documentation](https://huggingface.co/docs/transformers)
- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Pydantic documentation](https://docs.pydantic.dev/)
- [Python Fire documentation](https://github.com/google/python-fire)
- [uv documentation](https://docs.astral.sh/uv/)

### Use of AI

An AI assistant (Claude) was used as a tutor throughout the project:

- **Explanations** of new concepts: RAG, BM25, IoU and recall@k, pickle, chat templates
  and token generation with `transformers`.
- **Step-by-step guidance and code review**: reviewing my code, pointing out bugs and
  `flake8`/`mypy` issues, and proposing snippets that I tested and adapted.
- **Debugging environment issues**: uv and Python versions, PyTorch CPU installation,
  disk quota, Git.
- **Drafting this README**, which I reviewed and completed.

All the code was tested and is understood; I can explain every part of it.