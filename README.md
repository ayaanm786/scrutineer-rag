# Scrutineer

[![tests](https://github.com/ayaanm786/scrutineer-rag/actions/workflows/tests.yml/badge.svg)](https://github.com/ayaanm786/scrutineer-rag/actions/workflows/tests.yml)

**Ask a question about the 2026 Formula 1 regulations and get a short answer with the exact rule behind it.**

The regulations are six PDFs with 613 pages, about 258,000 words. Scrutineer is a retrieval-augmented generation (RAG) app that finds the right article, lets a language model answer from it, checks the answer, and highlights the rule on the original page. Everything runs on your own computer, on an ordinary CPU, with free models and no API key.

![Scrutineer answering a question, with the rule highlighted in the PDF](docs/app.png)

- **Every fact has a citation.** Click it to see the rule marked on the PDF page.
- **It says "I can't find that"** when the rules do not cover a question, instead of guessing.
- **Every answer is checked by code.** If a number in the answer is not in the cited rule, the app warns you.
- **The search is visible.** You see how each search step ranked each rule.

> This is an unofficial student project. It is not connected to the FIA or Formula 1. For decisions that matter, read the [official documents](https://www.fia.com/regulation/category/110).

## Results

Measured on 50 test questions: 40 that the rules answer and 10 that they do not. All settings were chosen on 59 other questions.

**How to read the numbers:** the full test ran twice. The first run got 80% of the answers right. Reading those answers showed that tables had lost their columns, so the table reader was fixed, more everyday questions were added for tuning, and the test ran again. The instructions for the model were also revised once after a look at early test answers. The results below are from the second run, so new questions will probably score somewhat lower. The questions are in [`eval/questions.jsonl`](eval/questions.jsonl), each with its article and a quote that proves the answer.

**Finding the right article** (40 questions)

| Search method | Right article first | Right article in top 5 | MRR@10 | Median time |
|---|---|---|---|---|
| BM25 (keywords) | 32% | 65% | 0.48 | 3 ms |
| Vector | 62% | 90% | 0.74 | 13 ms |
| Both merged | 50% | 85% | 0.65 | 16 ms |
| **Both merged + reranker** | **75%** | **98%** | **0.84** | 913 ms |

**Splitting the documents** (is the sentence with the answer in the top 5?)

| Chunks | Vector search | Full search |
|---|---|---|
| Fixed windows of 200 words | 80% | 82% |
| **One chunk per article** | **90%** | **98%** |

**Complete answers** with Qwen3.5 4B on a laptop CPU

| Measure | Result |
|---|---|
| Correct answers | 95% (38/40) |
| Cites the expected article | 97% (38/39) |
| Passes the citation and number check | 97% (38/39) |
| Refuses questions the rules do not cover | 100% (10/10) |
| Wrongly refuses | 2% (1/40) |
| Median time per answer | 12.9 s |

What these numbers taught:

- **The reranker makes the difference.** Reading question and rule together puts the right article first far more often than comparing vectors.
- **Merging two searches is not automatically better.** On these questions, BM25 brings in weak matches, and the merged list is worse than vector search alone. After reranking, the result is the same with or without BM25.
- **Keyword search still earns its place.** For 40 random questions such as "What does Article C6.6.3 say?", vector search with reranking had the right article in the top 5 only 7 times, and with BM25 28 times. Now an article named in the question always comes first: 40 of 40.
- **Tables need their column names.** "What is the budget cap for a team?" once mixed up dollars and pounds, although the search had found the right rule: the text had become one long line of numbers. Splitting the table into rows was not enough: 6 of 10 table questions were answered correctly. With the column name at every value, it is 9 of 10.
- **Good chunks beat clever search.** With fixed windows, even the full search misses about 1 answer in 6. With one chunk per article it misses 1 in 40.

## How it works

```mermaid
flowchart LR
    subgraph Build["Build once"]
        PDF[6 FIA PDFs] --> Parse[Parse layout<br>into articles] --> Chunk[3,008 chunks<br>with headings]
        Chunk --> Vectors[(FAISS<br>vectors)]
        Chunk --> Words[(BM25<br>words)]
    end
    subgraph Ask["Every question"]
        Q[Question] --> Terms[Add official<br>terms]
        Terms --> Vectors
        Terms --> Words
        Vectors --> Fuse[Rank fusion]
        Words --> Fuse
        Fuse --> Rerank[Cross-encoder<br>reranks top 30]
        Rerank -->|nothing relevant| Refuse[Refuse]
        Rerank -->|up to 7 rules| LLM[Language model]
        LLM --> Check[Check citations<br>and numbers]
        Check --> Answer[Answer]
    end
```

| Step | What happens | Why |
|---|---|---|
| **Parse** ([`parse.py`](scrutineer/parse.py)) | Reads position, size and colour of the text to find article numbers, headings and paragraphs. In [tables](scrutineer/tables.py), each value gets its column name: `US Dollars: 215,000,000 \| Euros: 198,663,000`. | Plain text extraction mixes in page headers, comments and rules for later seasons, and turns tables into a long line of numbers. |
| **Chunk** ([`chunk.py`](scrutineer/chunk.py)) | One chunk per article. Long articles are split between paragraphs. Each chunk starts with its headings. | A rule stays whole, and "it may be amended" makes sense only under the heading "Pit Lane". |
| **Index** ([`index.py`](scrutineer/index.py)) | Stores a 384-number vector per chunk in FAISS, and the words for BM25. | About 3,000 vectors need no vector database: exact search takes around a millisecond. |
| **Search** ([`retrieve.py`](scrutineer/retrieve.py)) | Vector search finds the same meaning, BM25 finds exact words. Reciprocal rank fusion merges both lists. An article named in the question comes first. Rules for a later season replace the current ones only when the question names that year. | Vectors are weak at codes such as "C2.3.1". Fusion needs only ranks, so the two kinds of score never have to be compared. |
| **Rerank** ([`retrieve.py`](scrutineer/retrieve.py)) | A cross-encoder reads the question together with each of the best 30 chunks and sorts them again. | It is more accurate than comparing two separate vectors, but too slow to run on every chunk. |
| **Answer** ([`rag.py`](scrutineer/rag.py), [`llm.py`](scrutineer/llm.py)) | The model gets the numbered rules and must answer from them only. Weak rules are left out. With none left, the app refuses without calling the model. | Fewer chances to make something up, and less text to read on a slow CPU. |
| **Check** ([`check.py`](scrutineer/check.py)) | Plain code tests that each citation exists and each number is in a cited rule. "0.70" equals "0.7" and "six" equals "6". | In a rulebook, a wrong number is the worst mistake, and code finds it reliably and for free. |
| **Show** ([`api.py`](scrutineer/api.py), [`pages.py`](scrutineer/pages.py)) | FastAPI streams the answer word by word and draws the highlighted PDF page. | You see the sources after about a second and can check them while the model writes. |

No RAG framework is used. The pipeline is about 1,000 lines of Python, so every step can be read and tested.

## Run it

You need about 6 GB of free disk space, 16 GB of memory is comfortable, and an internet connection for the first start only.

1. Install [Python 3.12](https://www.python.org/downloads/) and [Ollama](https://ollama.com/download).
2. Get the code:

   ```
   git clone https://github.com/ayaanm786/scrutineer-rag.git
   cd scrutineer-rag
   ```

**On Windows**, double-click `start.bat`. The first start installs the packages, downloads the models and the regulations, and builds the index. After that it opens the app within seconds.

**On any system**, do the same by hand:

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
ollama pull qwen3.5:4b             # the language model, 3.3 GB
python -m scrutineer build         # downloads the PDFs and builds the index, a few minutes
python -m scrutineer serve --open  # http://127.0.0.1:8000
```

There is also a command for a single question:

```
python -m scrutineer ask "How fast can a car go in the pit lane?"
```

### Settings

All settings are in [`config.py`](scrutineer/config.py). To change one, copy `.env.example` to `.env`. The language model can be anything with an OpenAI-compatible API, so a hosted model only needs `LLM_BASE_URL`, `LLM_API_KEY` and `LLM_MODEL`. Only Ollama has been tested so far.

By default the app starts its own Ollama server on port 11435 and stops it at the end. The reason is memory: Ollama normally keeps every old prompt, up to 8 GB. After about 80 questions, that made a 16 GB laptop run out of memory. Every question brings different rules into the prompt, so old prompts are of no use here. This server runs with that cache turned off and stays at about 4 GB. To use an Ollama server that is already running, set `LLM_BASE_URL=http://127.0.0.1:11434/v1`.

## Test and measure it

```bash
pip install -r requirements-dev.txt
pytest                      # 64 tests, about 10 seconds
python -m eval.retrieval    # the search table above
python -m eval.chunking     # the chunking table
python -m eval.answers      # the answers table, takes several minutes
```

The tests use small stand-ins for the models, so they also run on GitHub without any download. An answer counts as correct when it contains the expected fact, which is a text pattern in the questions file. That makes the score repeatable, and all answers are saved in [`eval/results`](eval/results).

## Project layout

```
scrutineer/    the pipeline, one file per step, and the web page in static/
eval/          questions, evaluation scripts and saved results
tests/         unit and API tests
data/          regulations and index, created by "build" and not in this repository
```

## Limits

- **Everyday words can miss the official ones.** A small glossary in [`retrieve.py`](scrutineer/retrieve.py) covers common cases such as "halo", which the FIA calls "Secondary Roll Structure". "What fuel do the cars use?" still fails.
- **One search per question.** Questions that need several articles at once may get an incomplete answer, and there is no memory of earlier questions.
- **The check covers citations and numbers, not meaning.** A sentence can cite the right rule and still explain it badly. One test answer does: it says the front wing angle is fixed in parc fermé, but the rules allow adjusting it.
- **Drawings are not read**, only text and tables.
- **The test set is small.** It has 50 questions, written for this project from the documents, so one question changes a score by 2.5 points or more.
- **The regulations change.** The links in `config.py` point to the issues that were current in December 2026.

## Licence

The code is under the [MIT licence](LICENSE). The regulations belong to the FIA. They are not part of this repository: the build step downloads them from fia.com.
