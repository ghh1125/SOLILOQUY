# LLMInnerSpeech

## Directory

```text
LLMInnerSpeech/
├── main.py                     # Unified command-line entry
├── llminnerspeech.py            # Experiment execution and result export
├── config/                     # Paths, retrieval and task settings
│   ├── paths.json
│   ├── retrieval.json
│   └── profiles/
├── src/
│   ├── core/                   # Main compression method
│   │   ├── editor.py           # Compression loop
│   │   ├── sensing.py          # Receiver gradients and responses
│   │   ├── latent.py           # Continuous latent computation
│   │   ├── gating.py           # Decision and rewrite attention gates
│   │   ├── control.py          # Decision-to-rewrite state handoff
│   │   ├── prompts.py          # Method prompts
│   │   ├── strategies.py       # Expression strategies
│   │   └── scope.py            # Edit-range construction
│   ├── evaluation/             # Offline evaluation and answer reuse
│   │   ├── scoring.py          # All eight rounds and scoring
│   │   ├── metrics.py
│   │   ├── benchmark_metrics.py
│   │   └── answer_reuse.py
│   ├── runtime/                # Frozen-model execution and acceleration
│   │   ├── model.py
│   │   ├── placement.py
│   │   ├── resident.py
│   │   ├── kernels.py
│   │   └── acceleration.py
│   ├── tasks/                  # RAG and QuALITY execution adapters
│   │   ├── profiles.py
│   │   ├── quality.py
│   │   ├── choice_response.py
│   │   ├── context_budget.py
│   │   ├── qa_windows.py
│   │   └── overflow.py
│   └── utils/                  # Text alignment and file I/O
│       ├── text.py
│       └── io_utils.py
├── dataset/                    # Download, retrieval and loading
├── models/                     # Local model checkpoints
├── data/                       # Raw and prepared datasets
├── outputs/                    # Per-question outputs and resume records
├── results/                    # Final JSON/CSV results
├── requirement.txt             # Python dependencies
└── pyproject.toml
```

## Installation and models

The experiment environment uses Linux x86_64 and Python 3.11.16.
`requirement.txt` lists the Python packages used in this environment with exact
versions, including model acceleration, indirect dependencies, and build tools.
PyTorch installs its low-level CUDA runtime dependencies automatically.

```bash
git clone https://github.com/ghh1125/LLMInnerSpeech.git
cd LLMInnerSpeech

conda create -n LLMInnerSpeech python=3.11.16 -y
conda activate LLMInnerSpeech
pip install -r requirement.txt
```

Download the checkpoints into `models/`:

```bash
hf download Qwen/Qwen3.5-9B --local-dir models/Qwen3.5-9B
hf download Qwen/Qwen3.5-4B --local-dir models/Qwen3.5-4B

# Accept Meta's model access terms on Hugging Face, then log in.
hf auth login
hf download meta-llama/Llama-3.2-1B-Instruct --local-dir models/Llama-3.2-1B-Instruct
```

Official checkpoints: [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B),
[Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B),
[Llama-3.2-1B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct).
The default compressor is Qwen3.5-9B; `--compressor` independently selects
`qwen3.5-9b` or `llama-3.1-8b`. `--model` selects the receiver.

Existing installations can set paths once in `config/paths.json`.
Model files, datasets and generated results remain local; only directory
placeholders are tracked. Experiment execution uses local checkpoints offline.

## Data preparation

We use five RAG datasets (NQ, HotpotQA, TriviaQA, 2WikiMultiHopQA,
and ComplexWebQuestions) and the long-document dataset QuALITY.

### 1. Prepare BM25 for retrieval

Obtain the Wikipedia passage corpus used by DPR and place `psgs_w100.tsv.gz`
in `data/raw/dpr/`. Configure the Elasticsearch endpoint in
`config/retrieval.json` (default: `http://127.0.0.1:19207`). Start the service:

```bash
docker run -d --name llminnerspeech-bm25 \
  -p 127.0.0.1:19207:9200 \
  -e discovery.type=single-node -e xpack.security.enabled=false \
  -e ES_JAVA_OPTS='-Xms4g -Xmx4g' \
  -v llminnerspeech-bm25-data:/usr/share/elasticsearch/data \
  docker.elastic.co/elasticsearch/elasticsearch:8.15.0
```

### 2. Download datasets

The commands below obtain the source files expected by this implementation.
The RAG download-only commands also prepare the shared DPR corpus; existing
files are reused. Source versions, splits and checksums are specified in
`config/retrieval.json`.

#### NQ

Download the test split using:

```bash
python -m dataset.prepare --dataset nq --download-only
```

The source file is saved to
`data/raw/flashrag/bcafb8dd07d453be3cbeeeb3f78be1841bddf92c/nq/test.jsonl`.

#### HotpotQA

Download the dev split using:

```bash
python -m dataset.prepare --dataset hotpotqa --download-only
```

The source file is saved to
`data/raw/flashrag/bcafb8dd07d453be3cbeeeb3f78be1841bddf92c/hotpotqa/dev.jsonl`.

#### TriviaQA

Download the test split using:

```bash
python -m dataset.prepare --dataset triviaqa --download-only
```

The source file is saved to
`data/raw/flashrag/bcafb8dd07d453be3cbeeeb3f78be1841bddf92c/triviaqa/test.jsonl`.

#### 2WikiMultiHopQA

Download the dev split using:

```bash
python -m dataset.prepare --dataset 2wikimultihopqa --download-only
```

The source file is saved to
`data/raw/flashrag/bcafb8dd07d453be3cbeeeb3f78be1841bddf92c/2wikimultihopqa/dev.jsonl`.

#### ComplexWebQuestions

Download the dataset inputs using:

```bash
python -m dataset.prepare --dataset cwq --download-only
```

The source file is saved under `data/raw/`.

#### QuALITY

Download the development set using:

```bash
python -m dataset.prepare --dataset quality
```

The file is saved to `data/QuALITY.v1.0.1.htmlstripped.dev`.
QuALITY uses full articles and does not require BM25 retrieval.

### 3. Generate evaluation inputs

After preparing the source files and starting Elasticsearch, build the shared
index and retrieve three passages per question:

```bash
python -m dataset.prepare --dataset rag --build-index
```

To prepare one dataset with an existing index:

```bash
python -m dataset.prepare --dataset hotpotqa
```

Preparation uses the configured evaluation inputs. Use `--limit` to cap the
number of questions. Reuse the same prepared files across all methods and
receivers. Set local paths in `config/paths.json`.

Prepared layout:

```text
data/
├── nq-evaluation.jsonl
├── hotpotqa-evaluation.jsonl
├── triviaqa-evaluation.jsonl
├── 2wikimultihopqa-evaluation.jsonl
├── cwq-evaluation.jsonl
├── QuALITY.v1.0.1.htmlstripped.dev
└── raw/                     # Downloaded RAG questions and corpus
```

## Run

```bash
python main.py --dataset nq --model qwen3.5-9b
python main.py --dataset hotpotqa --model qwen3.5-9b
python main.py --dataset triviaqa --model qwen3.5-9b
python main.py --dataset 2wikimultihopqa --model qwen3.5-9b
python main.py --dataset cwq --model qwen3.5-9b
python main.py --dataset quality --model qwen3.5-9b
```

`--dataset` automatically selects the internal settings. Receivers:
`llama-3.2-1b`, `qwen3.5-4b`, `qwen3.5-9b`.
Commands run LLMInnerSpeech with all eight rounds, GPU 0, and the first 1000 questions
(or all available questions if fewer).

```bash
# LLMInnerSpeech with all eight rounds scored
python main.py --dataset quality --model llama-3.2-1b --gpus 0

# Resume without recomputing completed results
python main.py --dataset quality --model llama-3.2-1b --gpus 0 --resume

# Choose a slice and output directory
python main.py --dataset hotpotqa --model qwen3.5-4b \
  --offset 0 --limit 1000 --gpus 0 --output outputs/hotpotqa-run
```

Per-question records: `outputs/evaluation/<dataset>/<model>/`.
Final tables: `results/<dataset>/<model>/<run-id>/comparison.json` and
`comparison.csv`, alongside the resolved run configuration.

## Alternate compressor

Prepare `meta-llama/Llama-3.1-8B-Instruct` locally and set its path in
`config/paths.json`. The original prompts, FP32 and eight-round method remain unchanged.

```bash
python main.py --dataset nq --compressor llama-3.1-8b --model qwen3.5-9b --check
python main.py --dataset nq --compressor llama-3.1-8b --model qwen3.5-9b
```

Alternate-compressor outputs have a separate compressor directory. Existing
Qwen default commands and output locations remain compatible.
