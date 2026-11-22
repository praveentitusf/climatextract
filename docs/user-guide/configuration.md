# Configuration

climatextract uses a TOML configuration file (`climatextract.toml`) to control all aspects of extraction. This guide explains each option.

---

## Configuration File

Create a `climatextract.toml` file in your working directory. You can specify a different path:

```python
from climatextract import extract

result = extract(config_path="./my-custom-config.toml")
```

---

## Input Configuration

Control which PDF files to process:

```toml
[input]
# Option 1: List specific files
filename_list = [
    "/data/pdfs/company_2022_report.pdf",
    "/data/pdfs/company_2023_report.pdf"
]

# Option 2: Process all PDFs in a directory
# filename_list = "./data/pdfs/"
```

---

## Model Configuration

Select which models to use for embedding and extraction:

```toml
[models]
# LLM model for extraction
llm_model = "gpt-5-nano"

# Embedding model for semantic search
emb_model = "text-embedding-ada-002"

# Maximum concurrent LLM API calls (adjust based on rate limits)
max_parallel_llm_prompts_running = 4

# Maximum concurrent embedding API calls (adjust based on rate limits)
max_parallel_embedding_calls = 30

# Model used instead of llm_model when scope3trace_mode = true.
# It receives page images, so it must accept image input.
vision_llm_model = "gpt-4o"
```

!!! note "Available LLM Models"
    Models supported by the default Azure AI Foundry adapter: `gpt-5-nano` (default), `gpt-5-chat`, `gpt-5.2-chat`, `gpt-4.1`, `gpt-4o`, `gpt-4o-mini`, `gpt-oss-120b`, `Llama-4-Maverick-17B-128E-Instruct-FP8`, `o3-mini`. To route to a different provider, see [Custom Providers](custom-providers.md).

!!! example "Available Embedding Models"
    Models supported by the default Azure AI Foundry adapter: `text-embedding-ada-002`, `text-embedding-3-large`.

Suggested values for `max_parallel_llm_prompts_running` per model:

| Model | Suggested concurrency |
|-------|-------------------|
| `gpt-4o`, `gpt-4o-mini`, `gpt-oss-120b` | 25 |
| `Llama-4-Maverick-17B-128E-Instruct-FP8` | 25 |
| `gpt-5-chat`, `gpt-5.2-chat` | 8 |
| `gpt-4.1` | 4 |
| `o3-mini` | 2 |

Suggested values for `max_parallel_embedding_calls` per model:

| Model | Suggested concurrency |
|-------|-------------------|
| `text-embedding-ada-002` | 30 |
| `text-embedding-3-large` | 50 |

These are starting points — your actual ceiling depends on your Azure deployment tier and regional quota. Above the ceiling, rate-limit retries will slow things down rather than speed them up.

---

## Extraction Parameters

Fine-tune the extraction behavior:

```toml
[extraction]
# Year range for emissions data
year_min = 2013
year_max = 2024

# Input mode: "text" (default) or "text+table"
input_mode = "text"

# Only embed documents, skip extraction (default: false)
embed_only = false

# Prompt type: "default" or "structured_json"
prompt_type = "default"

# Semantic search
# Pages sent to the LLM per report
similarity_top_k = 7
# Optional: only keep the most similar pages, e.g. 95 keeps the top 5%
# percentile_threshold = 95
# Optional: with percentile_threshold set, send at least this many pages
# similarity_min_k = 4

# Context window for semantic search (default: 0, meaning that no adjacent pages are used)
context_window = 0

# Custom path to a DuckDB embeddings file (optional)
# If omitted, uses default: data/processed/embeddings/{emb_model}_from_2025_03_06.duckdb
# embeddings_repository = "./data/processed/embeddings/custom_embeddings.duckdb"
```

`input_mode = "text+table"` needs the table dependencies and Poppler, see the [installation guide](../getting-started/installation.md).

### Page evidence mode (`scope3trace_mode`)

```toml
[extraction]
scope3trace_mode = true   # default: false
```

This mode follows [Scope3Trace](https://arxiv.org/abs/2607.17122). For each page that the semantic search selects:

1. docling splits the page into its text, its tables (as markdown) and its pictures (as image crops), and renders the whole page as an image.
2. All of it goes to `vision_llm_model` in one call per page.
3. The model lists every Scope 1, Scope 2 and Scope 3 total on the page. Each value comes with the number and unit exactly as printed, where it was found (`text`, `table` T1, `picture` P1 or `page_image`) and a verbatim evidence excerpt.
4. A rule-based check flags whether the number and the evidence really occur in the page text.

The run writes every value found on every page to `page_candidates.csv`. It does **not** deduplicate or pick final values, so `extract_and_evaluate()` skips the evaluation. See [Understanding Output](understanding-output.md#page-evidence-mode-output).

Notes:

- `input_mode` and `prompt_type` are ignored. Only Scope 3 totals are collected, not Scope 3 categories.
- It needs docling (`pip install "climatextract[tables]"`, no Poppler) and the PDF files on disk, even when their embeddings are cached.
- docling's page files are cached under `data/processed/docling_pages/<report>/page_<n>/` (`page.png`, `text.md`, `table_<k>.md`, `picture_<k>.png`), so later runs skip docling for those pages. Like the embeddings, the cache is keyed by file name: delete the folder if a PDF changes.
- With MLflow enabled, the LLM traces contain the base64 page images and get large.

---

## Output Configuration

Control where results are saved:

```toml
[output]
# Base output directory (UUID subdirectory created per run)
output_dir = "output"
```

---

## Evaluation Configuration

Configure evaluation against a gold standard:

```toml
[evaluation]
# Path to gold standard dataset
gold_standard = "data/evaluation_dataset/gold_standard.csv"
```

Evaluation runs whenever you call `extract_and_evaluate()`; `extract()` skips it.

---

## Sharing Large Files

Optional Azure Blob Storage paths for shared PDF files and embedding databases:

```toml
[datalake]
# Blob paths: "container_name" or "container_name/subfolder/path"
blob_path_pdfs = "pdfs"
blob_path_embeddings = "embeddings"
```

See [Sharing Large Files](./datalake-configuration.md) for details on setting up and using the data lake.

---

## MLflow Tracking

Optional experiment tracking with MLflow:

```toml
[mlflow]
# Experiment name
experiment_name = "/Shared/Experiments/my_experiment"
```

The tracking URI (`databricks`, `./mlruns`, or a server URL) is configured via the `MLFLOW_TRACKING_URI` environment variable in your `.env` file. See [MLflow setup](./mlflow-setup.md) for details.

---

## Full Example

Here's a complete configuration file showing all available options:

```toml
[input]
filename_list = ["/data/pdfs/company_2023_report.pdf"]

[models]
llm_model = "gpt-5-nano"
emb_model = "text-embedding-ada-002"
max_parallel_llm_prompts_running = 4
max_parallel_embedding_calls = 30
vision_llm_model = "gpt-4o"           # only used when scope3trace_mode = true

[extraction]
year_min = 2018
year_max = 2024
input_mode = "text"                   # "text" (default) or "text+table"
scope3trace_mode = false              # per-page values with evidence, no dedup (see above)
embed_only = false                    # only embed, skip extraction
prompt_type = "default"               # "default" or "structured_json"
context_window = 0                    # context window for semantic search
similarity_top_k = 7                  # pages sent to the LLM per report
# percentile_threshold = 95           # optional: keep only the top 5% of a report's pages
# similarity_min_k = 4                # optional: min pages when percentile_threshold is set
# embeddings_repository = "./data/processed/embeddings/custom_embeddings.duckdb"

[output]
output_dir = "output"

[evaluation]
gold_standard = "data/evaluation_dataset/gold_standard.csv"

[datalake]
blob_path_pdfs = "pdfs"              # "container" or "container/subfolder"
blob_path_embeddings = "embeddings"  # "container" or "container/subfolder"

[mlflow]
experiment_name = "climatextract_experiments"
```

---

## Next Steps

- [Running Extraction](running-extraction.md) – How to run the pipeline
- [Understanding Output](understanding-output.md) – What the output files contain
