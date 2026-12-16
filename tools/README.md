# tools

A shared toolbox of small CLI utilities, callable directly by both the human and the assistant (and, eventually, by Praxis models at inference time) so neither side has to relay numbers off charts or read/copy/paste data between contexts. Each tool is single-purpose and runs as `python tools/<name>.py`.

## Conventions

- **Naming**: verb-prefixed (`fetch_metrics.py`, `get_runs.py`, ...), not bare nouns. Tools read as actions; this also leaves room for them to land in a model-callable tool schema later without renaming.
- **Dependencies**: prefer stdlib. A tool should run from a clean checkout without forcing the user into the project venv or a heavy install.
- **Output**: human-readable by default, with a `--json` flag when the tool produces structured data the assistant might want to parse.
- **Scope**: small and focused. New capability = new file, not a new flag on an existing tool.

## Available tools

- `fetch_metrics.py` - hits the running web app's `/api/metrics` (and `/api/dynamics` with `--dynamics`) and prints a per-series summary table (n, latest, first, min/max, slope per 1k steps, missing count, unicode sparkline) for the current run or `--run <hash>`. Pass `--filter <regex>` to narrow series, `--json` for machine output, `--host host:port` to point at a non-default server.
- `format_experiments.py` - rewrites the git-tracked experiment configs in the documented format (the same pass `./launch` runs on startup), so a change to a flag's documentation can be reviewed as a diff. `--check` reports which files are stale without writing. Gitignored experiments are never touched.
- `generate_print_samples.py` - materializes the default `print` data (25 formats x N) and traces the engagement reward over it, to eyeball the dynamics before any model exists.
- `probe_exact_match.py` - the exact-match reward probe from `next/exact_match_reward.md`. `index` draws the run's own data mix and builds nested suffix arrays under `build/exact_match/`, `sample` draws continuations from a checkpoint, and `score` reports the longest-corpus-match reward per arm and index size, plus within-prompt stats against an independent judge LM.
- `probe_contextualization.py` - the contextualization index behind the `mean_of_meanings` paper: for each layer of each Hugging Face model given (`name` or `name@revision`), the share of a WiC word's hidden-state variance its identity leaves unexplained (1 - adjusted eta^2), with Word-in-Context sense-separation AUC and sense-retrieval MRR. Appends one JSON row per layer to the output file.
- `index_kb.py` - builds the knowledge-base FTS5 search index the web app serves at `/api/kb/search`, reading `docs/`, `next/`, and `build/runs/` directly.

> The paper's living-document inputs (`variables.tex`, `framing.tex`, `geometries.tex`, `inlines.tex`) are no longer tools - they are part of the codebase under `praxis/pillars/`. Regenerate them with `python -m praxis.pillars.build`, then build the PDF.
