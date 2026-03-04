# LLM Financial Agent Experimentation Framework

A flexible framework for designing, testing, and evaluating LLM agents for financial analysis using **LangGraph** and **LangSmith**.

## Overview

This project provides a robust environment for:
- Building specialized agents (e.g., Fundamentals Analyst, Sentiment Analyst).
- Orchestrating multi-agent workflows using LangGraph.
- Systematically evaluating agent performance against labeled datasets using LangSmith.

## Setup

1.  **Install Dependencies**:
    ```bash
    uv sync
    ```

2.  **Environment Configuration**:
    Create a `.env` file with your API keys:
    ```bash
    LANGCHAIN_TRACING_V2=true
    LANGCHAIN_ENDPOINT="https://api.smith.langchain.com"
    LANGCHAIN_API_KEY="your-langchain-key"
    LANGCHAIN_PROJECT="llm-finagent-experiment"
    OPENAI_API_KEY="your-openai-key"
    POLYGON_API_KEY="your-polygon-key"
    ```

## Usage

### 1. Creating and Adding Experiments & Examples

Experiments are data-driven. You define "Examples" (Input + Expected Output) which form a "Dataset".

-   **Data Format**: Store your test cases in `data/*.jsonl` (JSON Lines format).
    ```json
    {
      "input": {
        "ticker": "AAPL",
        "start_date": "2025-01-01",
        "end_date": "2026-01-01",
        "agent_name": "fundamentals"
      },
      "expected_output": {
        "summary": "Apple Inc. (AAPL) has strong fundamentals...",
        "directional_signal": 1.0,
        "key_metrics": {"pe_ratio": 30.5}
      }
    }
    ```

-   **Adding New Agents**:
    1.  Define tools in `src/tools/`.
    2.  Add a prompt template to `src/prompts/templates.py`.
    3.  Implement the agent logic or usage configuration in `src/experiments/run_experiment.py`.

### 2. Creating and Running Experiments

Use the `run_experiment.py` script to execute experiments. This script orchestrates the agent, runs it against the dataset, and logs results to LangSmith.

**Basic Command:**
```bash
uv run python src/experiments/run_experiment.py --agent_type <type> --dataset_path <path>
```

**Key Arguments:**
-   **`--agent_type`**: Agent to test (`fundamentals`, `react`, `simple`).
-   **`--dataset_path`**: Path to test cases (e.g., `data/regression.jsonl`).
-   **`--llm_model`**: LLM model to use (default: `gpt-4o`).
-   **`--rate_limit_rps`**: Rate limit in requests per second (e.g., `0.5`).
-   **`--capture_traces`**: Save raw tool traces to `output/`.
-   **`--save_run_logs`**: Save full experiment logs to `output/`.

*Note: Each run generates a unique experiment name in LangSmith following the pattern: `{agent_type}_{llm_model}_{dataset_name}_{timestamp}`.*

### 3. Execution Examples

**Run Fundamentals Agent (Regression Test):**
```bash
uv run python src/experiments/run_experiment.py \
    --agent_type fundamentals \
    --dataset_path data/regression.jsonl
```

**Run with Rate Limiting (Recommended for massive runs):**
```bash
uv run python src/experiments/run_experiment.py \
    --agent_type fundamentals \
    --dataset_path data/regression.jsonl \
    --rate_limit_rps 0.5
```

**Run with Different Models:**
```bash
# GPT-3.5 Turbo
uv run python src/experiments/run_experiment.py --agent_type fundamentals --llm_model gpt-3.5-turbo

# Claude 3.5 Sonnet
uv run python src/experiments/run_experiment.py --agent_type fundamentals --llm_model claude-3-5-sonnet
```

## Directory Structure

-   `src/agents/`: Agent implementations (`ReActAgent`, `BaseAgent`).
-   `src/tools/`: Tool definitions (`polygon_fetcher`, `sec_edgar_fetcher`).
-   `src/prompts/`: Prompt templates registry.
-   `src/experiments/`: Experiment execution scripts.
-   `data/`: Input datasets.
-   `output/`: Generated run outputs, logs, and golden data.

### 4. Regenerating Golden Data & Capturing Logs

To capture detailed tool execution logs and regenerate "Golden" outputs:

```bash
# To just capture logs and generated golden output files (does NOT update dataset)
uv run python src/experiments/run_experiment.py --agent_type fundamentals --capture_traces --save_run_logs

# To ALSO update the dataset with new golden outputs
uv run python src/experiments/run_experiment.py --agent_type fundamentals --capture_traces --save_run_logs --update_dataset
```

These commands will:
1.  Run the experiment.
2.  Capture tool traces to `output/tool_traces.jsonl`.
3.  Fetch agent execution logs from LangSmith.
4.  Generate `output/golden_run.json` and `output/golden_output.json`.
5.  If `--update_dataset` is provided, update `data/dataset.jsonl` with new expected outputs.

Arguments:
- `--capture_traces`: Enables tool output logging.
- `--save_run_logs`: Fetches and saves full execution runs.
- `--update_dataset`: Updates the input dataset file with new golden outputs.
- `--output_dir`: Directory to save outputs (default: `output/`).
