# Experimentation Framework Design Document

## 1. Overview
This document outlines the design for a flexible experimentation framework capable of evaluating various LLM agents against complex, real-world datasets. The framework leverages **LangGraph** for agent orchestration and **LangSmith** for comprehensive evaluation and tracing.

## 2. Goals
- **Multi-Agent Support**: Compare different agent architectures (e.g., ReAct, Plan-and-Execute).
- **Configurable Backends**: Easily switch between LLM providers (OpenAI, Anthropic, etc.).
- **Robust Evaluation**: Support both structured (JSON/Numerical) and unstructured (Human-like text) evaluation.
- **Traceability**: detailed logs of all agent steps and tool usage.

## 3. System Architecture

```mermaid
graph TD
    User[User Configuration] --> Runner[Experiment Runner]
    Runner --> Dataset[LangSmith Dataset]
    Runner --> AgentFactory[Agent Factory]
    
    subgraph "Execution Phase"
        AgentFactory -->|Instantiates| Agent[LangGraph Agent]
        Dataset -->|Inputs| Agent
        Agent -->|Tools| Tools[Search, Calculator, etc.]
        Agent -->|Generation| Output[Agent Output]
    end
    
    subgraph "Evaluation Phase"
        Output -->|JSON Schema| StructEval[Structured Evaluator]
        Output -->|Ground Truth| NumEval[Numerical Evaluator]
        Output -->|LLM Judge| TextEval[Semantic Evaluator]
    end
    
    StructEval --> LangSmith[LangSmith Results]
    NumEval --> LangSmith
    TextEval --> LangSmith
```

## 4. Key Components

### 4.1. Agent Abstraction
To support multiple agent types, we will define a base abstract class.
- **`BaseAgent`**: Defines the interface `ainvoke(input: str) -> dict`.
- **`ReActAgent`**: Implements the standard Reasoning + Action loop using LangGraph's prebuilt React agent.
- **`PlanExecuteAgent`**: Implements a standard planner + executor architecture.

### 4.2. Configuration Management
Experiments are configured via the `ExperimentRunner` which accepts:
- **`agent_type`**: Selector for the agent class.
- **`llm_model`**: String identifier for the LangChain model (e.g., `gpt-4o`, `claude-3-5-sonnet`).
- **`prompt_template`**: Key to retrieve a specific system prompt from the registry.
- **`tools`**: List of tools enabled for the run.

### 4.3. Evaluation Pipeline
The evaluation logic is critical for "lengthy human generated responses" mixed with structured data.

#### A. Structured Evaluation (Deterministic)
We use the provided Pydantic schemas (`AnalysisReport`, etc.) to validate:
1.  **Schema Compliance**: Does the JSON match the expected structure?
2.  **Numerical Accuracy**: Are specific fields (e.g., `confidence_score`) within a tolerance of the ground truth?

#### B. Semantic Evaluation (Probabilistic)
For fields like `summary` and `rationale`, we use an **LLM-as-a-judge** approach.
- **Judge Model**: A high-capability model (e.g., GPT-4o) evaluates the text.
- **Criteria**:
    - **Factual Accuracy**: No contradictions with ground truth.
    - **Completeness**: Covers all key points.
    - **Reasoning**: Logical flow and justification.

## 5. Data Flow
1.  **Dataset Loading**: Structured examples (Input Prompt + Ground Truth JSON) are loaded into LangSmith.
2.  **Batch Execution**: The runner iterates through the dataset.
3.  **Trace Generation**: Each step (Thought, Action, Observation) is traced in LangSmith.
4.  **Grading**: The outputs are passed to the configured evaluators.
5.  **Reporting**: Results are aggregated and visualized in the LangSmith UI.

## 6. Directory Structure
```
project_root/
├── src/
│   ├── agents/          # Agent implementations
│   ├── evaluation/      # Evaluators (JSON, Numeric, LLM)
│   ├── prompts/         # Prompt templates registry
│   └── tools/           # Custom tool definitions
├── experiments/         # Experiment execution scripts
├── data/                # Sample datasets
└── tests/               # Unit tests for the framework
```
