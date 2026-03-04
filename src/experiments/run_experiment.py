import sys
import os

# Add src directory to sys.path to allow relative clean imports (from agents...)
# when running directly as a script
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.abspath(os.path.join(current_dir, ".."))
if src_dir not in sys.path:
    sys.path.append(src_dir)

import argparse
import json
import uuid
from typing import Dict, Any
from dotenv import load_dotenv
from langsmith import Client, evaluate, EvaluationResult
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langchain_core.rate_limiters import InMemoryRateLimiter

from agents.react_agent import ReActAgent
from agents.simple_agent import SimpleAgent
from tools.custom_tools import get_tools
from prompts.templates import PromptRegistry
from evaluation.evaluators import Evaluator
from tools.polygon_fetcher import get_fundamentals
from tools.sec_edgar_fetcher import get_risk_factors, get_recent_filings

load_dotenv()

# Setup LangSmith Client
client = Client()


def infer_model_provider(model_name: str) -> str:
    """Infer the model provider from the model name."""
    if "gpt" in model_name.lower() or "o1" in model_name.lower():
        return "openai"
    elif "claude" in model_name.lower():
        return "anthropic"
    elif "gemini" in model_name.lower():
        return "google_vertexai"
    return "openai"  # Default fallback

from datetime import datetime

# ... imports ...

def run_experiment(
    agent_type: str, 
    dataset_path: str, 
    llm_model: str, 
    model_provider: str = None, 
    prompt_template: str = None, 
    rate_limit_rps: float = None,
    dataset_split: str = None
):
    """Main function to run the experiment."""
    # 1. Infer Model Provider
    if not model_provider:
        model_provider = infer_model_provider(llm_model)

    print(f"Starting experiment with Agent: {agent_type}, Model: {llm_model} ({model_provider})")
    
    # 2. Configure Rate Limiter
    rate_limiter = None
    if rate_limit_rps:
         print(f"Rate limiting enabled: {rate_limit_rps} requests/second")
         rate_limiter = InMemoryRateLimiter(
            requests_per_second=rate_limit_rps,
            check_every_n_seconds=0.1,
            max_bucket_size=1  # Conservative bucket size
        )

    # 3. Load or Create Dataset
    # We use the filename as the dataset name for consistency, or a default
    base_name = os.path.basename(dataset_path).replace(".jsonl", "")
    dataset_name = f"{agent_type}-{base_name}"
    
    print(f"Checking for dataset: {dataset_name}...")
    try:
        if client.has_dataset(dataset_name=dataset_name):
             print(f"Dataset '{dataset_name}' exists. Reusing it.")
        else:
             print(f"Dataset '{dataset_name}' not found. Creating it.")
             dataset = client.create_dataset(dataset_name=dataset_name, description="Financial Analysis Experiments")
             
             with open(dataset_path, "r") as f:
                for line in f:
                    item = json.loads(line)
                    inputs = item.get("inputs", {"input": item.get("input")})
                    output_val = item.get("outputs", item.get("expected_output"))
                    if isinstance(output_val, str):
                        outputs = {"output": output_val}
                    else:
                        outputs = output_val
                    
                    client.create_example(
                        inputs=inputs,
                        outputs=outputs,
                        dataset_id=dataset.id
                    )
    except Exception as e:
         print(f"Error checking/creating dataset: {e}")
         # Fallback to creating unique if main fails? or just raise
         raise e

    # 3. Resolve Prompt Template
    prompt_name = prompt_template
    if not prompt_name:
        if agent_type == "fundamentals":
            prompt_name = "investment_analyst"
        else:
            prompt_name = "react_base"
            
    system_prompt = PromptRegistry.get_prompt(prompt_name)

    # 4. Initialize Agent
    tools = get_tools()
    
    if agent_type == "fundamentals":
        tools = [get_fundamentals, get_risk_factors, get_recent_filings]
        agent = ReActAgent(
            model_name=llm_model, 
            tools=tools, 
            system_prompt=system_prompt,
            model_provider=model_provider,
            rate_limiter=rate_limiter
        )
    elif agent_type == "react":
        agent = ReActAgent(
            model_name=llm_model, 
            tools=tools, 
            system_prompt=system_prompt,
            model_provider=model_provider,
            rate_limiter=rate_limiter
        )
    elif agent_type == "simple":
        agent = SimpleAgent(
            model_name=llm_model, 
            tools=[], 
            system_prompt=system_prompt,
            model_provider=model_provider,
            rate_limiter=rate_limiter
        )
    else:
        raise ValueError(f"Unknown agent type: {agent_type}")

    # 3. Define Evaluators
    evaluator_engine = Evaluator(model_name=llm_model)

    def correctness_evaluator(run, example) -> EvaluationResult:
        """LangSmith wrapper for our custom evaluators."""
        try:
            agent_output = run.outputs["output"]
            
            # Helper to get content from example outputs (messages list or dict)
            ground_truth_text = ""
            if example.outputs:
                if "messages" in example.outputs:
                     msgs = example.outputs["messages"]
                     if msgs and hasattr(msgs[0], "content"):
                         ground_truth_text = msgs[0].content
                     elif msgs and isinstance(msgs[0], dict):
                         ground_truth_text = msgs[0].get("content", "")
                elif "summary" in example.outputs:
                    ground_truth_text = example.outputs["summary"]
                else:
                    ground_truth_text = str(example.outputs)

            # Get input text for context
            input_text = ""
            if example.inputs:
                 if "messages" in example.inputs:
                     # ... extraction logic similar to above ...
                     input_text = str(example.inputs["messages"])
                 else:
                     input_text = str(example.inputs.get("input", ""))

            # Evaluate
            text_result = evaluator_engine.evaluate_text_content(
                text=str(agent_output),
                ground_truth_text=ground_truth_text,
                context=input_text
            )
            
            score = text_result.get("factual_accuracy", 0.5)
            # Ensure score is float
            if isinstance(score, str):
                try:
                    score = float(score)
                except:
                    score = 0.5

            return EvaluationResult(key="correctness", score=score, comment=str(text_result))
            
        except Exception as e:
            return EvaluationResult(key="correctness", score=0.0, comment=f"Error: {e}")

    # 4. Run Evaluation
    print("Running evaluation...")
    
    # Adapter for agent.invoke to accept inputs correctly
    def agent_adapter(inputs):
        # inputs from dataset can be {"input": "..."} or {"input": {"ticker": "...", ...}}
        raw_input = inputs.get("input")
        
        # Handle Structured Input (Dict) -> Convert to String Prompt
        if isinstance(raw_input, dict):
            # Validate Agent Match
            requested_agent = raw_input.get("agent_name")
            if requested_agent and requested_agent != agent_type:
                raise ValueError(
                    f"Agent Mismatch: Input requests '{requested_agent}' but experiment is running '{agent_type}'. "
                    "Please run with the correct agent_type or use a router."
                )

            ticker = raw_input.get("ticker", "Unknown")
            start_date = raw_input.get("start_date")
            end_date = raw_input.get("end_date")
            
            # Construct natural language query
            if start_date and end_date:
                query = f"Analyze parameters for {ticker} from {start_date} to {end_date}"
            elif start_date:
                query = f"Analyze parameters for {ticker} starting from {start_date}"
            else:
                query = f"Analyze parameters for {ticker}"
                
            return agent.invoke(query)
            
        # Handle String Input
        elif isinstance(raw_input, str):
             return agent.invoke(raw_input)
             
        # Handle Messages format (legacy/chat)
        elif "messages" in inputs:
             # Extract text from last user message
             msgs = inputs["messages"]
             last_msg = msgs[-1] if msgs else ""
             content = last_msg.content if hasattr(last_msg, "content") else last_msg.get("content", "")
             return agent.invoke(content)
        else:
             return agent.invoke(str(inputs))

    # Experiment Name Format: {agent}_{llm}_{dataset}_{timestamp}
    timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    experiment_name = f"{dataset_name}_{llm_model}_{timestamp}"

    # Handle Splits if provided
    # Note: client.list_examples returns an iterable, evaluate expects data=dataset_name
    # If using splits, we might need to filter manually or use data argument if LangSmith supports it directly
    # For evaluate(), 'data' argument usually implies the dataset name. 
    # To filter by splits, strictly speaking evaluate() might not support it directly in older versions?
    # But usually it respects the dataset filtering if passed as an iterable of examples.
    # Let's keep it simple: pass dataset_name to evaluate() and hope newer sdk supports checking splits,
    # OR we list examples filtered by split and pass THAT to evaluate.
    
    data_source = dataset_name
    if dataset_split:
        print(f"Using dataset split: {dataset_split}")
        # If split is specified, we fetch examples filtered by split and pass them as data
        data_source = list(client.list_examples(dataset_name=dataset_name, splits=[dataset_split]))

    results = evaluate(
        agent_adapter,
        data=dataset_name,
        evaluators=[],
        experiment_prefix=experiment_name,
        max_concurrency=4 # limit concurrency
    )
    
    return results, results.experiment_name

def save_golden_logs(experiment_name: str, output_dir: str, dataset_path: str, update_dataset: bool = False):
    """Fetch runs from LangSmith and save golden logs."""
    import time
    print("Waiting 5 seconds for LangSmith runs to persist...")
    time.sleep(5)

    client = Client()
    runs = list(client.list_runs(project_name=experiment_name))
    print(f"Fetched {len(runs)} execution traces.")
    
    root_runs = [r for r in runs if r.parent_run_id is None]
    
    golden_run_data = []
    golden_outputs = []
    new_outputs_by_ticker = {}

    for run in root_runs:
        output_content = run.outputs.get("output") if run.outputs else None
        
        parsed_output = None
        if isinstance(output_content, str):
            try:
                clean = output_content.replace("```json", "").replace("```", "").strip()
                parsed_output = json.loads(clean)
            except:
                parsed_output = output_content
        elif isinstance(output_content, dict):
            parsed_output = output_content
            
        ticker = None
        if parsed_output and isinstance(parsed_output, dict):
            ticker = parsed_output.get("ticker")
        
        golden_run_data.append({
            "run_id": str(run.id),
            "parameters": {
                "agent_type": "fundamentals", # We might want to pass this in
                "experiment_name": experiment_name
            },
            "input": run.inputs,
            "output": parsed_output,
            "full_output_raw": output_content
        })
        
        if ticker:
            new_outputs_by_ticker[ticker] = parsed_output

    # Update Dataset if requested
    if update_dataset:
        try:
            # 1. Update Local File
            current_dataset = []
            with open(dataset_path, "r") as f:
                for line in f:
                    if not line.strip(): continue
                    current_dataset.append(json.loads(line))
            
            with open(dataset_path, "w") as f:
                for row in current_dataset:
                    t = row.get("input", {}).get("ticker")
                    if t and t in new_outputs_by_ticker:
                        row["expected_output"] = new_outputs_by_ticker[t]
                    f.write(json.dumps(row) + "\n")
            print(f"Updated local dataset {dataset_path} with new golden outputs.")

            # 2. Update LangSmith Dataset
            print("Syncing updates to LangSmith dataset...")
            updated_count = 0
            for run in root_runs:
                if run.reference_example_id and run.outputs:
                    # Update the example with the run's output
                    try:
                        client.update_example(
                            example_id=run.reference_example_id,
                            outputs=run.outputs
                        )
                        updated_count += 1
                    except Exception as e:
                        print(f"Failed to update example {run.reference_example_id}: {e}")
            print(f"Updated {updated_count} examples in LangSmith.")

        except FileNotFoundError:
            print(f"Warning: Dataset {dataset_path} not found. Skipping update.")

    # Always generate summary output files
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate golden_output.json (Summary) from runs
    for ticker, out in new_outputs_by_ticker.items():
        golden_outputs.append({
            "input": {"ticker": ticker, "agent_name": "fundamentals"},
            "expected_output": out
        })

    with open(os.path.join(output_dir, "golden_run.json"), "w") as f:
        json.dump(golden_run_data, f, indent=2)
    
    with open(os.path.join(output_dir, "golden_output.json"), "w") as f:
        json.dump(golden_outputs, f, indent=2)
        
    print(f"Saved golden logs to {output_dir}/")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run LLM Experiment")
    parser.add_argument("--agent_type", type=str, default="react", help="Type of agent (react, simple, fundamentals)")
    parser.add_argument("--llm_model", type=str, default="gpt-4o", help="LLM to use (e.g., gpt-4o, claude-3-5-sonnet)")
    parser.add_argument("--dataset_path", type=str, default="data/regression.jsonl", help="Path to input dataset")
    
    # Optional arguments
    parser.add_argument("--model_provider", type=str, default=None, help="Model provider (auto-inferred if not set)")
    parser.add_argument("--prompt_template", type=str, default=None, help="Prompt template name (auto-selected based on agent type if not set)")
    parser.add_argument("--rate_limit_rps", type=float, default=None, help="Rate limit in requests per second (e.g. 0.5)")
    parser.add_argument("--dataset_split", type=str, default=None, help="Dataset split to use (e.g. 'train', 'test')")
    
    # Output Capture arguments
    parser.add_argument("--capture_traces", action="store_true", help="Enable capturing tool traces to output directory")
    parser.add_argument("--save_run_logs", action="store_true", help="Fetch and save full run logs to output directory")
    parser.add_argument("--update_dataset", action="store_true", help="Update input dataset with new golden outputs")
    parser.add_argument("--output_dir", type=str, default="output", help="Directory for captured outputs")

    args = parser.parse_args()
    
    # Check for API Keys
    provider = args.model_provider or infer_model_provider(args.llm_model)
    if provider == "openai" and not os.getenv("OPENAI_API_KEY"):
         print("Warning: OPENAI_API_KEY not found in environment.")
    elif provider == "anthropic" and not os.getenv("ANTHROPIC_API_KEY"):
         print("Warning: ANTHROPIC_API_KEY not found in environment.")
    
    # Handle Trace Capture
    if args.capture_traces:
        os.environ["CAPTURE_TOOL_OUTPUT"] = "1"
        os.makedirs(args.output_dir, exist_ok=True)
        trace_file = os.path.join(args.output_dir, "tool_traces.jsonl")
        if os.path.exists(trace_file):
            os.remove(trace_file)
        print(f"Tool trace capture enabled. Logs will be in {trace_file}")

    results, experiment_name = run_experiment(
        agent_type=args.agent_type,
        dataset_path=args.dataset_path,
        llm_model=args.llm_model,
        model_provider=args.model_provider,
        prompt_template=args.prompt_template,
        rate_limit_rps=args.rate_limit_rps,
        dataset_split=args.dataset_split
    )
    
    # Handle Log Saving
    if args.save_run_logs or args.update_dataset:
        save_golden_logs(experiment_name, args.output_dir, args.dataset_path, args.update_dataset)
