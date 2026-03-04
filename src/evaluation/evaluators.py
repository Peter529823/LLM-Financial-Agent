import json
from typing import Any, Dict, Optional, Type
from pydantic import BaseModel, ValidationError
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from evaluation.schemas import AnalysisReport, FundamentalReport, TechnicalReport, SentimentReport, MacroReport, RegulatoryReport, PredictionReport

class Evaluator:
    """Evaluates agent outputs against ground truth."""
    
    def __init__(self, model_name: str = "gpt-4o"):
        self.llm = ChatOpenAI(model=model_name, temperature=0)
        
    def evaluate_structure(self, prediction: str, schema_class: Type[BaseModel]) -> Dict[str, Any]:
        """Validate if the prediction matches the Pydantic schema."""
        try:
            # Try to parse JSON from string if needed
            if isinstance(prediction, str):
                try:
                    data = json.loads(prediction)
                except json.JSONDecodeError:
                    return {"schema_valid": False, "error": "Invalid JSON string"}
            else:
                data = prediction
                
            # Validate against schema
            schema_class.model_validate(data)
            return {"schema_valid": True, "parsed_data": data}
        except ValidationError as e:
            return {"schema_valid": False, "error": str(e)}

    def evaluate_numericals(self, parsed_prediction: Dict[str, Any], ground_truth: Dict[str, Any], tolerance: float = 0.1) -> Dict[str, float]:
        """Compare numerical fields with a tolerance."""
        scores = {}
        for key, expected_value in ground_truth.items():
            if isinstance(expected_value, (int, float)) and key in parsed_prediction:
                actual_value = parsed_prediction[key]
                if isinstance(actual_value, (int, float)):
                    diff = abs(actual_value - expected_value)
                    # Normalize score: 1.0 if exact, 0.0 if off by > 2*tolerance (heuristic)
                    # Actually, let's just use strict tolerance check result
                    is_close = diff <= (expected_value * tolerance) if expected_value != 0 else diff <= tolerance
                    scores[f"{key}_accuracy"] = 1.0 if is_close else 0.0
                    
        return scores

    def evaluate_text_content(self, text: str, ground_truth_text: str, context: str) -> Dict[str, Any]:
        """Use LLM to evaluate the quality of text."""
        judge_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are an impartial judge evaluating the quality of a financial analysis summary."),
            ("human", """
            Context: {context}
            
            Ground Truth Summary: {ground_truth}
            
            Agent Prediction: {prediction}
            
            Evaluate the Agent Prediction based on:
            1. Factual Accuracy (0-1): Does it contradict the ground truth?
            2. Completeness (0-1): Does it cover the key points?
            3. Reasoning (0-1): Is the logic sound?
            
            Return your response in JSON format:
            {{
                "factual_accuracy": float,
                "completeness": float,
                "reasoning": float,
                "explanation": "string"
            }}
            """)
        ])
        
        chain = judge_prompt | self.llm
        response = chain.invoke({
            "context": context,
            "ground_truth": ground_truth_text,
            "prediction": text
        })
        
        try:
            content = response.content
            # Cleanup code blocks if present
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0].strip()
            elif "```" in content:
                content = content.split("```")[1].split("```")[0].strip()
                
            result = json.loads(content)
            return result
        except Exception as e:
            return {"error": f"Failed to parse judge response: {e}"}

# Main wrapper for LangSmith custom evaluator
def get_evaluator_config():
    """Returns configuration for LangSmith evaluators."""
    # This is a placeholder for how we might wrap this into LangSmith's RunEvaluator interface
    pass
