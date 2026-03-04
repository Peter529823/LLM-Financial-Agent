from abc import ABC, abstractmethod
from typing import Dict, Any, List
from langchain_core.tools import BaseTool

class BaseAgent(ABC):
    """Abstract base class for agents."""
    
    def __init__(self, model_name: str, tools: List[BaseTool], system_prompt: str, model_provider: str = "openai", rate_limiter: Any = None):
        self.model_name = model_name
        self.tools = tools
        self.system_prompt = system_prompt
        self.model_provider = model_provider
        self.rate_limiter = rate_limiter
        
    @abstractmethod
    def invoke(self, input_text: str) -> Dict[str, Any]:
        """Run the agent synchronously."""
        pass

    @abstractmethod
    async def ainvoke(self, input_text: str) -> Dict[str, Any]:
        """Run the agent asynchronously."""
        pass
