from typing import Dict, Any, List, Optional
from langchain_core.tools import BaseTool
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage
from agents.base import BaseAgent

class SimpleAgent(BaseAgent):
    """A simple agent that invokes the LLM directly without tools."""
    
    def __init__(self, model_name: str, tools: List[BaseTool], system_prompt: str, model_provider: str = "openai", rate_limiter: Any = None):
        super().__init__(model_name, tools, system_prompt, model_provider, rate_limiter)
        
        self.llm = init_chat_model(
            model=model_name, 
            model_provider=model_provider, 
            temperature=0, 
            rate_limiter=rate_limiter
        )

    def invoke(self, input_text: str) -> Dict[str, Any]:
        """Run the agent synchronously."""
        messages = [
            SystemMessage(content=self.system_prompt),
            HumanMessage(content=input_text)
        ]
        response = self.llm.invoke(messages)
        return {"output": response.content}

    async def ainvoke(self, input_text: str) -> Dict[str, Any]:
        """Run the agent asynchronously."""
        messages = [
            SystemMessage(content=self.system_prompt),
            HumanMessage(content=input_text)
        ]
        response = await self.llm.ainvoke(messages)
        return {"output": response.content}
