from typing import Dict, Any, List, Optional
from langchain_core.tools import BaseTool
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.prebuilt import create_react_agent
from agents.base import BaseAgent

class ReActAgent(BaseAgent):
    """ReAct Agent implementation using LangGraph."""
    
    def __init__(self, model_name: str, tools: List[BaseTool], system_prompt: str, model_provider: str = "openai", rate_limiter: Any = None):
        super().__init__(model_name, tools, system_prompt, model_provider, rate_limiter)
        
        # Initialize the LLM with dynamic provider and rate limiting
        self.llm = init_chat_model(
            model=model_name, 
            model_provider=model_provider, 
            temperature=0, 
            rate_limiter=rate_limiter
        )
        
        # Create the LangGraph agent
        # We explicitly wrap the system prompt in a SystemMessage
        self.graph = create_react_agent(self.llm, tools, prompt=system_prompt)

    def invoke(self, input_text: str) -> Dict[str, Any]:
        """Run the agent synchronously."""
        inputs = {"messages": [HumanMessage(content=input_text)]}
        # stream_mode="values" returns the full state at each step, we take the last one
        final_state = None
        for chunk in self.graph.stream(inputs, stream_mode="values"):
            final_state = chunk
            
        if final_state and "messages" in final_state:
            return {"output": final_state["messages"][-1].content}
        return {"output": "Error: No output generated."}

    async def ainvoke(self, input_text: str) -> Dict[str, Any]:
        """Run the agent asynchronously."""
        inputs = {"messages": [HumanMessage(content=input_text)]}
        final_state = None
        async for chunk in self.graph.astream(inputs, stream_mode="values"):
            final_state = chunk
            
        if final_state and "messages" in final_state:
            return {"output": final_state["messages"][-1].content}
        return {"output": "Error: No output generated."}
