from typing import Any
from smolagents import CodeAgent, TransformersModel, tool, AgentText, InferenceClientModel
from dotenv import load_dotenv
import os

load_dotenv()

#local model
coder_model= TransformersModel(
    model_id= "Qwen/Qwen2.5-0.5B-Instruct"
)

# #inference client model
# hf_token= os.getenv("HUGGINGFACE_TOKEN")
# coder_model= InferenceClientModel(
#     model_id="Qwen/Qwen2.5-Coder-32B-Instruct",
#     api_key=hf_token
# )

#final answer check function. Checks if final answer is a valid int

def is_completed(final_answer: Any, agent_memory=None)-> bool:
    final_answer= str(final_answer)
    try:
        int(final_answer.strip())
        return True
    except ValueError:
        return False
    
#tool function for summing two ints. Has to be documented in Google docstring form
@tool
def sum_ints(a: int, b: int)-> int:
    """
    Returns the sum of two integers.
    Example: sum(3, 5) returns 8
    Args:
      a (int): The first integer
      b (int): The second integer
    """
    return a + b

#CodeAgent with custom final answer check and tool for summing
agent= CodeAgent(
    provide_run_summary=True, model=coder_model,
    tools=[
        sum_ints
    ],
    final_answer_checks= [is_completed]
)

result: AgentText= agent.run(
    "Count: 3 + 5"
)
print(result)



"""
Defining a code agent:
agent = CodeAgent(
    additional_authorized_imports = ["math", "numpy"],    
    model = coder_model,    
    tools = [] # List of tools
)
"""

# defining tools:
# @tool
# def search_web(query: str) -> str:
# """
# Performs a web search and 
# returns a brief result.
# Args:   
#   query (str): Search query.
# Example:
#  search_web("weather in Rome") → "Today in Rome it's +22°C and sunny.
# """"
# .....

"""
executor
CodeAgent(executor_type='local')
For production use, use docker or e2b
"""

"""
prompts
print(agent.system_prompt)
Modify:
agent.prompt_templates["system_prompt"] =\prompt + "\n\n" +\ "Some additional text to the system prompt."
"""

"""
memory
memory= agent.memory
for item in memory.steps:
    print(item)
"""