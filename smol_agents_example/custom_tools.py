from smolagents import tool
from huggingface_hub import list_models
from smolagents import CodeAgent, TransformersModel, LiteLLMModel
import torch
import os
from dotenv import load_dotenv

@tool
def model_download_tool(task: str) -> str:
    """
    This is a tool that returns the most downloaded model of a given task on the Hugging Face Hub.
    It returns the name of the checkpoint.

    Args:
        task: The task for which to get the download count.
    """
    most_downloaded_model = next(iter(list_models(filter=task, sort="downloads")))
    return most_downloaded_model.id

if __name__ == "__main__":
    load_dotenv()
    api_key= os.getenv("GEMINI_API_KEY")
    model= LiteLLMModel(
        model_id="gemini/gemini-2.5-flash",
        api_key=api_key
    )

    # MODEL_ID = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
    # device = "cuda" if torch.cuda.is_available() else "cpu"
    # model= TransformersModel(
    #     model_id= MODEL_ID, device_map=device,
    #     torch_dtype=torch.float16 if device == "cuda" else torch.float32
    # )
    
    agent= CodeAgent(
        tools=[model_download_tool], 
        planning_interval=1,
        model= model)
    
    agent.run(
        "Can you give me the name of the model that has the most downloads in the 'text-to-video' task on the Hugging Face Hub?"
    )

