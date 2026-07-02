import os
from dotenv import load_dotenv
from datetime import datetime
from typing import List
from smolagents import CodeAgent, tool, TransformersModel
from transformers import pipeline
import pandas as pd

load_dotenv()

MODEL_ID = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
# MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"


@tool
def cv_list_tool(csv_file_name: str) -> List[str]:
    """
    Returns a list of CVs from a CSV file line by line.

    Args:
        csv_file_name: The name of the CSV file containing CVs.

    Returns:
        A list of strings where each string represents one CV record.
    """
    df = pd.read_csv(csv_file_name)
    cv_list = df.to_dict(orient='records')
    return [str(cv) for cv in cv_list]


# Local pipeline for CV matching
cv_match_pipeline = pipeline(
    "text-generation",
    model="Qwen/Qwen2.5-0.5B-Instruct",
    device_map="auto"
)


@tool
def cv_match_tool(requirement: str, cv_text: str) -> int:
    """
    Returns an integer from 0 to 5 indicating how well a CV matches a requirement.
    0 means no match, 5 means perfect match.

    Args:
        requirement: The job requirement or criteria to evaluate the CV against.
        cv_text: The CV text of the candidate to evaluate.

    Returns:
        An integer score between 0 (no match) and 5 (perfect match).
    """
    prompt = f"""
    You are an HR specialist. Carefully analyze the following candidate CV and decide if
    it meets the requirement below.
    0 means no match
    1 means very weak match
    2 means weak match
    3 means moderate match
    4 means strong match
    5 means perfect match

    Return an integer from 0 to 5.

    Requirement: {requirement}
    CV: {cv_text}
    Does the CV match the Requirement? Answer only integer from 0 to 5.
    """

    response = cv_match_pipeline(
        prompt,
        max_new_tokens=3,
        do_sample=False,          # use do_sample=False instead of temperature=0.0
        return_full_text=False    # only return the newly generated tokens
    )[0]["generated_text"].strip()

    try:
        response_int = int("".join(filter(str.isdigit, response)))
        current_time_str = datetime.now().strftime("%H:%M:%S")
        print(f"[{current_time_str}] CV match tool response: {response_int}")
        return min(max(response_int, 0), 5)
    except ValueError:
        return 0


# Local TransformersModel for HR Agent
coder_model = TransformersModel(
    model_id=MODEL_ID,
    device_map="auto"
)

hr_agent = CodeAgent(
    provide_run_summary=True,
    model=coder_model,
    tools=[cv_list_tool, cv_match_tool],
    planning_interval=1
)

task = "Find top 5 candidates who match the requirement"
candidate_requirement = "Machine Learning Engineer"

prompt = hr_agent.system_prompt
prompt_add = (
    "Create a list of candidates who match the requirement.\n"
    "Use passed cv_extractor_tool function on final stage: "
    "Like this: final_answer(response)\n"
    "Don't use any 'import csv' or other import statements in your code!\n"
    "Use final_answer(...) function to return the final answer.\n"
)
hr_agent.prompt_templates["system_prompt"] = prompt + f"\n{prompt_add}"
current_file_path = os.path.dirname(os.path.abspath(__file__))

result = hr_agent.run(
    task,
    additional_args={
        "developer cvs": f"{current_file_path}/data/developers_cvs.csv",
        "managers cvs":  f"{current_file_path}/data/managers_cvs.csv",
        "requirement":   candidate_requirement
    }
)

print("Result: ")
print(result)