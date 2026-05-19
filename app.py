import os
from typing import TypedDict

from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv

from openai import OpenAI

from langgraph.graph import StateGraph, END

load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY")
)

app = FastAPI(
    title="AegisFlow Multi-Agent Demo"
)

class RequirementRequest(BaseModel):
    requirement: str

class AgentState(TypedDict):
    requirement: str
    tasks: str
    code: str
    review: str
    test_result: str

def planner_agent(state: AgentState):
    requirement = state["requirement"]

    prompt = f"""
    你是资深 Tech Lead。

    请将以下需求拆分为研发任务。

    输出格式：
    1.xxx
    2.xxx
    3.xxx

    需求：
    {requirement}
    """

    result = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    tasks = result.choices[0].message.content

    return {
        "tasks": tasks
    }

def coding_agent(state: AgentState):
    tasks = state["tasks"]

    prompt = f"""
    你是资深 Python 后端工程师。

    请根据以下任务生成 FastAPI 示例代码。

    任务：
    {tasks}
    """

    result = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    code = result.choices[0].message.content

    return {
        "code": code
    }

def review_agent(state: AgentState):
    code = state["code"]

    prompt = f"""
    请对以下代码执行 Code Review。

    输出：
    - 优点
    - 风险
    - 改进建议

    代码：
    {code}
    """

    result = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    review = result.choices[0].message.content

    return {
        "review": review
    }

def qa_agent(state: AgentState):
    code = state["code"]

    prompt = f"""
    请分析以下代码是否能够通过基础测试。

    输出：
    - 是否可运行
    - 潜在 Bug
    - 测试建议

    代码：
    {code}
    """

    result = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    test_result = result.choices[0].message.content

    return {
        "test_result": test_result
    }

workflow = StateGraph(AgentState)

workflow.add_node("planner", planner_agent)
workflow.add_node("coding", coding_agent)
workflow.add_node("review", review_agent)
workflow.add_node("qa", qa_agent)

workflow.set_entry_point("planner")

workflow.add_edge("planner", "coding")
workflow.add_edge("coding", "review")
workflow.add_edge("review", "qa")
workflow.add_edge("qa", END)

agent_graph = workflow.compile()

@app.get("/")
def health_check():
    return {
        "status": "running",
        "service": "AegisFlow"
    }

@app.post("/run")
def run_agents(req: RequirementRequest):

    result = agent_graph.invoke({
        "requirement": req.requirement
    })

    return {
        "requirement": req.requirement,
        "tasks": result.get("tasks"),
        "generated_code": result.get("code"),
        "review": result.get("review"),
        "qa": result.get("test_result")
    }
