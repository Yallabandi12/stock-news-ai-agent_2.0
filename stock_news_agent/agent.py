from google.adk.agents.llm_agent import Agent
from google.adk.models.lite_llm import LiteLlm
from dotenv import load_dotenv

from .stock_analysis_agent import stock_analysis_agent

load_dotenv()

OPENAI_MODEL = LiteLlm(model="openai/gpt-4o-mini")

root_agent = Agent(
    name="stock_news_orchestrator",
    model=OPENAI_MODEL,
    description="Root agent that coordinates stock news analysis.",
    instruction="""
    You are the root agent for a stock news analysis system.

    When the user enters a stock ticker or company name, delegate the task
    to the stock_analysis_agent.

    Return the final result clearly.
    """,
    sub_agents=[stock_analysis_agent],
)