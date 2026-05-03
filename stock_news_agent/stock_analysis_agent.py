import os
import requests
from datetime import datetime, timedelta

from google.adk.agents.llm_agent import Agent
from google.adk.models.lite_llm import LiteLlm

OPENAI_MODEL = LiteLlm(model="openai/gpt-4o-mini")


def fetch_stock_news(ticker: str) -> dict:
    """
    Fetches recent stock news from Finnhub for the past 3 days.
    """
    api_key = os.getenv("FINNHUB_API_KEY")

    if not api_key:
        return {"error": "FINNHUB_API_KEY is missing in .env file."}

    ticker = ticker.upper().strip()

    end_date = datetime.now().date()
    start_date = end_date - timedelta(days=3)

    url = "https://finnhub.io/api/v1/company-news"

    params = {
        "symbol": ticker,
        "from": str(start_date),
        "to": str(end_date),
        "token": api_key,
    }

    response = requests.get(url, params=params)

    if response.status_code != 200:
        return {
            "ticker": ticker,
            "error": f"Finnhub API error: {response.status_code}",
            "details": response.text,
        }

    news_data = response.json()

    if not news_data:
        return {
            "ticker": ticker,
            "date_range": f"{start_date} to {end_date}",
            "message": "No news found for the past 3 days.",
            "articles_used": [],
        }

    articles_used = []

    for index, article in enumerate(news_data[:10], start=1):
        articles_used.append({
            "article_number": index,
            "headline": article.get("headline", "No headline available"),
            "summary": article.get("summary", "No summary available"),
            "source": article.get("source", "Unknown source"),
            "url": article.get("url", "No URL available"),
            "published_datetime": article.get("datetime", "Unknown datetime"),
        })

    return {
        "ticker": ticker,
        "date_range": f"{start_date} to {end_date}",
        "total_articles_found": len(news_data),
        "articles_used_count": len(articles_used),
        "articles_used": articles_used,
    }


stock_analysis_agent = Agent(
    name="stock_analysis_agent",
    model=OPENAI_MODEL,
    description="Fetches recent stock news and provides summary plus positive and negative sentiment scores.",
    instruction="""
    You are a stock news analysis agent.

    When the user provides a stock ticker:
    1. Use the fetch_stock_news tool.
    2. Analyze only the articles returned by the tool.
    3. Provide a brief news summary of approximately 50 words.
    4. Provide two separate sentiment scores:
       - Positive Sentiment Score: 0 to 10
       - Negative Sentiment Score: 0 to 10
    5. List the exact news articles used in the analysis.
    6. Mention 2-3 key reasons supporting the scores.

    Important:
    - Do not invent news articles.
    - Use only the articles returned by the tool.
    - If no articles are found, say no recent news was available.
    - Keep the summary around 50 words.

    Output format:

    Stock:
    Date Range:
    News Summary:

    Positive Sentiment Score:
    Negative Sentiment Score:

    Key Reasons:
    1.
    2.
    3.

    News Articles Used:
    1. Headline:
       Source:
       URL:
    2. Headline:
       Source:
       URL:
    """,
    tools=[fetch_stock_news],
)