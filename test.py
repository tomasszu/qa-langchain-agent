import os
import urllib.error
import urllib.request

import creds

"""
This code aims to force the model to use the tools that have been given, instead of hallucinating an answer abt Gatsby or always using only the fetch text tool and overfilling its context window, then no longer remembering the stated aims in the user prompt.

"""


# Set LangSmith environment variables BEFORE importing LangChain modules  
os.environ["LANGSMITH_TRACING"] = "true"  
os.environ["LANGSMITH_ENDPOINT"] = creds.LANGSMITH_ENDPOINT
os.environ["LANGSMITH_API_KEY"] = creds.LANGSMITH_API_KEY
os.environ["LANGSMITH_PROJECT"] = creds.LANGSMITH_PROJECT


import urllib.error
import urllib.request

from langchain.agents import create_agent
from deepagents import create_deep_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver


SYSTEM_PROMPT = """You are a helpful assistant. Use your tools to answer questions about files.   
Always use 'count_substring_in_url_file' to count lines containing a word.  
Always use 'find_first_occurrence_line_number' to find where a word first appears.
'fetch_text_from_url' is available to fetch the full text, but that will not help you count lines or find first occurance systematically, becauise loading the text first may prove overwhelming in terms of context length."""



@tool
def fetch_text_from_url(url: str) -> str:
    """Fetch the document from a URL.
    """
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; quickstart-research/1.0)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            raw = resp.read()
    except urllib.error.URLError as e:
        return f"Fetch failed: {e}"
    text = raw.decode("utf-8", errors="replace")
    return text

@tool  
def count_substring_in_url_file(url: str, substring: str) -> str:  
    """Fetches a text file from a URL and counts how many lines contain the exact substring."""  
    req = urllib.request.Request(  
        url,  
        headers={"User-Agent": "Mozilla/5.0 (compatible; quickstart-research/1.0)"},  
    )  
    try:  
        with urllib.request.urlopen(req, timeout=120) as resp:  
            raw = resp.read()  
    except urllib.error.URLError as e:  
        return f"Fetch failed: {e}"  
      
    text = raw.decode("utf-8", errors="replace")
    lines = text.splitlines()  
      
    # Perform the exact matching  
    matching_lines = [line for line in lines if substring in line]  
    return f"The substring '{substring}' was found in {len(matching_lines)} lines."

@tool  
def find_first_occurrence_line_number(url: str, substring: str) -> str:  
    """Fetches a text file and returns the 1-based line number of the first occurrence of substring."""  
    req = urllib.request.Request(  
        url,  
        headers={"User-Agent": "Mozilla/5.0 (compatible; quickstart-research/1.0)"},  
    )  
    try:  
        with urllib.request.urlopen(req, timeout=120) as resp:  
            raw = resp.read()  
    except urllib.error.URLError as e:  
        return f"Fetch failed: {e}"  
      
    text = raw.decode("utf-8", errors="replace")  
    lines = text.splitlines()  
      
    for idx, line in enumerate(lines, 1):  
        if substring in line:  
            return f"The first occurrence of '{substring}' is at line {idx}. Line content: '{line.strip()}'"  
              
    return f"The substring '{substring}' was not found in the file."  


model = init_chat_model(
    "mistral-small3.1:latest",
    model_provider="ollama",
    temperature=0.1,
    timeout=600,
)

tools = [fetch_text_from_url, count_substring_in_url_file, find_first_occurrence_line_number]

model_with_tools = model.bind_tools(tools)

checkpointer = InMemorySaver()

agent = create_agent(
    model=model_with_tools,
    tools=tools,
    system_prompt=SYSTEM_PROMPT,
    checkpointer=checkpointer,
)


# deep_agent = create_deep_agent(
#     model=model_with_tools,
#     tools=tools,
#     system_prompt=SYSTEM_PROMPT,
#     checkpointer=checkpointer,
# )

content = """You must use your provided tools to search this file:   
URL: https://www.gutenberg.org/files/64317/64317-0.txt

Answer these three questions:  
1) Use the 'count_substring_in_url_file' tool to find how many lines contain 'Gatsby'.  
2) Use the 'find_first_occurrence_line_number' tool to find the 1-based line number of the first line that contains 'Daisy'.  
3) Provide a two-sentence neutral synopsis of the novel.  
"""

agent_result = agent.invoke(
    {"messages": [{"role": "user", "content": content}]},
    config={"configurable": {"thread_id": "great-gatsby-003"}},
)
# deep_agent_result = deep_agent.invoke(
#     {"messages": [{"role": "user", "content": content}]},
#     config={"configurable": {"thread_id": "great-gatsby-003"}},
# )
print(agent_result["messages"][-1].content)
print("\n")
# print(deep_agent_result["messages"][-1].content)