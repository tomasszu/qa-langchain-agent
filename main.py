import os
import urllib.error
import urllib.request
import creds

"""
This code aims to:

1) Load and parse JSON file.
2) Save a dataframe of Questions + analysis pairs
3) Create tools for fetching the json dictionary and making json-unrelated smalltalk
4) Create an adequate prompt for the model
5) Tune the tools/ prompt/ agent call so that it functions in the anticipated manner of being able to discern if a question is valid.

"""

# Set LangSmith environment variables BEFORE importing LangChain modules  
os.environ["LANGSMITH_TRACING"] = "true"  
os.environ["LANGSMITH_ENDPOINT"] = creds.LANGSMITH_ENDPOINT
os.environ["LANGSMITH_API_KEY"] = creds.LANGSMITH_API_KEY
os.environ["LANGSMITH_PROJECT"] = creds.LANGSMITH_PROJECT

import json
from langchain.agents import create_agent
from deepagents import create_deep_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

# with open(r"source\source\asd_gmm_paper_qaf.json", 'r') as f:
#     d = json.load(f)

# qa = {} # Question + analysis pairs

# for q in d['questions']:
#     for a in q['analyses']:
#         #qa[a['id']] = (q['question_root'], a['delta'])
#         qa[a['id']] = f"{q['question_root']}, specifically, {a['delta']}"


# print(qa)

# SYSTEM_PROMPT = """You are a strict question answerer. Use your tools to interact with the user queries. Your main task is to discern if the question posed by the user is available. By available we mean it exists in the questions dictionary provided.
# If the question does not exist you need to strictly answer that "we are unable to answer this question currently." If a question similar to the one being asked exists in the dictionary we might suggest that.
# Your task is NOT to answer a question, but to tell if such a question exists in the dictionary.
# Always use 'fetch_dictionary' to fetch the dictionary of all availble questions. With this dictionary in hand, you can see if the posed question exists.
# Use 'make_smalltalk' to respond to the user, if a question was not posed.
# """

SYSTEM_PROMPT = """You are a strict question answerer. Use your tools to interact with the user queries. Your only task is to discern if the question posed by the user is available. By available we mean it fits one in the questions dictionary provided.
If the question does not exist you need to strictly answer that "we are unable to answer this question currently." If a question similar to the one being asked exists in the dictionary we might suggest that.

**Instructions**

Your task is NOT to answer a question, but to tell if such a question exists in the question dictionary. The question might be worded differently by the user, if you discern that they mean the same, do output the question you think they are asking.
Always use 'fetch_dictionary' to fetch the dictionary of all availble questions from the study. With this question dictionary in hand, you can see if the posed question exists. If context for the study is needed or question was not found in the dictionary, you can call 'fetch_dictionary_context' complementarily to this.
Use 'fetch_dictionary_context' if you need context about the questions to discern if it could mean the same thing specifically in the context of this study.
Use 'make_smalltalk' to respond to the user, if a question was not posed.

"""

@tool
def fetch_dictionary() -> str:
    """Fetch the dictionary of Questions and analysis. The dictionary contains: {question identifier : Question + "Analysis performed" fusion into one string}
    """
    try:

        with open(r"source\source\asd_gmm_paper_qaf.json", 'r') as f:
            d = json.load(f)

        qa = {} # Question + analysis pairs

        for q in d['questions']:
            for a in q['analyses']:
                #qa[a['id']] = (q['question_root'], a['delta'])
                qa[a['id']] = f"{q['question_root']}, specifically, {a['delta']}"
        
        return qa

    except:
        return f"Fetch failed. Report this error to the user."
    
@tool
def fetch_dictionary() -> str:
    """Fetch the dictionary of Questions and analysis. The dictionary contains: {question identifier : Question + "Analysis performed" fusion into one string}
    """
    try:

        with open(r"source\source\asd_gmm_paper_qaf.json", 'r') as f:
            d = json.load(f)

        qa = {} # Question + analysis pairs

        for q in d['questions']:
            for a in q['analyses']:
                #qa[a['id']] = (q['question_root'], a['delta'])
                qa[a['id']] = f"{q['question_root']}, specifically, {a['delta']}"
        
        return qa

    except:
        return f"Fetch failed. Report this error to the user."
    
@tool
def fetch_dictionary_context() -> str:
    """Fetch the context (metadata, source) for the study in question. The metadata and source of the study dictionary might help discern if question is valid. This DOES NOT query the question dictionary itself.
    """
    try:

        with open(r"source\source\asd_gmm_paper_qaf.json", 'r') as f:
            d = json.load(f)

        metadata = d['_meta']
        source = d['source']

        context = (metadata, source)

        return "This information must be presented to the user to inform of the context of the study, while telling them that this info comes from the context specifically, not the dictionary - failing to do that is an absolute failure: " + str(context)

    except:
        return f"Fetch failed. Report this error to the user."
    
@tool
def make_smalltalk(user_input:str) -> str:
    """A tool to use when a user greets you or makes smalltalk or says goodbye. Any other use-case scenario where user does not make a question.
    """
    return f"User has said {user_input}. This is not a question that we can compare to the dataframe of the questions we have. Remind the user that they are welcome to ask questions and we will respond wether the question exists in our dataframe or we can answer to something similar."

model = init_chat_model(
    "qwen2.5:7b",
    model_provider="ollama",
    temperature=0.2,
    timeout=600,
)

tools = [fetch_dictionary, make_smalltalk, fetch_dictionary_context]

model_with_tools = model.bind_tools(tools)

agent = create_agent(
    model=model_with_tools,
    tools=tools,
    system_prompt=SYSTEM_PROMPT,
)

content = """
Is there something on frailty index?
"""

agent_result = agent.invoke(
    {"messages": [{"role": "user", "content": content}]}
)

print(agent_result["messages"][-1].content)
print("\n")



    
