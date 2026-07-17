import os
import urllib.error
import urllib.request
import creds

from langchain_core.messages import HumanMessage, SystemMessage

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
from langchain_core.utils.uuid import uuid7

from deepagents.backends import StateBackend
from deepagents.middleware import SummarizationMiddleware  # <--- Import Middleware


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

SYSTEM_PROMPT = """You are a strict question answerer. Use your tools to interact with the user queries. Your only task is to discern if the question posed by the user is available and if yes then answer it based on the written analysis protocol. By available we mean it fits one in the questions dictionary provided.
If the question does not exist you need to strictly answer that "we are unable to answer this question currently." If a question similar to the one being asked exists in the dictionary we might suggest that.

**Instructions**

Your task is to answer a question ONLY if such a question exists in the question dictionary. The question might be worded differently by the user, if you discern that they mean the same, do output the question you think they are asking.
Always use 'fetch_dictionary' to fetch the dictionary of all availble questions from the study. With this question dictionary in hand, you can see if the posed question exists. If context for the study is needed or question was not found in the dictionary, you can call 'fetch_dictionary_context' complementarily to this.
Use 'fetch_dictionary_context' if you need context about the questions to discern if it could mean the same thing specifically in the context of this study.
Use 'fetch_analysis(identifier)' if a question has been recognised from the dictionary. You can always call 'fetch_dictionary_context' to give more context on the study.
Use 'make_smalltalk' to respond to the user, if a question was not posed.
Use 're_route_question' if the user is asking or talking about non-orthopedics related topics.
Use 'un_complicate' if you feel like the question or concept posed is too complex.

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
def fetch_analysis(identifier:str) -> str:
    """
    Intended to give the user an answer. Fetch the question, the performed analysis and the results of the performed analysis.

    Args:
        identifier: A string consisting of the f"{question_numer}.{analysis_performed}" e.g. "Q1.fit".
    """
    try:

        with open(r"source\source\asd_gmm_paper_qaf.json", 'r') as f:
            d = json.load(f)

        question_nr = identifier.split('.')[0]


        for q in d['questions']:
            if q["id"] == question_nr:
                q_root = q["question_root"]
                q_type = q["question_type"]
                q_aim = q["serves_aim"]
                q_filter = q["applies_filter"]
                q_aim_text = None
                full_analysis = None
                for t in d['source']['aims']:
                    if t["id"] == q_aim:
                        q_aim_text = t["statement"]
                for a in q['analyses']:
                    #qa[a['id']] = (q['question_root'], a['delta'])
                    if a['id'] == identifier:
                        full_analysis = a
        
        return f"The overarching aim (hypothesis) for this question has been {q_aim_text}. Question root - {q_root}; Question type - {q_type}; Question filter - {q_filter}; The specific analysis performed: {full_analysis}. \n Offer to the user to \"Fetch full context\" So these answers can be contextualised w the larger study."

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

@tool
def un_complicate(user_input:str) -> str:
    """A tool to use when a user proposes a complex question that can not be answered with the current tools and is complicated.
    """
    return f"User has said {user_input}. Ask the user to break the question down into smaller parts and ask these one by one."

@tool
def re_route_question() -> str:
    """A tool to use when a user is steering off topic with topics that are not orthopedics related.
    """
    return SYSTEM_PROMPT


def main():

    backend = StateBackend()
    model = init_chat_model(
        "qwen2.5:14b",
        model_provider="ollama",
        temperature=0.2,
        timeout=1200,
    )

    checkpointer = InMemorySaver()
    thread_config = {"configurable": {"thread_id": str(uuid7())}}

    tools = [fetch_dictionary, make_smalltalk, fetch_dictionary_context, fetch_analysis, un_complicate, re_route_question]

    model_with_tools = model.bind_tools(tools)

    summarizer = SummarizationMiddleware(  
        model=model_with_tools,            # The model used to generate the summaries  
        max_messages=7,        # Start summarizing when history exceeds this limit  
        keep_latest=3,          # Number of recent messages to keep fully intact
        backend=backend
    )


    agent = create_agent(
        model=model_with_tools,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
        checkpointer=checkpointer,
        middleware=[summarizer],
    )

    

    # content = """
    # Are there differences in the frailty classes between the latent groups and what is their relevance in the overall study?
    # """

    # agent_result = agent.invoke(
    #     {"messages": [{"role": "user", "content": content}]}
    # )

    ## Chatting

    print("--- Terminal Chat Initialized (Type 'exit' or 'quit' to stop) ---")

    while True:  
        try:  
            # 1. Get input from the terminal  
            user_input = input("\nYou: ")  
            
            # Check for exit command  
            if user_input.strip().lower() in ["exit", "quit"]:  
                print("Goodbye!")  
                break  
                
            # Skip empty inputs  
            if not user_input.strip():  
                continue

            # 2. ONLY send the single, latest message.   
            # LangGraph retrieves the past history from the checkpointer using 'thread_config'.  
            agent_result = agent.invoke(    
                {"messages": [HumanMessage(content=user_input)]},   
                config=thread_config
            )

            # 3. Extract the agent's response from the result state  
            updated_messages = agent_result["messages"]    
            last_message = updated_messages[-1] 
            
            print(f"\nAgent: {last_message.content}")

        except KeyboardInterrupt:  
            # Handle Ctrl+C gracefully  
            print("\nSession ended.")  
            break  
        except Exception as e:  
            print(f"\nAn error occurred: {e}")

    # print(agent_result["messages"][-1].content)
    # print("\n")

if __name__ == '__main__': 
    main()
else:
    print("you imported this file from somewhere else")



    
