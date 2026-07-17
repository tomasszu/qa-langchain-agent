"""
This code aims to:

1) Load and parse JSON file.
2) Save a dataframe of Questions + delta and normalise those texts
3) Get user input and normalise that so we can perform comparison with existing questions.
4) First have an initial k-sorted list of closest questions, by using candidate similarioty ranking of tokenized text.
5) Tune the tools/ prompt/ agent call so that it functions in the anticipated manner of being able to discern if a question is valid.

"""


import os
import urllib.error
import urllib.request
import creds
import unicodedata
import re

import nltk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords
# nltk.download('wordnet')
# nltk.download('stopwords')

from yake import KeywordExtractor

STOP_WORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()  
KW_EXTRACTOR = KeywordExtractor()

import langchain  
import deepagents

print(langchain.__version__)  
print(deepagents.__version__)  

from langchain_core.messages import HumanMessage, SystemMessage

# Set LangSmith environment variables BEFORE importing LangChain modules  
os.environ["LANGSMITH_TRACING"] = "true"  
os.environ["LANGSMITH_ENDPOINT"] = creds.LANGSMITH_ENDPOINT
os.environ["LANGSMITH_API_KEY"] = creds.LANGSMITH_API_KEY
os.environ["LANGSMITH_PROJECT"] = creds.LANGSMITH_PROJECT

SYNONYM_MAP = {  
    "groups": "classes",  
    "group": "class",  
    "patterns": "trajectory",  
    "pattern": "trajectory",  
    "identified": "exist",  
    "identify": "exist",  
    "found": "exist",  
    "find": "exist",  
    "separated": "distinct",  
    "separate": "distinct",  
    "difference": "distinct",  
    "differences": "distinct",  
    "model": "solution",  
}

import json
from langchain.agents import create_agent
from deepagents import create_deep_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.utils.uuid import uuid7

from deepagents.backends import StateBackend
from deepagents.middleware import SummarizationMiddleware  # <--- Import Middleware

def remove_stopwords(text: str) -> str:
    stop_words = STOP_WORDS
    words = text.split()

    filtered_words = [word for word in words if word.lower() not in stop_words]

    return " ".join(filtered_words)

def lemmatize_text(text: str) -> str:
    lemmatizer = LEMMATIZER

    words = text.split()

    lemmatized_words = [lemmatizer.lemmatize(word) for word in words]
    return " ".join(lemmatized_words)

def text_norm(text: str) -> str:
    clean_text = text.casefold()
    clean_text = unicodedata.normalize('NFKD', clean_text).encode('ASCII', 'ignore').decode('utf-8')
    clean_text = clean_text.strip()
    clean_text = re.sub(r'[^\w\s]', '', clean_text) 
    clean_text = re.sub(r'\s+', ' ', clean_text)

    rs_text = remove_stopwords(clean_text)

    lem_text = lemmatize_text(rs_text)

    standardized_text = apply_synonym_map(lem_text)

    return standardized_text

def extract_keywords(text: str) -> list:

    # Initialize the KeyBERT model
    kw_extractor = KW_EXTRACTOR
    keywords = kw_extractor.extract_keywords(text)

    return keywords


def build_question_index(j_file) -> dict:
    """Fetch the dictionary of Questions and deltas.
    """
    try:

        qi = [] #question items

        for q in j_file['questions']:
            for a in q['analyses']:
                dictionary = {}

                dictionary['id'] = a['id']
                dictionary['root'] = q['question_root']
                dictionary['delta'] = a['delta']
                dictionary['combined'] = f"{q['question_root']} {a['delta']}"
                dictionary['serves_aim'] = q['serves_aim']
                dictionary['applies_filter'] = q['applies_filter']
                dictionary['root_norm'] = text_norm(q['question_root'])
                dictionary['delta_norm'] = text_norm(a['delta'])
                dictionary['combined_norm'] = text_norm(dictionary['combined'])
                dictionary['keywords'] = extract_keywords(dictionary['combined'])

                qi.append(dictionary)
        
        return qi

    except Exception as e:
        return f"Fetch failed: {str(e)}"

def apply_synonym_map(text: str) -> str:  
    words = text.split()  
    mapped_words = [SYNONYM_MAP.get(word, word) for word in words]  
    return " ".join(mapped_words)


def token_set(text: str) -> set[str]:  
    return set(text.split())


def overlap_score(a: str, b: str) -> float:  
    a_tokens = token_set(a)  
    b_tokens = token_set(b)

    if not a_tokens or not b_tokens:  
        return 0.0

    return len(a_tokens & b_tokens) / len(a_tokens | b_tokens)

def score_question_item(user_input_norm: str, item: dict) -> dict:  
    delta_score = overlap_score(user_input_norm, item["delta_norm"])  
    root_score = overlap_score(user_input_norm, item["root_norm"])  
    combined_score = overlap_score(user_input_norm, item["combined_norm"])

    total_score = (  
        0.5 * delta_score +  
        0.2 * root_score +  
        0.3 * combined_score  
    )

    return {  
        "id": item["id"],  
        "score": total_score,  
        "delta_score": delta_score,  
        "root_score": root_score,  
        "combined_score": combined_score,  
        "item": item,  
    }

def rank_candidates(user_input: str, question_index: list[dict], top_k: int = 10) -> list[dict]:  

    scored = [  
        score_question_item(user_input, item)  
        for item in question_index  
    ]

    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]
    


def main():

    model = init_chat_model(
        "qwen2.5:14b",
        model_provider="ollama",
        temperature=0.2,
        timeout=1200,
    )

    with open(r"source\agent\semantic_matcher.md", "r", encoding="utf-8") as file:
        sys_pmt_semantic_matcher = file.read()

    


    try:

        with open(r"source\source\asd_gmm_paper_qaf.json", 'r') as f:
            j = json.load(f)

    except Exception as e:
        return f"Fetch failed: {str(e)}"

    dictionary = build_question_index(j_file = j)

    # print(dictionary)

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

            # normalise user input

            user_input_norm = text_norm(user_input)

            print(f"asked_normalized: {user_input_norm}")

            candidates = rank_candidates(user_input_norm, dictionary, top_k=7)

            print("\nTop matches:")  
            for c in candidates:  
                print(f"- {c['id']} | score={c['score']:.3f}")  
                print(f"  delta: {c['item']['delta']}")  
                print(f"  root: {c['item']['root']}")

        except KeyboardInterrupt:  
            # Handle Ctrl+C gracefully  
            print("\nSession ended.")  
            break  
        except Exception as e:  
            print(f"\nAn error occurred: {e}")


if __name__ == '__main__': 
    main()
else:
    print("you imported this file from somewhere else")
