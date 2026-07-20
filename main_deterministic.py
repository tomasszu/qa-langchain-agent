"""
This code aims to:

1) Load and parse JSON file.
2) Save a dataframe of Questions + delta and normalise those texts
3) Get user input and normalise that so we can perform comparison with existing questions.
4) First have an initial k-sorted list of closest questions, by using candidate similarioty ranking of tokenized text.
5) Tune the tools/ prompt/ agent call so that it functions in the anticipated manner of being able to discern if a question is valid.

"""


import os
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
    #"difference": "distinct",  
    #"differences": "distinct",  
    #"model": "solution",  
}

import json
from langchain.chat_models import init_chat_model

from pydantic import BaseModel
from typing import Optional

# Helper function to read .md files  
def load_template(filepath):  
    with open(filepath, "r", encoding="utf-8") as file: 
        return file.read()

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


def build_question_index(j_file: dict) -> list[dict]:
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
        raise f"Fetch failed: {str(e)}"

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

def fetch_analysis(identifier:str, d:json) -> str:
    """
    Intended to give the user an answer. Fetch the question, the performed analysis and the results of the performed analysis.

    Args:
        identifier: A string consisting of the f"{question_numer}.{analysis_performed}" e.g. "Q1.fit".
    """
    try:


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
        
        return f"The overarching aim (hypothesis) for this question has been {q_aim_text}. Question root - {q_root}; Question type - {q_type}; Question filter - {q_filter}; The specific analysis performed: {full_analysis}."

    except:
        raise f"Fetch failed. Report this error to the user."


def classify_simple_input(user_input: str) -> str:  
    t = user_input.strip().lower()

    smalltalk = ["hi", "hello", "hey", "thanks", "thank you", "bye", "goodbye"]

    if any(word in t for word in smalltalk):
        return "smalltalk"
    
    return "candidate_question"

class QuestionMatch(BaseModel):
    match_found: bool
    matched_id: Optional[str] = None
    confidence: float
    reason: str
    


def main():

    model = init_chat_model(
        "qwen2.5:14b",
        model_provider="ollama",
        temperature=0.1,
        timeout=1200,
    )

    structured_model = model.with_structured_output(QuestionMatch)

    # Load the templates for question lookup llm
    sys_prompt_temp = load_template("source/qa_agent/semantic_matcher.md")
    candidate_temp = load_template("source/qa_agent/candidate_template.md")
    hum_prompt_temp = load_template("source/qa_agent/human_prompt.md")

    # Load the templates for answer interpreter llm
    interp_sys_prompt_temp = load_template("source/interpreter_agent/system_prompt.md")
    interp_agent_temp = load_template("source/interpreter_agent/agent_prompt.md")



    try:

        with open(r"source\source\asd_gmm_paper_qaf.json", 'r') as f:
            j = json.load(f)

    except Exception as e:
        raise f"Fetch failed: {str(e)}"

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

            if classify_simple_input(user_input) == "smalltalk":
                print(f"\nAgent: Please ask a study related question, consult this list: \n\n {dictionary}")
                continue


            # normalise user input

            user_input_norm = text_norm(user_input)

            print(f"asked_normalized: {user_input_norm}")

            candidates = rank_candidates(user_input_norm, dictionary, top_k=6)

            print("\nTop matches:")  
            for c in candidates:  
                print(f"- {c['id']} | score={c['score']:.3f}")  
                print(f"  delta: {c['item']['delta']}")  
                print(f"  root: {c['item']['root']}")

            candidate_text_list = []
            for c in candidates:
                filled_cand = candidate_temp.format(
                    id = c['id'], score = c['score'], delta = c['item']['delta'], root = c['item']['root']
                )
                candidate_text_list.append(filled_cand)

            # Join the candidates with double newlines  
            candidate_text = "\n\n".join(candidate_text_list)

            # Generate the final human prompt  
            final_prompt = hum_prompt_temp.format(  
                user_query=user_input, candidate_text=candidate_text  
            )

            qa_messages = [  
                SystemMessage(content=sys_prompt_temp),  
                HumanMessage(content=final_prompt)
            ]

            print("-----Final prompt-----")
            print(final_prompt)

            response = structured_model.invoke(qa_messages)
            print(f"\nAgent: {response}")

            if response.match_found and response.confidence >= 0.75:  
                accepted_id = response.matched_id
            else:  
                print(f"\nAgent: Please ask a study related question, consult this list: \n\n {dictionary}")
                continue

            return_analysis = fetch_analysis(accepted_id, j)

            filled_interp_agent_prompt = interp_agent_temp.format(user_query=user_input, analysis=return_analysis)

            interp_messages = [
                SystemMessage(content=interp_sys_prompt_temp),
                HumanMessage(content=filled_interp_agent_prompt)
            ]

            print(return_analysis)

            response = model.invoke(interp_messages)

            print(f"\nAgent: {response.content}")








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
