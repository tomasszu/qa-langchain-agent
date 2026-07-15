from langchain_ollama import ChatOllama  
from langchain_core.messages import HumanMessage

local_llm = ChatOllama(  
    model="myqwen2:latest",  
    temperature=0.7,  
)

# 2. Test the Local Model  
print("--- Testing Local qwen2 ---")  
try:  
    response = local_llm.invoke([  
        HumanMessage(content="Can you create a tiny dataset in R and produce its median value? Give me the code for that.")  
    ])  
    print("Model Response:")  
    print(response.content)  
except Exception as e:  
    print(f"Error connecting to local model: {e}")  
    print("Make sure the Ollama application is running in your taskbar!")

