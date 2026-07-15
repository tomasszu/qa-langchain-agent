from langchain.agents import create_agent



agent = create_agent(
    model="ollama:myqwen2:latest",
    system_prompt="You are a helpful assistant",
)

result = agent.invoke(
    {"messages": [{"role": "user", "content": "What's the weather in San Francisco?"}]}
)
print(result["messages"][-1].content_blocks)

