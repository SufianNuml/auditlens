from langchain_ollama import ChatOllama

llm = ChatOllama(model="qwen2.5:7b", temperature=0)
print(llm.invoke("Reply with the single word: ready").content)
