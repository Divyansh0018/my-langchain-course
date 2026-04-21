import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch
from langchain_core.messages import HumanMessage
from langchain.agents import create_agent

# 👇 1. IMPORT YOUR NEW BLUEPRINT
from schemas import AgentResponse

def main():
    load_dotenv()
    
    print("🧠 Waking up the Google Gemini Engine...")
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

    print("🌐 Connecting to Tavily Search API...")
    search_tool = TavilySearch(max_results=3)

    tools = [search_tool]

    print("⚙️  Building the Strict ReAct Orchestrator...")
    # 👇 2. ENFORCE THE BLUEPRINT HERE
    agent = create_agent(
        model=llm, 
        tools=tools,
        response_format=AgentResponse 
    )

    question = "search for 3 job postings for an ai engineer using langchain in the bay area on linkedin and list their details"
    print(f"\nUser: {question}")
    
    response = agent.invoke({"messages": [HumanMessage(content=question)]})

    # 👇 3. THE CLEAN EXTRACTION
    # We don't have to parse messy JSON anymore. LangChain hands us the clean object!
    structured = response.get("structured_response", None)
    
    print("\n--- Final Structured Output ---")
    if structured:
        # We can now access the data using standard Python dot-notation!
        print(f"Summary Answer:\n{structured.answer}\n")
        print("Extracted URLs:")
        for source in structured.sources:
            print(f" - {source.url}")
    else:
        print("Failed to structure. Raw output:", response)

if __name__ == "__main__":
    main()