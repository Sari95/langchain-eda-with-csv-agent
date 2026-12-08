# main.py
import os, json, sys
import pandas as pd

# --- 0) Load CSV ---
DF_PATH = "titanic.csv"
df = pd.read_csv(DF_PATH)

# --- 1) Define tools ---
# IMPORTANT: Tools return strings (here JSON strings) so that the LLM receives clearly structured responses.
from langchain_core.tools import tool

@tool
def tool_schema(dummy: str) -> str:
    """Returns column names and data types as JSON."""
    schema = {col: str(dtype) for col, dtype in df.dtypes.items()}
    return json.dumps(schema)

@tool
def tool_nulls(dummy: str) -> str:
    """Returns columns with missing value counts as JSON (only columns with >0 missing values)."""
    nulls = df.isna().sum()
    result = {col: int(n) for col, n in nulls.items() if n > 0}
    return json.dumps(result)

@tool
def tool_describe(input_str: str) -> str:
    """
    Returns describe() statistics.
    Optional: input_str can contain a comma-separated column list, e.g., "age, fare".
    """
    cols = None
    if input_str and input_str.strip():
        cols = [c.strip() for c in input_str.split(",") if c.strip() in df.columns]
    stats = df[cols].describe() if cols else df.describe()
    # describe() produces a Multi-Index. Make it flat & readable for the LLM:
    return stats.to_csv(index=True)

# --- 2) Wire tools for LangChain ---
tools = [tool_schema, tool_nulls, tool_describe]

# --- 3) Configure LLM ---
USE_OPENAI = bool(os.getenv("OPENAI_API_KEY"))

if USE_OPENAI:
    from langchain_openai import ChatOpenAI
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.1)
else:
    from langchain_ollama import ChatOllama
    llm = ChatOllama(model="llama3.1:8b", temperature=0.1)

# --- 4) Concise Policy/Prompt (Agent behavior) ---
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

SYSTEM_PROMPT = (
    "You are a data-focused assistant. "
    "If a question requires information from the CSV, use a suitable tool first. "
    "Use only one tool call per step whenever possible. "
    "Respond in a compact and structured manner. "
    "If no tool fits, briefly explain why.\n\n"
    "Available tools:\n{tools}\n"
    "Use exclusively these tools: {tool_names}."
)

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ]
)

_tool_desc = "\n".join(f"- {t.name}: {t.description}" for t in tools)
_tool_names = ", ".join(t.name for t in tools)
prompt = prompt.partial(tools=_tool_desc, tool_names=_tool_names)

# --- 5) Create & run tool-calling agent ---
#Old: from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_classic.agents import create_tool_calling_agent, AgentExecutor

agent = create_tool_calling_agent(llm=llm, tools=tools, prompt=prompt)
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=False,   # optional: True for debug logs
    max_iterations=3,
)

# --- To enable using this file as a module ---
def ask_agent(query: str) -> str:
    return agent_executor.invoke({"input": query})["output"]

if __name__ == "__main__":
    # Checks if a custom query was passed via terminal arguments
    if len(sys.argv) > 1:
        user_query = sys.argv[1]
    else:
        user_query = "Which columns have missing values? List 'Column: Count'."
        
    print("\n=== AGENT ANSWER ===")
    print(ask_agent(user_query))