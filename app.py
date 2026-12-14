import chromadb
import streamlit as st
from datetime import datetime
from zoneinfo import ZoneInfo
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, MessagesState, START
from langgraph.prebuilt import ToolNode, tools_condition
import re

load_dotenv()

CHAT_MODEL = "qwen3:4b-instruct"
EMBED_MODEL = "gemini-embedding-001"

SYSTEM = """You help people use MkDocs. Every user is working on an MkDocs site, so questions about pages, navigation, themes, settings, commands, installation or deployment are MkDocs questions.
- For any such question, call search_mkdocs_docs first and answer only from its result. Mention the source file.
- You DO have a clock: the get_time tool. For any question about the date, the day, the year or the time (for example "what time is it?"), call get_time. Unless the user names another place, use the timezone Africa/Cairo. Never say that you cannot know the time, and never guess it.
- If a question needs both (for example a setting plus the current year), call both tools.
- For greetings and general chat, answer directly without calling any tool.
- If the docs do not contain the answer, say you don't know. Never invent links.
Keep answers short."""

TIME_QUESTION = re.compile(
    r"\b(what time|the time|time is it|time it is|what('s| is) the date|today|what day|what year|current year|this year)\b",
    re.I)

@st.cache_resource
def build_agent():
    """Build the agent once; Streamlit reruns this script on every click."""
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBED_MODEL)
    collection = chromadb.PersistentClient(path="chroma_db").get_collection("mkdocs_guide")
    llm = ChatOllama(model=CHAT_MODEL, temperature=0, num_ctx=8192)

    @tool
    def get_time(timezone: str = "UTC") -> str:
        """Get the current date and time. Use it whenever the answer depends on today's date,
        the current year or the time of day.
        `timezone` is an IANA name like 'Africa/Cairo', 'Asia/Tokyo' or 'UTC'."""
        return datetime.now(ZoneInfo(timezone)).strftime("%A %d %B %Y, %H:%M:%S (%Z)")

    @tool
    def search_mkdocs_docs(query: str) -> str:
        """Search the official MkDocs user guide. Use it for ANY question about building or configuring
        a documentation site: pages and navigation (nav), mkdocs.yml settings, themes, plugins,
        installation, the command line and deployment. Pass a short, specific search query."""
        q = embeddings.embed_query(query)
        r = collection.query(query_embeddings=[q], n_results=4)
        blocks = [f"Source: {m['source']} | Section: {m['section']} | similarity: {1 - d:.3f}\n{doc}"
                  for d, m, doc in zip(r["distances"][0], r["metadatas"][0], r["documents"][0])]
        return "\n\n---\n\n".join(blocks)

    tools = [get_time, search_mkdocs_docs]
    llm_with_tools = llm.bind_tools(tools)

    def agent(state: MessagesState):
        return {"messages": [llm_with_tools.invoke([SystemMessage(SYSTEM)] + state["messages"])]}

    builder = StateGraph(MessagesState)
    builder.add_node("agent", agent)
    builder.add_node("tools", ToolNode(tools, handle_tool_errors=True))
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", tools_condition)
    builder.add_edge("tools", "agent")
    return builder.compile()


st.set_page_config(page_title="MkDocs guide agent", page_icon="📚")
st.title("MkDocs guide agent")
st.caption("Ask how to use MkDocs. The agent searches the MkDocs user guide and can tell the date and time.")

try:
    agent = build_agent()
except Exception as e:
    st.error("Could not start the agent. Run the notebook first so that the `chroma_db` folder exists, "
             "and check that Ollama is running and that GOOGLE_API_KEY is set in .env.")
    st.exception(e)
    st.stop()

with st.sidebar:
    st.markdown(f"**Chat model:** `{CHAT_MODEL}` (Ollama)\n\n**Embeddings:** `{EMBED_MODEL}` (Gemini)")
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("trace"):
            with st.expander("Agent trace"):
                st.text("\n".join(m["trace"]))

if question := st.chat_input("Ask about MkDocs..."):
    with st.chat_message("user"):
        st.markdown(question)

    history = [(HumanMessage if m["role"] == "user" else AIMessage)(m["content"])
               for m in st.session_state.messages]
    history.append(HumanMessage(question))
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                result = agent.invoke({"messages": history})
            answer = result["messages"][-1].content
            trace = []
            for msg in result["messages"][len(history):]:      # only the messages from this turn
                if isinstance(msg, AIMessage) and msg.tool_calls:
                    trace += [f"TOOL CALL    {c['name']}  {c['args']}" for c in msg.tool_calls]
                elif isinstance(msg, ToolMessage):
                    trace.append(f"TOOL RESULT  ({msg.name}) {msg.content.splitlines()[0][:110]}")
            if not trace:
                trace = ["No tool was used."]
        except Exception as e:
            answer, trace = f"Something went wrong: {e}", []
        st.markdown(answer)
        with st.expander("Agent trace"):
            st.text("\n".join(trace))

    st.session_state.messages.append({"role": "assistant", "content": answer, "trace": trace})