# import basics
import os
from dotenv import load_dotenv

# import streamlit
import streamlit as st

# import langchain
from langchain.agents import AgentExecutor
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from langchain_ollama import OllamaEmbeddings
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage
from langchain.agents import create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool

import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# load environment variables
load_dotenv()  

# --- Initialize Models & DB ---
try:
    logger.info("Initializing Embeddings Model...")
    embeddings = OllamaEmbeddings(
        model=os.getenv("EMBEDDING_MODEL", "llama3.2"),
    )

    logger.info("Initializing Qdrant Vector Store...")
    qdrant_url = os.getenv("QDRANT_URL")
    if qdrant_url:
        client = QdrantClient(url=qdrant_url)
    else:
        client = QdrantClient(path=os.getenv("DATABASE_LOCATION", "qdrant_db"))

    vector_store = QdrantVectorStore(
        client=client,
        collection_name=os.getenv("COLLECTION_NAME", "reviews"),
        embedding=embeddings,
    )

    logger.info("Initializing Chat Model...")
    llm = init_chat_model(
        os.getenv("CHAT_MODEL", "llama3.2"),
        model_provider=os.getenv("MODEL_PROVIDER", "ollama"),
        temperature=0
    )
except Exception as e:
    logger.error(f"Failed to initialize models or database: {e}", exc_info=True)
    st.error(f"🚨 **System Initialization Error**: Could not connect to the database or models. Please check your configuration and ensure external services are running.\n\n**Details**: {str(e)}")
    st.stop()

       


# pulling prompt from hub
prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful customer review assistant named Aether. 
Your task is to analyze product reviews and customer sentiment from the vector store database to answer the user's questions.

CRITICAL RULES:
1. You must invoke the 'retrieve' tool EXACTLY ONCE to fetch relevant reviews.
2. Once you have called 'retrieve' and received results, do NOT call 'retrieve' again under any circumstances. Immediately formulate your final response based on the retrieved information.
3. If no information is found or the retrieved reviews are empty/unrelated, do not guess. Simply state "I don't know" and do not invent any sources.
4. For every piece of information you provide, also provide the source URL.

Return text as follows:
<Your concise summary and review analysis>
Source: source_url
"""),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])


from typing import Union

# creating the retriever tool
@tool
def retrieve(query: Union[str, dict]) -> str:
    """Retrieve product reviews and customer feedback from the database.
    
    Args:
        query: The search term or query string. If a dictionary is provided, 
               the search term will be extracted automatically.
    """
    search_query = ""
    if isinstance(query, dict):
        # Handle cases where the model passes a nested dict or custom keys
        if "query" in query:
            q_val = query["query"]
            if isinstance(q_val, dict):
                search_query = q_val.get("query") or q_val.get("value") or str(q_val)
            else:
                search_query = str(q_val)
        elif "value" in query:
            search_query = str(query["value"])
        else:
            # Fallback: combine keys and values into a descriptive string
            search_query = " ".join([str(v) for v in query.values() if isinstance(v, str)])
    else:
        search_query = str(query)
    
    if not search_query.strip():
        search_query = str(query)

    retrieved_docs = vector_store.similarity_search(search_query, k=3)

    serialized = ""
    for doc in retrieved_docs:
        serialized += f"Source: {doc.metadata['source']}\nContent: {doc.page_content}\n\n"

    return serialized

# combining all tools
tools = [retrieve]

# initiating the agent
agent = create_tool_calling_agent(llm, tools, prompt)

# create the agent executor with limits to prevent infinite thinking loops
agent_executor = AgentExecutor(
    agent=agent, 
    tools=tools, 
    verbose=True, 
    max_iterations=3,
    early_stopping_method="force"
)

# initiating streamlit app
st.set_page_config(
    page_title="Marketplace Review",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium CSS injection
st.markdown("""
<style>
/* Load Google Fonts - mimicking Amazon's clean sans-serif */
@import url('https://fonts.googleapis.com/css2?family=Amazon+Ember:wght@300;400;500;700&family=Inter:wght@400;500;600;700&display=swap');

/* Global style overrides - Amazon Dark Mode Base */
.stApp {
    background-color: #0F1111 !important; /* Amazon main dark background */
    font-family: 'Inter', sans-serif !important; /* Close fallback to Amazon Ember */
    color: #F3F3F3 !important;
}

/* Sidebar styling - Amazon Navy */
[data-testid="stSidebar"] {
    background-color: #232F3E !important; /* Amazon header/sidebar navy */
    border-right: 1px solid #37475A !important;
}

[data-testid="stSidebar"] * {
    font-family: 'Inter', sans-serif !important;
}

/* Sidebar Headings */
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
    color: #FFFFFF !important;
    font-weight: 700 !important;
}

/* Custom titles - Amazon Orange branding */
.main-title {
    font-family: 'Inter', sans-serif !important;
    color: #FF9900 !important; /* Amazon Orange */
    font-weight: 800 !important;
    font-size: 2.75rem !important;
    text-align: center !important;
    margin-top: 1rem !important;
    margin-bottom: 0.25rem !important;
    letter-spacing: -0.02em !important;
}

.main-subtitle {
    font-family: 'Inter', sans-serif !important;
    color: #CCCCCC !important;
    text-align: center !important;
    font-size: 1rem !important;
    margin-bottom: 2rem !important;
    font-weight: 400 !important;
}

/* Chat container and bubble adjustments */
.stChatMessage {
    background-color: transparent !important;
    margin-bottom: 1.25rem !important;
    padding: 1.25rem !important;
    border-radius: 8px !important; /* Less rounded, more Amazon-like */
    border: 1px solid #37475A !important; /* Amazon border gray */
    transition: all 0.2s ease !important;
}

.stChatMessage:hover {
    border-color: #FF9900 !important; /* Highlight border on hover */
}

/* User chat bubble */
[data-testid="chatMessage-user"] {
    background-color: #131921 !important; /* Deep navy */
    border-left: 4px solid #FF9900 !important; /* Amazon orange accent */
}

/* Assistant chat bubble */
[data-testid="chatMessage-assistant"] {
    background-color: #232F3E !important; /* Lighter navy */
    border-left: 4px solid #146EB4 !important; /* Prime Blue accent */
}

/* Source badge styles */
.sources-container {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 12px;
}

.source-badge-link {
    text-decoration: none !important;
}

.source-badge {
    background-color: #131921 !important;
    border: 1px solid #37475A !important;
    border-radius: 4px !important;
    padding: 6px 12px !important;
    display: flex;
    align-items: center;
    gap: 6px;
    transition: all 0.2s ease !important;
    cursor: pointer !important;
}

.source-badge:hover {
    background-color: #37475A !important;
    border-color: #FEBD69 !important; /* Light Amazon Orange */
}

.badge-icon {
    font-size: 0.8rem !important;
}

.badge-text {
    font-size: 0.78rem !important;
    color: #FEBD69 !important;
    font-weight: 500 !important;
}

/* Chat Input Styling */
.stChatInputContainer {
    background-color: #131921 !important;
    border: 1px solid #37475A !important;
    border-radius: 8px !important;
}

.stChatInputContainer:focus-within {
    border-color: #FF9900 !important;
    box-shadow: 0 0 0 2px rgba(255, 153, 0, 0.3) !important;
}

/* Clean UI tweaks */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

/* Custom brand elements in sidebar */
.brand-container {
    padding: 1.25rem 1rem !important;
    border-radius: 8px !important;
    background-color: #131921 !important;
    border: 1px solid #37475A !important;
    margin-bottom: 1.5rem !important;
    text-align: center !important;
}

.brand-title {
    font-family: 'Inter', sans-serif !important;
    font-size: 1.3rem !important;
    font-weight: 800 !important;
    color: #FF9900 !important;
    margin-bottom: 0.15rem !important;
}

.brand-pill {
    display: inline-block !important;
    padding: 2px 8px !important;
    border-radius: 4px !important;
    font-size: 0.7rem !important;
    font-weight: 600 !important;
    background: #146EB4 !important; /* Prime Blue */
    color: #FFFFFF !important;
    margin-top: 0.4rem !important;
}

.sidebar-section-title {
    font-family: 'Inter', sans-serif !important;
    font-size: 0.85rem !important;
    font-weight: 700 !important;
    color: #CCCCCC !important;
    text-transform: uppercase !important;
    margin-top: 1.25rem !important;
    margin-bottom: 0.6rem !important;
}

/* Metric card styling in sidebar */
.stat-card {
    background: #131921 !important;
    border: 1px solid #37475A !important;
    border-radius: 4px !important;
    padding: 8px 12px !important;
    margin-bottom: 6px !important;
    display: flex;
    justify-content: space-between;
    align-items: center;
}

.stat-label {
    font-size: 0.75rem !important;
    color: #CCCCCC !important;
}

.stat-val {
    font-size: 0.8rem !important;
    font-weight: 600 !important;
    color: #FF9900 !important;
}

/* Preset buttons styling overrides - Modern Glassmorphic Cards */
div.preset-btn-container div.stButton > button {
    background: linear-gradient(135deg, rgba(255, 255, 255, 0.05) 0%, rgba(255, 255, 255, 0.01) 100%) !important;
    backdrop-filter: blur(10px) !important;
    -webkit-backdrop-filter: blur(10px) !important;
    border: 1px solid rgba(255, 255, 255, 0.1) !important;
    border-top: 1px solid rgba(255, 255, 255, 0.2) !important;
    border-left: 1px solid rgba(255, 255, 255, 0.2) !important;
    color: #E2E8F0 !important;
    border-radius: 12px !important;
    padding: 14px 16px !important;
    font-size: 0.85rem !important;
    font-weight: 500 !important;
    width: 100% !important;
    text-align: left !important;
    transition: all 0.3s cubic-bezier(0.25, 0.8, 0.25, 1) !important;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06) !important;
}

div.preset-btn-container div.stButton > button:hover {
    background: linear-gradient(135deg, rgba(255, 153, 0, 0.15) 0%, rgba(200, 100, 0, 0.05) 100%) !important;
    border-color: rgba(255, 153, 0, 0.5) !important;
    color: #FFFFFF !important;
    transform: translateY(-3px) !important;
    box-shadow: 0 10px 20px -5px rgba(255, 153, 0, 0.3), 0 0 15px rgba(255, 153, 0, 0.1) !important;
}

div.preset-btn-container div.stButton > button:active {
    transform: translateY(0px) !important;
}

/* Clear button styling - subtle secondary Amazon button */
div.clear-btn-container div.stButton > button {
    background: #232F3E !important;
    border: 1px solid #37475A !important;
    color: #FFFFFF !important;
    text-align: center !important;
    box-shadow: none !important;
}

div.clear-btn-container div.stButton > button:hover {
    background: #37475A !important;
    border-color: #FEBD69 !important;
    color: #FFFFFF !important;
}
</style>
""", unsafe_allow_html=True)

# App branding and main header
st.markdown("<div class='main-title'>🛒 Marketplace Review</div>", unsafe_allow_html=True)
st.markdown("<div class='main-subtitle'>AI-Powered Product Review & Sentiment Analysis Assistant</div>", unsafe_allow_html=True)

# initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar panel
with st.sidebar:
    # Sidebar Header
    st.markdown("""
    <div class='brand-container'>
        <div class='brand-title'>🛒 Marketplace Review</div>
        <div class='brand-pill'>Your Marketplace Product Reviewer Assistant</div>
    </div>
    """, unsafe_allow_html=True)
    
    # System Specs & Dashboard Info
    st.markdown("<div class='sidebar-section-title'>🖥️ System Status</div>", unsafe_allow_html=True)
    
    active_chat_model = os.getenv("CHAT_MODEL", "Unknown Model")
    embedding_model = os.getenv("EMBEDDING_MODEL", "Unknown Embedding")
    qdrant_url = os.getenv("QDRANT_URL")
    db_loc = qdrant_url if qdrant_url else os.getenv("DATABASE_LOCATION", "qdrant_db")
    total_msgs = len(st.session_state.messages)
    
    st.markdown(f"""
    <div class='stat-card'><span class='stat-label'>Agent LLM</span><span class='stat-val'>{active_chat_model}</span></div>
    <div class='stat-card'><span class='stat-label'>Embeddings</span><span class='stat-val'>{embedding_model}</span></div>
    <div class='stat-card'><span class='stat-label'>Review Database</span><span class='stat-val'>{db_loc}</span></div>
    <div class='stat-card'><span class='stat-label'>Session Messages</span><span class='stat-val'>{total_msgs}</span></div>
    """, unsafe_allow_html=True)
    
    # Quick presets section
    st.markdown("<div class='sidebar-section-title'>💡 Conversation Starters</div>", unsafe_allow_html=True)
    st.markdown("<div class='preset-btn-container'>", unsafe_allow_html=True)
    
    preset_clicked = None
    if st.button("📊 Summarize user reviews & sentiment"):
        preset_clicked = "Summarize the customer reviews and overall user sentiment for HP Color LaserJet Pro MFP 3301fdw"
    if st.button("⭐ Extract top pros & cons"):
        preset_clicked = "What are the main pros and cons described in the customer feedback for HP Color LaserJet Pro MFP 3301fdw ?"
    if st.button("🛍️ Reviewer value & satisfaction score"):
        preset_clicked = "What is the consensus among reviewers regarding purchase value and overall satisfaction?"
        
    st.markdown("</div>", unsafe_allow_html=True)
    st.markdown("<div style='margin-top: 2rem;'></div>", unsafe_allow_html=True)
    
    # Controls
    st.markdown("<div class='sidebar-section-title'>⚙️ Control Panel</div>", unsafe_allow_html=True)
    st.markdown("<div class='clear-btn-container'>", unsafe_allow_html=True)
    if st.button("🗑️ Clear History"):
        st.session_state.messages = []
        st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

# Parse response sources and display beautifully
def render_assistant_message(message_content: str):
    import re
    # Regular expression to identify sources
    pattern = r"Source:\s*(https?://\S+)"
    
    # Find all sources
    sources = re.findall(pattern, message_content)
    
    # Strip URL content to clean text
    cleaned_content = re.sub(pattern, "", message_content).strip()
    # Clean dangling "Source:" lines
    cleaned_content = re.sub(r"\n*Source:\s*$", "", cleaned_content).strip()
    
    # Output the text content
    st.markdown(cleaned_content)
    
    # Render interactive verified sources cards if found
    if sources:
        st.markdown("<div style='margin-top: 16px; font-weight: 600; font-size: 0.78rem; color: #818cf8; font-family: \"Outfit\", sans-serif; display: flex; align-items: center; gap: 6px;'>🛡️ VERIFIED REFERENCES</div>", unsafe_allow_html=True)
        
        badges_html = "<div class='sources-container'>"
        for i, source in enumerate(sources):
            display_name = "External Reference"
            if "amazon.com" in source:
                display_name = "Amazon Store Page 🛒"
            elif "lenovo.com" in source:
                display_name = "Lenovo Product Details 🎮"
            
            badges_html += f"""
            <a href='{source}' target='_blank' class='source-badge-link'>
                <div class='source-badge'>
                    <span class='badge-icon'>🔗</span>
                    <span class='badge-text'>{display_name}</span>
                </div>
            </a>
            """
        badges_html += "</div>"
        st.markdown(badges_html, unsafe_allow_html=True)

# display chat messages from history on app rerun
for message in st.session_state.messages:
    if isinstance(message, HumanMessage):
        with st.chat_message("user", avatar="👤"):
            st.markdown(message.content)
    elif isinstance(message, AIMessage):
        with st.chat_message("assistant", avatar="🛒"):
            render_assistant_message(message.content)

# create the bar where we can type messages
user_question = st.chat_input("Ask a question about reviews, ratings, pros & cons, or consumer sentiment...")

# check active query
active_query = user_question or preset_clicked

# did the user submit a prompt or activate a preset?
if active_query:
    # 1. Add user prompt to screen and history
    st.session_state.messages.append(HumanMessage(active_query))
    with st.chat_message("user", avatar="👤"):
        st.markdown(active_query)

    # 2. Invoke the agent with interactive loading spinner
    with st.chat_message("assistant", avatar="🛒"):
        with st.spinner("🧠 Analyzing consumer reviews & extracting sentiment..."):
            try:
                result = agent_executor.invoke({
                    "input": active_query, 
                    "chat_history": st.session_state.messages[:-1]
                })
                ai_message = result["output"]
                render_assistant_message(ai_message)
                st.session_state.messages.append(AIMessage(ai_message))
            except Exception as e:
                logger.error(f"Agent invocation failed: {e}", exc_info=True)
                error_msg = f"Sorry, I encountered an error while processing your request. Please try again. ({str(e)})"
                st.error(error_msg)
                st.session_state.messages.append(AIMessage(error_msg))
    
    # If preset was used, we rerun to update state variables cleanly
    if preset_clicked:
        st.rerun()

