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
from langchain import hub
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import tool

# load environment variables
load_dotenv()  

###############################   INITIALIZE EMBEDDINGS MODEL  #################################################################################################

embeddings = OllamaEmbeddings(
    model=os.getenv("EMBEDDING_MODEL"),
)

###############################   INITIALIZE QDRANT VECTOR STORE   #############################################################################################

client = QdrantClient(path=os.getenv("DATABASE_LOCATION"))

vector_store = QdrantVectorStore(
    client=client,
    collection_name=os.getenv("COLLECTION_NAME"),
    embedding=embeddings,
)


###############################   INITIALIZE CHAT MODEL   #######################################################################################################

llm = init_chat_model(
    os.getenv("CHAT_MODEL"),
    model_provider=os.getenv("MODEL_PROVIDER"),
    temperature=0
)

       


# pulling prompt from hub
prompt = PromptTemplate.from_template("""                                
You are a helpful assistant. You will be provided with a query and a chat history.
Your task is to retrieve relevant information from the vector store and provide a response.
For this you use the tool 'retrieve' to get the relevant information.
                                      
The query is as follows:                    
{input}

The chat history is as follows:
{chat_history}

Please provide a concise and informative response based on the retrieved information.
If you don't know the answer, say "I don't know" (and don't provide a source).
                                      
You can use the scratchpad to store any intermediate results or notes.
The scratchpad is as follows:
{agent_scratchpad}

For every piece of information you provide, also provide the source.

Return text as follows:

<Answer to the question>
Source: source_url
""")


from typing import Union

# creating the retriever tool
@tool
def retrieve(query: Union[str, dict]):
    """Retrieve information related to a query."""
    if isinstance(query, dict):
        query = query.get("value", str(query))

    retrieved_docs = vector_store.similarity_search(query, k=2)

    serialized = ""

    for doc in retrieved_docs:
        serialized += f"Source: {doc.metadata['source']}\nContent: {doc.page_content}\n\n"

    return serialized

# combining all tools
tools = [retrieve]

# initiating the agent
agent = create_tool_calling_agent(llm, tools, prompt)

# create the agent executor
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

# initiating streamlit app
st.set_page_config(
    page_title="Aether | Product Review Analyzer",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium CSS injection
st.markdown("""
<style>
/* Load Google Fonts */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&family=Outfit:wght@400;500;600;700;800&display=swap');

/* Global style overrides */
.stApp {
    background-color: #08090d !important;
    background-image: 
        radial-gradient(at 0% 0%, rgba(99, 102, 241, 0.12) 0px, transparent 50%),
        radial-gradient(at 100% 100%, rgba(6, 182, 212, 0.08) 0px, transparent 50%),
        radial-gradient(at 50% 50%, rgba(139, 92, 246, 0.03) 0px, transparent 40%) !important;
    font-family: 'Inter', sans-serif !important;
    color: #e2e8f0 !important;
}

/* Sidebar styling */
[data-testid="stSidebar"] {
    background-color: rgba(10, 12, 20, 0.8) !important;
    backdrop-filter: blur(20px) !important;
    border-right: 1px solid rgba(255, 255, 255, 0.06) !important;
}

[data-testid="stSidebar"] * {
    font-family: 'Inter', sans-serif !important;
}

/* Sidebar Headings */
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
    font-family: 'Outfit', sans-serif !important;
    background: linear-gradient(135deg, #a78bfa 0%, #38bdf8 100%) !important;
    -webkit-background-clip: text !important;
    -webkit-text-fill-color: transparent !important;
    font-weight: 700 !important;
}

/* Custom titles */
.main-title {
    font-family: 'Outfit', sans-serif !important;
    background: linear-gradient(135deg, #c084fc 0%, #818cf8 50%, #22d3ee 100%) !important;
    -webkit-background-clip: text !important;
    -webkit-text-fill-color: transparent !important;
    font-weight: 800 !important;
    font-size: 2.75rem !important;
    text-align: center !important;
    margin-top: 1rem !important;
    margin-bottom: 0.25rem !important;
    letter-spacing: -0.03em !important;
    filter: drop-shadow(0px 4px 12px rgba(129, 140, 248, 0.15)) !important;
}

.main-subtitle {
    font-family: 'Inter', sans-serif !important;
    color: #94a3b8 !important;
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
    border-radius: 18px !important;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.12) !important;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
}

.stChatMessage:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 30px rgba(0, 0, 0, 0.2) !important;
    border-color: rgba(255, 255, 255, 0.15) !important;
}

/* User chat bubble */
[data-testid="chatMessage-user"] {
    background: linear-gradient(135deg, rgba(99, 102, 241, 0.1) 0%, rgba(139, 92, 246, 0.15) 100%) !important;
    border: 1px solid rgba(139, 92, 246, 0.2) !important;
    box-shadow: 0 8px 32px 0 rgba(99, 102, 241, 0.03) !important;
}

/* Assistant chat bubble */
[data-testid="chatMessage-assistant"] {
    background: rgba(17, 24, 39, 0.4) !important;
    backdrop-filter: blur(12px) !important;
    border: 1px solid rgba(255, 255, 255, 0.05) !important;
    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.15) !important;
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
    background: rgba(255, 255, 255, 0.02) !important;
    border: 1px solid rgba(255, 255, 255, 0.06) !important;
    border-radius: 10px !important;
    padding: 6px 12px !important;
    display: flex;
    align-items: center;
    gap: 6px;
    transition: all 0.25s ease !important;
    cursor: pointer !important;
}

.source-badge:hover {
    background: rgba(99, 102, 241, 0.12) !important;
    border-color: rgba(99, 102, 241, 0.3) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 12px rgba(99, 102, 241, 0.1) !important;
}

.badge-icon {
    font-size: 0.8rem !important;
}

.badge-text {
    font-size: 0.78rem !important;
    color: #cbd5e1 !important;
    font-weight: 500 !important;
}

/* Chat Input Styling */
.stChatInputContainer {
    background-color: rgba(13, 16, 26, 0.7) !important;
    backdrop-filter: blur(16px) !important;
    border: 1px solid rgba(255, 255, 255, 0.06) !important;
    border-radius: 20px !important;
    box-shadow: 0 10px 40px rgba(0, 0, 0, 0.25) !important;
    transition: all 0.3s ease !important;
}

.stChatInputContainer:focus-within {
    border-color: rgba(139, 92, 246, 0.4) !important;
    box-shadow: 0 10px 40px rgba(139, 92, 246, 0.1) !important;
}

/* Clean UI tweaks */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

/* Custom brand elements in sidebar */
.brand-container {
    padding: 1.25rem 1rem !important;
    border-radius: 14px !important;
    background: linear-gradient(135deg, rgba(99, 102, 241, 0.08) 0%, rgba(139, 92, 246, 0.04) 100%) !important;
    border: 1px solid rgba(139, 92, 246, 0.12) !important;
    margin-bottom: 1.5rem !important;
    text-align: center !important;
}

.brand-title {
    font-family: 'Outfit', sans-serif !important;
    font-size: 1.3rem !important;
    font-weight: 800 !important;
    margin-bottom: 0.15rem !important;
    background: linear-gradient(135deg, #a78bfa 0%, #38bdf8 100%) !important;
    -webkit-background-clip: text !important;
    -webkit-text-fill-color: transparent !important;
}

.brand-pill {
    display: inline-block !important;
    padding: 2px 8px !important;
    border-radius: 10px !important;
    font-size: 0.7rem !important;
    font-weight: 600 !important;
    background: rgba(34, 197, 94, 0.08) !important;
    color: #4ade80 !important;
    border: 1px solid rgba(34, 197, 94, 0.15) !important;
    margin-top: 0.4rem !important;
}

.sidebar-section-title {
    font-family: 'Outfit', sans-serif !important;
    font-size: 0.8rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.06em !important;
    color: #64748b !important;
    text-transform: uppercase !important;
    margin-top: 1.25rem !important;
    margin-bottom: 0.6rem !important;
}

/* Metric card styling in sidebar */
.stat-card {
    background: rgba(255, 255, 255, 0.01) !important;
    border: 1px solid rgba(255, 255, 255, 0.04) !important;
    border-radius: 10px !important;
    padding: 8px 12px !important;
    margin-bottom: 6px !important;
    display: flex;
    justify-content: space-between;
    align-items: center;
}

.stat-label {
    font-size: 0.75rem !important;
    color: #64748b !important;
}

.stat-val {
    font-size: 0.8rem !important;
    font-weight: 600 !important;
    color: #cbd5e1 !important;
    font-family: 'Outfit', sans-serif !important;
}

/* Preset buttons styling overrides in Streamlit */
div.stButton > button {
    background: rgba(255, 255, 255, 0.02) !important;
    border: 1px solid rgba(255, 255, 255, 0.05) !important;
    color: #94a3b8 !important;
    border-radius: 10px !important;
    padding: 8px 12px !important;
    font-size: 0.8rem !important;
    font-weight: 500 !important;
    width: 100% !important;
    text-align: left !important;
    transition: all 0.2s ease !important;
}

div.stButton > button:hover {
    background: linear-gradient(135deg, rgba(99, 102, 241, 0.1) 0%, rgba(139, 92, 246, 0.1) 100%) !important;
    border-color: rgba(139, 92, 246, 0.25) !important;
    color: #a78bfa !important;
    transform: translateX(2px) !important;
}

/* Clear button styling */
div.clear-btn-container div.stButton > button {
    background: rgba(239, 68, 68, 0.04) !important;
    border: 1px solid rgba(239, 68, 68, 0.12) !important;
    color: #f87171 !important;
    text-align: center !important;
}

div.clear-btn-container div.stButton > button:hover {
    background: rgba(239, 68, 68, 0.1) !important;
    border-color: rgba(239, 68, 68, 0.3) !important;
    color: #ef4444 !important;
}
</style>
""", unsafe_allow_html=True)

# App branding and main header
st.markdown("<div class='main-title'>🔮 AETHER REVIEWS</div>", unsafe_allow_html=True)
st.markdown("<div class='main-subtitle'>AI-Powered Product Review & Sentiment Analysis Assistant</div>", unsafe_allow_html=True)

# initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar panel
with st.sidebar:
    # Sidebar Header
    st.markdown("""
    <div class='brand-container'>
        <div class='brand-title'>🔮 AETHER REVIEWS</div>
        <div class='brand-pill'>🟢 SENTIMENT PULSE ACTIVE</div>
    </div>
    """, unsafe_allow_html=True)
    
    # System Specs & Dashboard Info
    st.markdown("<div class='sidebar-section-title'>🖥️ System Status</div>", unsafe_allow_html=True)
    
    active_chat_model = os.getenv("CHAT_MODEL", "Unknown Model")
    embedding_model = os.getenv("EMBEDDING_MODEL", "Unknown Embedding")
    db_loc = os.getenv("DATABASE_LOCATION", "qdrant_db")
    total_msgs = len(st.session_state.messages)
    
    st.markdown(f"""
    <div class='stat-card'><span class='stat-label'>Agent LLM</span><span class='stat-val'>{active_chat_model}</span></div>
    <div class='stat-card'><span class='stat-label'>Embeddings</span><span class='stat-val'>{embedding_model}</span></div>
    <div class='stat-card'><span class='stat-label'>Review Database</span><span class='stat-val'>{db_loc}</span></div>
    <div class='stat-card'><span class='stat-label'>Session Messages</span><span class='stat-val'>{total_msgs}</span></div>
    """, unsafe_allow_html=True)
    
    # Quick presets section
    st.markdown("<div class='sidebar-section-title'>💡 Conversation Starters</div>", unsafe_allow_html=True)
    
    preset_clicked = None
    if st.button("📊 Summarize user reviews & sentiment"):
        preset_clicked = "Summarize the customer reviews and overall user sentiment for Lenovo Legion Go S - 2025"
    if st.button("⭐ Extract top pros & cons"):
        preset_clicked = "What are the main pros and cons described in the customer feedback for Lenovo Legion Go S?"
    if st.button("🛍️ Reviewer value & satisfaction score"):
        preset_clicked = "What is the consensus among reviewers regarding purchase value and overall satisfaction?"
        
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
        with st.chat_message("assistant", avatar="🔮"):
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
    with st.chat_message("assistant", avatar="🔮"):
        with st.spinner("🧠 Analyzing consumer reviews & extracting sentiment..."):
            result = agent_executor.invoke({
                "input": active_query, 
                "chat_history": st.session_state.messages[:-1]
            })
            ai_message = result["output"]
            render_assistant_message(ai_message)

    st.session_state.messages.append(AIMessage(ai_message))
    
    # If preset was used, we rerun to update state variables cleanly
    if preset_clicked:
        st.rerun()

