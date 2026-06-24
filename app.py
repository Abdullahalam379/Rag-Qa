import utils.transport
import utils.session
import streamlit as st
from modules.rag_chain import get_rag_chain

# 1. App Webpage Configuration
st.set_page_config(
    page_title="RAG Document Q&A", 
    page_icon="🧠", 
    layout="centered"
)

st.title("📄 RAG-Powered Document Q&A System")
st.caption("Ask questions in natural language based on your uploaded Amazon Business FAQ document.")
st.markdown("---")

# 2. Initialize the RAG Chain (Cached so it doesn't reload on every button press)
@st.cache_resource
def initialize_bot():
    return get_rag_chain()

try:
    bot = initialize_bot()
except Exception as e:
    st.error(f"⚠️ Error initializing the RAG brain. Ensure you populated the vector store! Details: {e}")
    st.stop()

# 3. Set Up Memory (Session State) to track conversation history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# 4. Render existing chat messages on screen refresh
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 5. Handle New User Input
if user_query := st.chat_input("Ask a question about your documents..."):
    
    # Render the user's message instantly
    with st.chat_message("user"):
        st.markdown(user_query)
    # Add it to memory
    st.session_state.chat_history.append({"role": "user", "content": user_query})
    
    # Generate the AI response
    with st.chat_message("assistant"):
        with st.spinner("Reviewing documents..."):
            try:
                # Fire the query into our LangChain RAG pipeline
                response = bot.invoke({"input": user_query})
                answer = response["answer"]
                
                # Render response to screen
                st.markdown(answer)
                # Save response to memory
                st.session_state.chat_history.append({"role": "assistant", "content": answer})
                
            except Exception as e:
                st.error(f"An unexpected error occurred: {e}")