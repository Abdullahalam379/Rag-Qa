import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

# Load environment variables from your .env file (gets your OPENAI_API_KEY)
load_dotenv()

# Define where we want to save our FAISS database
DB_FAISS_PATH = os.path.join("vectorstore", "db_faiss")

def create_vector_store(chunks):
    """
    Takes text chunks, converts them into embeddings via OpenAI,
    and saves them as a local FAISS database.
    """
    print("🧠 Initializing OpenAI Embeddings...")
    # This automatically looks for OPENAI_API_KEY in your environment/.env file
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    
    print("⚡ Creating FAISS vector database from chunks (this might take a brief moment)...")
    vector_store = FAISS.from_documents(chunks, embeddings)
    
    print(f"💾 Saving vector database locally to: {DB_FAISS_PATH}")
    vector_store.save_local(DB_FAISS_PATH)
    print("✅ Vector store saved successfully!")
    
    return vector_store

def load_existing_vector_store():
    """
    Loads the locally saved FAISS database so we don't have to 
    re-embed the documents every time.
    """
    if not os.path.exists(DB_FAISS_PATH):
        raise FileNotFoundError(f"No vector store found at {DB_FAISS_PATH}. Please create one first.")
        
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    print(f"📂 Loading existing vector store from {DB_FAISS_PATH}...")
    return FAISS.load_local(DB_FAISS_PATH, embeddings, allow_dangerous_deserialization=True)


# =====================================================================
# TESTING BLOCK
# =====================================================================
if __name__ == "__main__":
    print("\n--- Starting Vector Engine Test Run ---")
    from modules.ingestion import load_and_chunk_pdf
    
    # 1. Get the chunks from our previous step
    pdf_path = os.path.join("data", "amazon-business-faq.pdf")
    
    try:
        chunks = load_and_chunk_pdf(pdf_path)
        
        # 2. Convert chunks to vectors and save them
        vector_db = create_vector_store(chunks)
        
        # 3. Quick Test: Let's try searching the vector database directly!
        query = "How do I access my Amazon Business account?"
        print(f"\n🔍 Testing similarity search for query: '{query}'")
        
        # Pull the top 2 most relevant chunks matching the query
        docs = vector_db.similarity_search(query, k=2)
        
        print("\n🔥 Search Test Successful! Top matching chunk found:")
        print("=" * 60)
        print(docs[0].page_content)
        print("=" * 60)
        
    except Exception as e:
        print(f"\n❌ Test Failed! Error: {e}")