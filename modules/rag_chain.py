import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from modules.vector_engine import load_existing_vector_store

# Load API keys from your .env
load_dotenv()

def get_rag_chain():
    """
    Connects the stored FAISS vector database to the OpenAI LLM 
    using a custom prompt template.
    """
    # 1. Load the FAISS database we built in the last step
    vector_store = load_existing_vector_store()
    
    # 2. Convert it into a retriever
    # search_kwargs={"k": 3} tells it to fetch the top 3 most relevant text chunks
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    
    # 3. Initialize the OpenAI Chat Model
    # We set temperature to 0 because we want factual answers, not creative writing
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    
    # 4. Craft a strict prompt template so the LLM doesn't hallucinate
    system_prompt = (
        "You are an expert document assistant. Answer the user's question using ONLY "
        "the provided context below. If the context doesn't contain the answer, say "
        "'I cannot find the answer in the provided document.' Don't make things up.\n\n"
        "Context:\n{context}"
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])
    
    # 5. Assemble the standalone chains into a complete Retrieval Chain
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)
    
    return rag_chain


# =====================================================================
# TESTING BLOCK
# =====================================================================
if __name__ == "__main__":
    print("\n--- Starting RAG Chain Test Run ---")
    try:
        # Build the chain
        bot = get_rag_chain()
        
        # Ask a targeted question based on your Amazon Business FAQ PDF text
        query = "What should I do if I see an error saying 'I don't have permissions to close this account'?"
        print(f"💬 Sending Query to LLM: '{query}'\n")
        
        # Run the chain
        response = bot.invoke({"input": query})
        
        print("🔥 LLM Smart Response:")
        print("=" * 60)
        print(response["answer"])
        print("=" * 60)
        
    except Exception as e:
        print(f"\n❌ Test Failed! Error: {e}")