import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

def load_and_chunk_pdf(file_path: str, chunk_size: int = 700, chunk_overlap: int = 100):
    """
    Reads a PDF document from the given path and splits it into smaller, 
    overlapping chunks so the LLM can easily read it later.
    """
    # Quick guard rails to make sure the file actually exists
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Missing file! Could not find: {file_path}")
        
    print(f"📂 Reading file: {file_path}...")
    
    # Step 1: Load the PDF pages into memory
    loader = PyPDFLoader(file_path)
    pages = loader.load()
    print(f"📄 Successfully loaded {len(pages)} pages.")
    
    # Step 2: Setup the text splitter
    # RecursiveCharacterTextSplitter is smart—it tries to split by paragraphs first,
    # then sentences, then words, so your text doesn't get cut awkwardly in half.
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""]
    )
    
    # Step 3: Cut the text into pieces
    chunks = text_splitter.split_documents(pages)
    print(f"✂️ Document split into {len(chunks)} text chunks.")
    
    return chunks


# =====================================================================
# TESTING BLOCK
# =====================================================================
# This block will ONLY run when you execute this script directly.
# It won't interfere when we import this function into our app later.
if __name__ == "__main__":
    print("\n--- Starting Ingestion Test Run ---")
    
    # Target your uploaded Amazon business FAQ PDF
    target_pdf = os.path.join("data", "amazon-business-faq.pdf")
    
    try:
        # Run our chunking function
        processed_chunks = load_and_chunk_pdf(target_pdf)
        
        # Print a sneak-peek of the first chunk to verify it worked
        print("\n🔥 Test Successful! Here is a preview of Chunk #1:")
        print("=" * 60)
        print(processed_chunks[0].page_content)
        print("=" * 60)
        
    except Exception as e:
        print(f"\n❌ Test Failed! Error: {e}")