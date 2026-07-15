import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate

# =====================================================
# Load Environment Variables
# =====================================================

load_dotenv()

# =====================================================
# Load Embedding Model (Runs Locally)
# =====================================================

print("Loading HuggingFace Embedding Model...\n")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

persist_directory = "chroma_db"

# =====================================================
# Create Chroma Database (Only First Time)
# =====================================================

if not os.path.exists(persist_directory):

    print("Creating Chroma Database...\n")

    loader = PyPDFLoader("sample.pdf")
    documents = loader.load()

    print(f"Loaded {len(documents)} pages.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
    )

    chunks = splitter.split_documents(documents)

    print(f"Created {len(chunks)} chunks.")

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory,
    )

    print("\n✅ Chroma Database Created Successfully!")

else:

    print("Loading Existing Chroma Database...\n")

    vectorstore = Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings,
    )

# =====================================================
# Retriever
# =====================================================

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)

# =====================================================
# Local LLM (Ollama)
# =====================================================

model = OllamaLLM(
    model="mistral",
    base_url="http://localhost:11434"
)

# =====================================================
# Prompt Template
# =====================================================

prompt = PromptTemplate.from_template(
"""
You are a helpful AI Assistant.

Answer ONLY using the provided context.

If the answer is not available in the context, reply exactly:

"I couldn't find this information in the PDF."

Context:
{context}

Question:
{question}

Answer:
"""
)

# =====================================================
# Chatbot Started
# =====================================================

print("\n" + "=" * 60)
print("📄 RAG PDF Chatbot Ready!")
print("Type 'exit' to stop.")
print("=" * 60)

# =====================================================
# Chat Loop
# =====================================================

while True:

    question = input("\nYou : ")

    if question.lower() == "exit":
        print("\n👋 Goodbye!")
        break

    try:

        docs = retriever.invoke(question)

        if not docs:
            print("\nBot:")
            print("I couldn't find this information in the PDF.")
            continue

        context = "\n\n".join(
            doc.page_content for doc in docs
        )

        final_prompt = prompt.format(
            context=context,
            question=question,
        )

        response = model.invoke(final_prompt)

        print("\n🤖 Bot:\n")
        print(response)

        print("\n" + "=" * 60)

    except Exception as e:
        print("\n❌ Error:", e)