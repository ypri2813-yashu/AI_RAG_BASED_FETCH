
import streamlit as st
import os

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI


# Load API key
load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")


# Streamlit page
st.title("📚 AI Knowledge Base")
st.write("Ask questions from your research PDF")


# PDF location
pdf_path = r"documents\identityshield_report_page43_onward_fixed (1).pdf"


# Step 1: Extract text from PDF
if st.button("Process PDF"):

    loader = PyPDFLoader(pdf_path)

    documents = loader.load()

    st.success("PDF text extracted!")


    # Step 2: Split text into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_documents(documents)

    st.write("Total chunks:", len(chunks))


    # Step 3: Convert chunks into embeddings
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


    # Step 4: Store embeddings in ChromaDB
    db = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory="chroma_db"
    )

    st.success("PDF stored in ChromaDB!")


# Step 5: User enters a question
st.subheader("Ask your doubt")

question = st.text_input("Enter your question")


# Step 6: Retrieve relevant chunks from ChromaDB
if st.button("Get Answer"):

    if not question:
        st.warning("Enter a question first.")

    elif not os.path.exists("chroma_db"):
        st.warning("Process the PDF first.")

    elif not api_key:
        st.error("Gemini API key is missing in .env")

    else:

        # Connect to existing ChromaDB
        embedding_model = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        db = Chroma(
            persist_directory="chroma_db",
            embedding_function=embedding_model
        )

        results = db.similarity_search(question, k=3)


        # Step 7: Collect retrieved text
        context = ""

        for result in results:
            context += result.page_content + "\n\n"


        # Step 8: Connect Gemini
        llm = ChatGoogleGenerativeAI(
            model="gemini-3.8-flash",
            google_api_key=api_key
        )


        # Step 9: Send context and question to LLM
        prompt = f"""
        Answer the question using only the context below.

        If the answer is not present in the context,
        say that it was not found in the PDF.

        Context:
        {context}

        Question:
        {question}
        """

        response = llm.invoke(prompt)


        # Step 10: Display answer
        st.subheader("AI Answer")

        st.write(response.content)


        # Step 11: Display source pages
        st.subheader("Sources")

        for result in results:

            page = result.metadata.get("page", 0) + 1

            st.write("PDF Page:", page)
            st.write(result.page_content)
            st.divider()
