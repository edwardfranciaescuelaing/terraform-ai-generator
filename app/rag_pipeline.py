from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from app.llm_loader import load_local_llm
from app.prompt_templates import TERRAFORM_PROMPT

DB_PATH = "./vectorstore/chroma_db"

def load_rag_chain():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-mpnet-base-v2"
    )

    db = Chroma(
        persist_directory=DB_PATH,
        embedding_function=embeddings
    )

    retriever = db.as_retriever(search_kwargs={"k": 4})
    llm = load_local_llm()

    prompt = PromptTemplate(
        template=TERRAFORM_PROMPT,
        input_variables=["context", "query"]
    )

    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        chain_type_kwargs={"prompt": prompt},
        return_source_documents=True
    )

    return chain

if __name__ == "__main__":
    chain = load_rag_chain()
    result = chain("Crear un bucket S3 público llamado 'demo-bucket'")
    print(result["result"])