from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma
from langchain.document_loaders import DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

DOCS_PATH = "./data/docs"
DB_PATH = "./vectorstore/chroma_db"

print("📚 Cargando documentos...")
loader = DirectoryLoader(DOCS_PATH, glob="**/*.md")
documents = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=700,
    chunk_overlap=150
)
chunks = splitter.split_documents(documents)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-mpnet-base-v2"
)

print("🔍 Construyendo vector store ChromaDB...")
db = Chroma.from_documents(
    chunks,
    embedding=embeddings,
    persist_directory=DB_PATH
)

db.persist()
print("🎉 Vector store generado correctamente.")
