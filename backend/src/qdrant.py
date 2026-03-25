from langchain_community.vectorstores import Qdrant
from langchain.embeddings import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import WebBaseLoader

from qdrant_clients import QdrantClient, models

from decouple import config 

qdrant_api_key = config("QDRANT_API_KEY")
qdrant_url = config("QDRANT_URL")
collection_name = "Websites"

client = QdrantClient(
    url=qdrant_url,
    api_key=qdrant_api_key
)

vector_store = Qdrant(
    client=client,
    collection_name=collection_name,
    embeddings=OpenAIEmbeddings(
        api_key=config("OPEN_AI_KEY")
    )
)

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=20.
    length_function=len
)

def create_collection(collection_name):
    client.create_collection(
        collection_name=collection_name,
        vector_config=models.VectorParams(size=1536, distance= models.Distance.Cosine)
    )
    print(f"Collection {collection_name} created successfully")

def upload_website_to_collection(url:str):
    loader = WebBaseLoader(url)
    docs = loader.load_and_split(text_splitter)
    for doc in docs:
        doc.metadeta = {"source_url":url}
    
    vector_store.add_documents(docs)
    print(f"Successfully uploaded {len(docs)} documents to collection {collection_name}")

create_collection(collection_name)
upload_website_to_collection("https://hamel.dev/blog/posts/evals/")


