from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from load import load_pdf
from split import split_text


load_dotenv()

def build_vector_store(chunks):
    embeddings = GoogleGenerativeAIEmbeddings(model="")
    vector_store=InMemoryVectorStore.from_texts(
        text=[chunk.page_content for chunk in chunks],
        embedding=embeddings,
    )
    return vector_store  

if __name__=="__main__":
    chunks=split_text(load_pdf("sample.pdf/document.pdf"))
    vector_store=build_vector_store(chunks)
    print(vector_store)