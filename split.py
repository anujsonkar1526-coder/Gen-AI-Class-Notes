from langchain.text_splitter import RecursiveCharacterTextSplitter
from load import load_pdf


def split_text(text):
    splitter=RecursiveCharacterTextSplitter(chunk_size=100, chech_overlap=20)
    chunks= splitter.split_text(text)
    return chunks


if __name__=="__main__":
    chunks=split_text(load_pdf("sample.pdf/document.pdf"))
    print(len(chunks))
    print(chunks[0].pages.content)