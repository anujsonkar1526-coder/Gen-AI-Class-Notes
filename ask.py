import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAI
from load import load_pdf
from split import split_text
from embed import build_vector_store
from retrieved import retrieve

load_dotenv()

llm= GoogleGenerativeAI(model="gemini-2.5-flash")

def ask(quection,context):
    prompt=("answer from the context.context:{context}.question:{question}")
    answer=llm.invoke(prompt)
    return answer.content

if __name__=="__main__":
    text=load_pdf("sample.pdf/document.pdf")
    texts=split_text(text)
    store=build_vector_store(texts)
    print("chat with ypur pdf :type exit.")
while True:
    question=input("question")
    if question.lower()=="exit":
        break
    print(ask(question,retrieve(store.question)))