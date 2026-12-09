
from load import load_pdf
from split import split_text
from embed import build_vector_store


def ask(store, question, k=3):
    result = store.similarity_search(question, k=k)
    context = ""

    for r in result:
        context += r.page_content + "\n"

    return context


if __name__ == "__main__":

    path = "sample.pdf/document.pdf"

    documents = load_pdf(path)
    chunks = split_text(documents)
    store = build_vector_store(chunks)

    question = input("Enter your question: ")

    answer = ask(store, question)

    print("\nRetrieved Context:\n")
    print(answer)
