import time
from load import load_pdf
from split import split_text
from embed import build_vector_store
from ask import ask


eval_cases = [
    {
        "question": "What are common symptoms of influenza?",
        "keyword": "fever",
        "ref_chunk": "fever",
        "ref_answer": "fever",
    },
]


def evaluate_rag(store, cases):
    hits = []
    rrs = []
    grounded = []
    correctness = []
    times = []

    for case in cases:
        question = case["question"]
        keyword = case["keyword"]
        ref_chunk = case["ref_chunk"]
        ref_answer = case["ref_answer"]

        start = time.time()
        chunks = store.similarity_search(question, k=3)
        context = "\n\n".join(c.page_content for c in chunks)
        answer = ask(question, context)
        times.append(time.time() - start)

        rank = next((i for i, c in enumerate(chunks, 1) if keyword.lower() in c.page_content.lower()), None)
        hits.append(1 if rank else 0)
        rrs.append(1 / rank if rank else 0)
        grounded.append(1 if ref_chunk.lower() in context.lower() else 0)
        correctness.append(1 if ref_answer.lower() in answer.lower() else 0)

        print(f"Question: {question}")
        print(f"Answer: {answer}")
        print(f"Context: {context}")
        print(f"Rank: {rank}")
        print(f"Hits: {hits}")
        print(f"RRs: {rrs}")
        print(f"Grounded: {grounded}")
        print(f"Correctness: {correctness}")
        print(f"Times: {times}")


if __name__ == "__main__":
    store = build_vector_store(split_text(load_pdf("sample pdf/Comprehensive Guide to Common Illnesses & Symptom Reference.pdf")))
    evaluate_rag(store, eval_cases)