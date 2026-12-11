"""Run the scanned-handbook RAG demo, then evaluate dense and hybrid retrieval."""
import argparse
import csv
import re
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from time import perf_counter
from zoneinfo import ZoneInfo

import pytesseract
import torch
from sentence_transformers import SentenceTransformer

from pipeline import (
    DPI, EMBEDDING_MODEL, K, LLM_MODEL, MAX_CHARS, MIN_CHARS, SIMILARITY_THRESHOLD,
    PassageSelector, Search, answer_question, clean_pages, extract_pages, semantic_chunks,
)

ROOT = Path(__file__).resolve().parent
DEMO_QUESTIONS = (
    "What time do the hostel gates close on a Saturday?",
    "Can I keep an electric kettle in my room?",
    "What is the placement record of the college?",
)
RETRIEVAL_QUESTION = "I am going home for a week. Can I get money back for meals?"
CLEAN_METHODS = (
    "Whitespace Removal", "Header and Footer Removal", "Page Number Removal",
    "Duplicate Text Removal", "Text Normalization",
)
FORM_SECTIONS = (
    ("steps_0_to_2.txt", range(0, 3)),
    ("steps_3_to_5.txt", range(3, 6)),
    ("steps_6_and_7.txt", range(6, 8)),
    ("step_8_run_complete.txt", range(8, 9)),
)


class Report:
    def __init__(self):
        self.blocks = {}

    def step(self, number, title):
        self.blocks[number] = []
        self.line(f"========== STEP {number}: {title} ==========")

    def line(self, message=""):
        print(message, flush=True)
        self.blocks[next(reversed(self.blocks))].append(message)

    def save(self, output):
        def render(steps):
            return "\n\n".join("\n".join(self.blocks[step]).rstrip() for step in steps) + "\n"

        (output / "terminal_output.txt").write_text(render(range(9)), encoding="utf-8")
        sections = output / "terminal_sections"
        sections.mkdir(exist_ok=True)
        for filename, steps in FORM_SECTIONS:
            (sections / filename).write_text(render(steps), encoding="utf-8")


def table(report, headers, rows):
    data = [list(headers)] + [[str(cell) for cell in row] for row in rows]
    widths = [max(map(len, column)) for column in zip(*data)]
    for row in data:
        report.line(" | ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip())


def normalized(text):
    # Ignore punctuation and formatting differences in the authored scoring phrases.
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold().replace(",", "")))


def contains(text, phrase):
    return f" {normalized(phrase)} " in f" {normalized(text)} "


def evaluate(gold, search, hybrid, threshold, selector):
    rows = []
    for item in gold:
        started = perf_counter()
        hits, confidence = search.retrieve(item["question"], hybrid)
        answer = answer_question(item["question"], hits, confidence, threshold, selector)
        row = {
            "id": item["id"], "question": item["question"],
            "reference_answer": item["reference_answer"], "reference_page": item["page"],
            "answer": answer.display, "answer_chunk": answer.source.id if answer.source else "",
            "retrieved_ids": ", ".join(hit.chunk.id for hit in hits),
            "refused": answer.source is None, "confidence": confidence,
            "seconds": perf_counter() - started,
            "hit_at_3": None, "rr": None, "correctness": None, "faithfulness": None,
        }
        if item["page"]:
            rank = next((
                index for index, hit in enumerate(hits, 1)
                if hit.chunk.page == int(item["page"]) and contains(hit.chunk.text, item["evidence"])
            ), None)
            facts = item["required_facts"].split("|")
            row.update(
                hit_at_3=int(rank is not None),
                rr=1 / rank if rank else 0.0,
                correctness=mean(contains(answer.text, fact) for fact in facts) if answer.source else 0.0,
                faithfulness=float(any(
                    hit.chunk.page == answer.source.page and answer.text in hit.chunk.text
                    for hit in hits
                )) if answer.source else None,
            )
        rows.append(row)
    return rows


def display_metrics(report, runs):
    summary = []
    wrong_refusals = []
    timings = []

    def decimal(value):
        return "-" if value is None else f"{value:.2f}"

    for name, rows in runs:
        report.line(f"Pipeline: {name}")
        table(report, ("ID", "Hit@3", "RR", "Correctness", "Faithfulness", "Refused"), (
            (row["id"], row["hit_at_3"] if row["hit_at_3"] is not None else "-",
             decimal(row["rr"]), decimal(row["correctness"]), decimal(row["faithfulness"]),
             "yes" if row["refused"] else "no") for row in rows
        ))
        report.line()
        in_scope = [row for row in rows if row["reference_page"]]
        out_scope = [row for row in rows if not row["reference_page"]]
        refusals = sum(row["refused"] for row in out_scope)
        metrics = []
        for key in ("hit_at_3", "rr", "correctness", "faithfulness"):
            values = [row[key] for row in in_scope if row[key] is not None]
            metrics.append(decimal(mean(values) if values else None))
        refusal_rate = f"{refusals / len(out_scope):.2f} ({refusals} of {len(out_scope)})" if out_scope else "-"
        summary.append((name, *metrics, refusal_rate))
        wrong_refusals.append(sum(row["refused"] for row in in_scope))
        timings.append(mean(row["seconds"] for row in rows))

    report.line("---------- SUMMARY ----------")
    table(report, ("Pipeline", "Hit@3", "MRR", "Correctness", "Faithfulness", "Refusal rate"), summary)
    report.line(f"Wrongly refused in-scope questions: Naive {wrong_refusals[0]} | Required {wrong_refusals[1]}")
    report.line(f"Average time per question: Naive {timings[0]:.2f} s | Required {timings[1]:.2f} s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, default=ROOT / "hostel_handbook_scanned.pdf")
    parser.add_argument("--gold", type=Path, default=ROOT / "golden_test_set.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    parser.add_argument("--student", default="Sample Student (R-000)")
    parser.add_argument("--answer-mode", choices=("llm", "passage"), default="llm")
    local_model = ROOT / ".models" / "qwen2.5-0.5b-instruct"
    parser.add_argument("--llm-model", default=str(local_model) if (local_model / "model.safetensors").is_file() else LLM_MODEL)
    parser.add_argument("--threshold", type=float, default=0.30)
    extra = parser.add_mutually_exclusive_group()
    extra.add_argument("--question", help="add an instructor question to the live demo")
    extra.add_argument("--interactive", action="store_true", help="prompt for one instructor question")
    args = parser.parse_args()
    if not -1 <= args.threshold <= 1:
        parser.error("--threshold must be between -1 and 1")
    started = perf_counter()
    run_date = datetime.now(ZoneInfo("Asia/Kolkata"))
    torch.set_num_threads(2)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    with args.gold.open(newline="", encoding="utf-8") as stream:
        gold = list(csv.DictReader(stream))
    if not gold:
        parser.error("golden test set must contain at least one question")

    report = Report()
    report.step(0, "RUN INFO")
    report.line(f"Student / team : {args.student}")
    report.line(f"Document       : {args.pdf.name}")
    report.line(f"Python version : {version_of_python()}")
    libraries = ("PyMuPDF", "pytesseract", "sentence-transformers", "chromadb", "rank-bm25")
    report.line("Libraries      : " + ", ".join(f"{name.lower()}=={version(name)}" for name in libraries))
    report.line(f"OCR engine     : Tesseract {pytesseract.get_tesseract_version()}")
    model_name = LLM_MODEL if args.llm_model == str(local_model) else args.llm_model
    llm_description = (f"{model_name} (constrained evidence selection)" if args.answer_mode == "llm"
                       else "none (best passage returned as the answer)")
    report.line(f"LLM used       : {llm_description}")
    report.line(f"Run started    : {run_date:%Y-%m-%d %H:%M:%S} IST")
    report.line()

    report.step(1, "LOAD & EXTRACT (IMAGE TO TEXT)")
    pages = extract_pages(args.pdf)
    total = sum(len(page.raw) for page in pages)
    report.line(f"File: {args.pdf.name}")
    report.line(f"Pages loaded: {len(pages)}")
    table(report, ("Page", "Text layer chars", "Images", "OCR chars", "Method"), (
        (page.number, page.text_layer_chars, page.images, len(page.raw), f"OCR (Tesseract, {DPI} dpi)")
        for page in pages
    ))
    report.line(f"Total characters: {total}")
    report.line()

    report.step(2, "CLEAN")
    cleaned, counts = clean_pages(pages)
    report.line(f"Characters before cleaning: {total}")
    report.line(f"Characters after cleaning : {sum(map(len, cleaned.values()))}")
    table(report, ("Method", "Count"), ((method, counts[method]) for method in CLEAN_METHODS))
    report.line("--- Sample BEFORE (page 1, first 300 characters) ---")
    report.line(pages[0].raw[:300])
    report.line("--- Sample AFTER (page 1, first 300 characters) ---")
    report.line(cleaned[1][:300])
    report.line()

    report.step(3, "CHUNK (SEMANTIC)")
    model = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
    chunks = semantic_chunks(cleaned, model)
    lengths = [len(chunk.text) for chunk in chunks]
    report.line("Method: Semantic Chunking (split where similarity between neighbouring sentences drops)")
    report.line(f"Parameters: model=all-MiniLM-L6-v2, similarity_threshold={SIMILARITY_THRESHOLD:g}, "
                f"min_chars={MIN_CHARS}, max_chars={MAX_CHARS}, never across pages")
    report.line(f"Number of chunks: {len(chunks)}")
    report.line(f"Chunk length (characters): min {min(lengths)} | avg {mean(lengths):.0f} | max {max(lengths)}")
    for index, chunk in enumerate(chunks[:2], 1):
        report.line(f"--- Sample chunk {index} ---")
        report.line(f"id: {chunk.id} | metadata: page {chunk.page}")
        report.line(chunk.text)
    report.line()

    report.step(4, "EMBED")
    embed_started = perf_counter()
    vectors = model.encode([chunk.text for chunk in chunks], normalize_embeddings=True, show_progress_bar=False)
    report.line(f"Model: {EMBEDDING_MODEL} (SBERT)")
    report.line(f"Embedding dimension: {vectors.shape[1]}")
    report.line(f"Vectors created: {len(vectors)}")
    report.line(f"Time taken: {perf_counter() - embed_started:.2f} s")
    report.line()

    report.step(5, "VECTOR STORE")
    search = Search(chunks, vectors, model)
    report.line("Store: ChromaDB")
    report.line(f"Collection / index name: {search.collection.name}")
    report.line(f"Vectors stored: {search.collection.count()}")
    report.line("Distance metric: cosine")
    report.line()

    report.step(6, "RETRIEVE (HYBRID SEARCH)")
    hits, _ = search.retrieve(RETRIEVAL_QUESTION, hybrid=True)
    report.line(f"Question: {RETRIEVAL_QUESTION}")
    table(report, ("Rank", "Chunk id", "Page", "Dense rank", "BM25 rank", "RRF score"), (
        (rank, hit.chunk.id, hit.chunk.page, hit.dense_rank or "-", hit.bm25_rank or "-", f"{hit.rrf:.4f}")
        for rank, hit in enumerate(hits, 1)
    ))
    report.line()

    report.step(7, "ANSWERS")
    selector = PassageSelector(args.llm_model) if args.answer_mode == "llm" else None

    def demo_answer(index, question, label=""):
        retrieved, confidence = search.retrieve(question, hybrid=True)
        answer = answer_question(question, retrieved, confidence, args.threshold, selector)
        report.line(f"Q{index}{label}: {question}")
        report.line(f"A{index}: {answer.display}")
        report.line("Sources: " + ", ".join(hit.chunk.id for hit in retrieved))
        refused = "NO" if answer.source else "YES"
        report.line(f"Refused: {refused} (top score {answer.confidence:.2f}, threshold {args.threshold:g})")
        report.line("----------")

    for index, question in enumerate(DEMO_QUESTIONS, 1):
        demo_answer(index, question, " (out of scope)" if index == 3 else "")
    instructor_question = args.question
    if args.interactive:
        try:
            instructor_question = input("Instructor question (Enter to skip): ").strip()
        except EOFError:
            instructor_question = ""
    if instructor_question:
        demo_answer(4, instructor_question, " (instructor)")
    report.line()

    report.step(8, f"EVALUATION (K = {K})")
    runs = [
        (name, evaluate(gold, search, hybrid, args.threshold, selector))
        for name, hybrid in (("Naive RAG", False), ("Required (Hybrid)", True))
    ]
    display_metrics(report, runs)
    result_rows = [{"pipeline": name, **row} for name, rows in runs for row in rows]
    with (output / "results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result_rows[0]))
        writer.writeheader()
        writer.writerows(result_rows)
    report.line("Saved per-question results to results.csv")
    report.line()
    report.line(f"========== RUN COMPLETE: {perf_counter() - started:.1f} s ==========")
    report.save(output)


def version_of_python():
    from platform import python_version
    return python_version()


if __name__ == "__main__":
    main()
