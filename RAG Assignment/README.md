# RAG Assignment

This project answers questions about a fictional hostel handbook stored as a three-page, image-only PDF. It uses Tesseract OCR, text cleanup, semantic chunking with all-MiniLM-L6-v2, ChromaDB cosine search, and BM25 merged with Reciprocal Rank Fusion. Answers use up to three retrieved passages and cite the handbook page.

## Setup

Install Python 3.11 and Tesseract with English language data. On macOS, use `brew install tesseract`. On Debian or Ubuntu, use `sudo apt install tesseract-ocr`.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py
```

The first run downloads the public embedding model and Qwen2.5-0.5B-Instruct. Qwen selects a supporting excerpt from the retrieved context or signals a refusal. The response quotes the selected excerpt and cites its page. A cosine similarity threshold of 0.30 also gates low-confidence queries. The models run locally and require no API key.

To reproduce the included passage-only run or ask an instructor question during a demo:

```bash
python run.py --answer-mode passage
python run.py --interactive --student "Your Name (Roll Number)"
```

The PDF is included. To regenerate it, run `python make_handbook.py`.

## Evaluation and submission output

Both pipelines use the same document, chunks, embedding model, and answer mode. The baseline retrieves the top three dense hits. The required pipeline fuses dense and BM25 ranks and returns the top three.

- [Golden test set](golden_test_set.csv) contains six in-scope questions and two out-of-scope questions with reference answers. Evidence phrases identify the relevant chunks.
- [Results](results.csv) records both pipelines' rankings, answers, and metrics per question. Correctness is the fraction of required reference facts present. Faithfulness checks whether the answer is a verbatim excerpt from a retrieved chunk. Refusal rate uses the two out-of-scope questions.
- [Full terminal output](terminal_output.txt) contains Steps 0–8. The included results and terminal files were captured in passage-only mode. A new run overwrites these files in the project folder. Use `--output-dir` to keep runs separate.

| Form field | Copy-ready output |
| --- | --- |
| Steps 0–2 | [Run info, extraction, and cleaning](terminal_sections/steps_0_to_2.txt) |
| Steps 3–5 | [Chunking, embeddings, and vector store](terminal_sections/steps_3_to_5.txt) |
| Steps 6–7 | [Retrieval and answers](terminal_sections/steps_6_and_7.txt) |
| Step 8 | [Evaluation and RUN COMPLETE](terminal_sections/step_8_run_complete.txt) |
