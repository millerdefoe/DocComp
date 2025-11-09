import argparse, os
from src.ingest import load_pdf, chunk_text, save_jsonl
from src.retrieve import read_jsonl, retrieve
from src.answer import build_prompt, call_ollama, call_hf_local, render_citations_block


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ch", required=True)
    ap.add_argument("--uk", required=True)
    ap.add_argument("--out", default="artifacts/comparison.md")
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--k2", type=int, default=6)
    ap.add_argument("--llm", choices=["ollama","hf"], default="ollama")
    ap.add_argument("--model", default="mistral:7b-instruct")
    ap.add_argument("--temperature", type=float, default=0.1)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--top_k", type=int, default=20)
    ap.add_argument("--lang", default="en")
    ap.add_argument("--nli", default="false")
    args = ap.parse_args()

    os.makedirs("artifacts", exist_ok=True)
    print("Parsing PDFs...")
    ch_pages = load_pdf(args.ch)
    uk_pages = load_pdf(args.uk)
    full_pages = {}
    full_pages.update(build_full_page_map(ch_pages, "CH"))
    full_pages.update(build_full_page_map(uk_pages, "UK"))
    print("Chunking text...")
    print("Chunking CH...")
    ch_chunks = chunk_text(ch_pages, "CH")
    print("Chunking UK...")
    uk_chunks = chunk_text(uk_pages, "UK")
    all_chunks = ch_chunks + uk_chunks

    query = "Differences between Switzerland's dormant-assets act and the UK's dormant-assets act, with key categories and citations."
    print("Retrieving relevant sections...")
    passages = retrieve(query, all_chunks, k=args.k, k2=args.k2)

    system, user = build_prompt(passages)

    print("Generating comparison via", args.model, "...")
    if args.llm == "ollama":
        answer = call_ollama(args.model, system, user, args.temperature, args.top_p, args.top_k)
    else:
        answer = call_hf_local(args.model, system, user, args.temperature, args.top_p, args.top_k)

    if str(args.nli).lower() in ("1","true","yes","y"):
        print("Running NLI verification...", flush=True)
        from src.nli_check import entailment_filter
        answer = entailment_filter(answer, passages, full_pages=full_pages, entail_thr=0.55, verbose=True)

    sources = "\n\n**Sources**\n" + render_citations_block(passages) + "\n"
    final_md = answer.strip() + sources

    with open(args.out, "w", encoding="utf-8") as f:
        f.write(final_md)
    print(f"Wrote {args.out}")

def build_full_page_map(pages, tag):
    return {(tag, i+1): (pages[i] or "") for i in range(len(pages))}


if __name__ == "__main__":
    main()
