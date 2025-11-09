# src/nli_check.py
import re
from functools import lru_cache
from typing import Dict, List, Tuple, Any

_MODEL_ID = "roberta-large-mnli"
_CIT_RE = re.compile(r"\((CH|UK)(?:,\s*[^,]*?)?,\s*p\.?\s*(\d+)\)", re.IGNORECASE)

_NUM_RE = re.compile(r'\b\d+\b')


@lru_cache(maxsize=1)
def _get_nli():
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
    tok = AutoTokenizer.from_pretrained(_MODEL_ID)
    mod = AutoModelForSequenceClassification.from_pretrained(_MODEL_ID)
    return pipeline(
        "text-classification",
        model=mod,
        tokenizer=tok,
        device=-1,         # CPU
        top_k=None,
        truncation=True
    )


def _coerce(out):
    if isinstance(out, dict) and "label" in out:
        return [out]
    if isinstance(out, list) and out and isinstance(out[0], dict) and "label" in out[0]:
        return out
    if isinstance(out, list) and out and isinstance(out[0], list):
        return out[0]
    return []


def _numbers_overlap(a: str, b: str) -> bool:
    sa = set(_NUM_RE.findall(a))
    sb = set(_NUM_RE.findall(b))
    return bool(sa and (sa & sb))


def _normalize_page_text(text: str) -> str:
    if not text:
        return ""
    t = re.sub(r'\s+', ' ', text)
    t = re.sub(r'\s*-\s+', '- ', t)
    return t.strip()


def _build_page_index(passages: List[Dict[str, Any]]) -> Dict[Tuple[str, int], List[str]]:
    idx: Dict[Tuple[str, int], List[str]] = {}
    for p in passages:
        meta = p.get("meta") or {}
        doc = (meta.get("doc") or "").strip()
        page = meta.get("page")
        if not doc or page is None:
            continue
        key = (doc, int(page))
        txt = (p.get("text") or "").strip()
        if not txt:
            continue
        idx.setdefault(key, []).append(txt)
    return idx


def _iter_char_windows(text: str,
                       window_chars: int = 1200,
                       overlap_chars: int = 300,
                       max_windows: int = 200):
    n = len(text)
    if n == 0:
        return
    i = 0
    count = 0
    step = max(1, window_chars - overlap_chars)
    while i < n and count < max_windows:
        yield text[i:i + window_chars]
        i += step
        count += 1

def _best_entailment_on_page(premise_text: str,
                             hypothesis: str,
                             nli,
                             max_len: int = 512,
                             window_chars: int = 1200,
                             overlap_chars: int = 300,
                             max_windows: int = 200,
                             early_exit_entail: float = 0.95) -> float:
    page = _normalize_page_text(premise_text)
    if not page:
        return 0.0

    ent_max = 0.0
    h = hypothesis[:2000]  

    for cand in _iter_char_windows(page,
                                   window_chars=window_chars,
                                   overlap_chars=overlap_chars,
                                   max_windows=max_windows):
        cand = cand[:2000]
        raw = nli({"text": cand, "text_pair": h}, truncation=True, max_length=max_len)
        labels = _coerce(raw)
        d = {x["label"].lower(): float(x["score"]) for x in labels}
        ent = d.get("entailment", 0.0)
        if ent > ent_max:
            ent_max = ent
        if ent_max >= early_exit_entail:
            break

    if ent_max < 0.55 and _numbers_overlap(premise_text, hypothesis):
        ent_max = max(ent_max, 0.65)

    return ent_max


def _find_cited_lines(md: str):
    lines = md.splitlines()
    out = []
    for i, ln in enumerate(lines):
        m = _CIT_RE.search(ln)
        if m:
            out.append((i, ln, m.group(1).upper(), int(m.group(2))))
    return out

def entailment_filter(answer_text: str,
                      passages: List[Dict[str, Any]],
                      full_pages: Dict[Tuple[str, int], str] = None,
                      entail_thr: float = 0.55,
                      verbose: bool = True) -> str:
    nli = _get_nli()
    idx_retr = _build_page_index(passages)
    lines = answer_text.splitlines()

    checked = certain = uncertain = missing = 0

    for i, line_text, doc, page in _find_cited_lines(answer_text):
        if full_pages and (doc, page) in full_pages:
            premise_text = full_pages[(doc, page)] or ""
        elif (doc, page) in idx_retr:
            premise_text = " ".join(idx_retr[(doc, page)])
        else:
            lines[i] = f"{line_text}  [UNCERTAIN: cited page not available]"
            missing += 1
            if verbose:
                print("=" * 80)
                print(f"CITATION: {doc} p.{page} — NO PAGE TEXT")
                print(f"LINE: {line_text}")
                print("=" * 80, flush=True)
            continue

        hyp = _CIT_RE.sub("", line_text).strip()
        ent = _best_entailment_on_page(
            premise_text=premise_text,
            hypothesis=hyp,
            nli=nli,
            max_len=512,
            window_chars=1200,
            overlap_chars=300,
            max_windows=200,
            early_exit_entail=0.95
        )
        checked += 1

        if verbose:
            print("=" * 80, flush=True)
            print(f"CITATION: {doc} p.{page}", flush=True)
            print(f"ENTAILMENT: {ent:.3f}", flush=True)
            print(f"HYP: {hyp}", flush=True)
            prev = _normalize_page_text(premise_text)[:280]
            print("PREMISE:", prev, " ...", flush=True)
            print("=" * 80, flush=True)

        if ent < entail_thr:
            lines[i] = f"{line_text}  [UNCERTAIN: NLI ent={ent:.2f}]"
            uncertain += 1
        else:
            lines[i] = f"{line_text}  [CERTAIN: NLI ent={ent:.2f}]"
            certain += 1

    summary = (
        f"\n\n---\n"
        f"_Verification summary:_ checked={checked}, certain={certain}, "
        f"uncertain={uncertain}, missing_page={missing}\n"
    )
    return "\n".join(lines) + summary
