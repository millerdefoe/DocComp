import requests, json, os
from typing import List, Dict, Any
from .utils import format_citation, detect_section

SYSTEM_PROMPT_F = "prompts/system.txt"
USER_TEMPLATE_F = "prompts/user_template.txt"

def _read(p):
    with open(p, "r", encoding="utf-8") as f:
        return f.read()

def build_prompt(passages: List[Dict[str, Any]]):
    sys_prompt = _read(SYSTEM_PROMPT_F)
    user_template = _read(USER_TEMPLATE_F)

    ctx_lines = []
    for p in passages:
        meta = p["meta"].copy()
        meta["section"] = detect_section(p["text"][:300])
        p["meta"] = meta
        ctx_lines.append(f"<<Doc={meta.get('doc')}; p. {meta.get('page')}>> {p['text'].strip()}")

    context = "[CONTEXT START]\n" + "\n".join(ctx_lines) + "\n[CONTEXT END]"
    user = context + "\n\n" + user_template
    return sys_prompt, user

def call_ollama(model: str, system: str, user: str,
                temperature=0.1, top_p=0.9, top_k=20) -> str:
    url = "http://localhost:11434/api/chat"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user}
        ],
        "options": {"temperature": temperature, "top_p": top_p, "top_k": top_k},
        "stream": False
    }
    r = requests.post(url, json=payload, timeout=600)
    r.raise_for_status()
    data = r.json()
    return data.get("message", {}).get("content", "")

def call_hf_local(model_id: str, system: str, user: str,
                  temperature=0.1, top_p=0.9, top_k=20) -> str:
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
    tok = AutoTokenizer.from_pretrained(model_id)
    m = AutoModelForCausalLM.from_pretrained(model_id)
    pipe = pipeline("text-generation", model=m, tokenizer=tok)
    prompt = f"[SYSTEM]\n{system}\n[USER]\n{user}\n[ASSISTANT]\n"
    out = pipe(prompt, max_new_tokens=800, do_sample=True,
               temperature=temperature, top_p=top_p)[0]["generated_text"]
    return out.split("[ASSISTANT]\n")[-1]

def render_citations_block(passages: List[Dict[str, Any]]) -> str:
    # collect unique pages per doc
    pages_by_doc = {}
    for p in passages:
        d = p["meta"]["doc"]
        pages_by_doc.setdefault(d, set()).add(p["meta"]["page"])
    lines = []
    for d, pages in pages_by_doc.items():
        pages_str = ", ".join(str(x) for x in sorted(pages))
        title = "Switzerland (CH.pdf)" if d=="CH" else "United Kingdom (UK.pdf)" if d=="UK" else d
        lines.append(f"- **{title}** — cited pages: {pages_str}")
    return "\n".join(lines)
