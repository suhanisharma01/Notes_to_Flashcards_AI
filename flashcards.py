import os
import io
import re
import json
from typing import List, Dict, Tuple
import pandas as pd  # for CSV export
from huggingface_hub import InferenceClient



from dotenv import load_dotenv
load_dotenv()

import requests
import streamlit as st
from pptx import Presentation

# ---- Optional PDF dependencies ----
try:
    import fitz  # PyMuPDF
    PYMUPDF_AVAILABLE = True
except Exception:
    PYMUPDF_AVAILABLE = False

try:
    from pypdf import PdfReader
    PYPDF_AVAILABLE = True
except Exception:
    PYPDF_AVAILABLE = False

# Token counting (optional, for token-aware chunking)
try:
    import tiktoken
    TIKTOK_AVAILABLE = True
except Exception:
    TIKTOK_AVAILABLE = False

# ==========================
# Streamlit Setup
# ==========================

st.set_page_config(page_title="PDF/PPTX → Summaries & Notes Extractor", page_icon="🧠", layout="wide")
st.title("🧠 Upload → Extract Notes → Summarize")
st.caption("PDF page text · PowerPoint slide text + speaker notes · HF Inference API summaries (per-section & overall)")

# ==========================
# Extraction Helpers
# ==========================

def extract_pdf_sections(file_bytes: bytes) -> List[Dict]:
    """Return a list of {title, text, meta} for each page of a PDF."""
    sections: List[Dict] = []

    if PYMUPDF_AVAILABLE:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        for i, page in enumerate(doc):
            text = page.get_text("text") or ""
            sections.append({
                "title": f"Page {i+1}",
                "text": text.strip(),
                "meta": {"index": i+1, "type": "pdf"},
            })
    elif PYPDF_AVAILABLE:
        reader = PdfReader(io.BytesIO(file_bytes))
        for i, page in enumerate(reader.pages):
            try:
                text = page.extract_text() or ""
            except Exception:
                text = ""
            sections.append({
                "title": f"Page {i+1}",
                "text": text.strip(),
                "meta": {"index": i+1, "type": "pdf"},
            })
    else:
        raise RuntimeError("No PDF extractor available. Install 'pymupdf' or 'pypdf'.")

    return sections


def _text_from_text_frame(tf) -> str:
    parts = []
    for p in tf.paragraphs:
        runs = [r.text for r in p.runs if r.text]
        parts.append("".join(runs))
    return "\n".join([p for p in parts if p])


def extract_pptx_sections(file_bytes: bytes) -> List[Dict]:
    """Return a list of {title, text, notes, meta} for each slide of a PPTX."""
    prs = Presentation(io.BytesIO(file_bytes))
    sections: List[Dict] = []

    for i, slide in enumerate(prs.slides):
        # Title
        title = None
        try:
            if slide.shapes.title and hasattr(slide.shapes.title, "text"):
                title = (slide.shapes.title.text or "").strip()
        except Exception:
            title = None
        if not title:
            title = f"Slide {i+1}"

        # Body text (all shapes with text frames)
        body_parts: List[str] = []
        for shape in slide.shapes:
            try:
                if hasattr(shape, "has_text_frame") and shape.has_text_frame:
                    body_parts.append(_text_from_text_frame(shape.text_frame))
                elif hasattr(shape, "text") and shape.text:
                    body_parts.append(shape.text)
            except Exception:
                continue
        body_text = "\n".join([p.strip() for p in body_parts if p and p.strip()])

        # Speaker notes
        notes_text = ""
        try:
            if slide.notes_slide and slide.notes_slide.notes_text_frame:
                notes_text = _text_from_text_frame(slide.notes_slide.notes_text_frame).strip()
        except Exception:
            notes_text = ""

        sections.append({
            "title": title,
            "text": body_text,
            "notes": notes_text,
            "meta": {"index": i+1, "type": "pptx"},
        })

    return sections

# ==========================
# Chunking
# ==========================

def chunk_text_by_tokens(text: str, max_tokens: int = 1200, overlap: int = 120) -> List[str]:
    """
    Token-aware chunking with overlap between chunks.
    Falls back to word-based approximation if tiktoken isn't available.
    """
    text = text.strip()
    if not text:
        return []

    if not TIKTOK_AVAILABLE:
        # naive word-based fallback
        words = text.split()
        step = max(1, max_tokens - overlap)
        chunks = []
        for i in range(0, len(words), step):
            sub = words[i:i+max_tokens]
            chunks.append(" ".join(sub))
        return chunks

    enc = tiktoken.get_encoding("cl100k_base")
    toks = enc.encode(text)
    step = max(1, max_tokens - overlap)

    chunks = []
    for i in range(0, len(toks), step):
        sub = toks[i:i+max_tokens]
        chunks.append(enc.decode(sub))
    return chunks

# ==========================
# HF Inference API Summarization
# ==========================

SUMMARY_SYSTEM = (
    "You are a precise note summarizer. Be concise and faithful. "
    "Keep key definitions, lists, formulas, and cause→effect. "
    "Use clear structure and avoid inventing new information."
)

def _get_hf_client() -> InferenceClient:
    """
    Create a Hugging Face InferenceClient using your token.
    This automatically talks to the router for chat completions.
    """
    token = os.getenv("HUGGINGFACEHUB_API_TOKEN") or os.getenv("HF_TOKEN")
    if not token:
        raise RuntimeError(
            "Set HUGGINGFACEHUB_API_TOKEN or HF_TOKEN environment variable with your Hugging Face token."
        )
    # No need to specify base_url; defaults to the router
    return InferenceClient(api_key=token)


def _hf_generate(prompt: str,
                 model_id: str,
                 temperature: float = 0.2,
                 max_new_tokens: int = 512) -> str:
    """
    Call Hugging Face via the official InferenceClient (OpenAI-compatible chat).
    """
    client = _get_hf_client()

    # DEBUG (optional): see which model is actually being used
    print("Summarization using model:", model_id)

    resp = client.chat_completion(
        model=model_id,                  # e.g. "google/gemma-1.1-7b-it"
        messages=[
            {"role": "system", "content": SUMMARY_SYSTEM},
            {"role": "user", "content": prompt},
        ],
        temperature=float(temperature),
        max_tokens=int(max_new_tokens),
        
    )

    # OpenAI-style response object
    return resp.choices[0].message.content.strip()



def summarize_chunk(text: str,
                    model_id: str,
                    style: str = "bullet",
                    max_points: int = 7,
                    temperature: float = 0.2,
                    max_new_tokens: int = 512) -> str:
    """Summarize a single chunk of text via HF Inference API (chat completion style)."""
    style_line = "bulleted list" if style == "bullet" else "short paragraphs"
    user_prompt = f"""
Summarize the following notes.

- Output style: {style_line}
- Max points: {max_points}
- Preserve important terms, definitions, lists and formulas.
- Be concise and do not invent facts.

NOTES:
{text}
"""
    return _hf_generate(
        user_prompt,
        model_id=model_id,
        temperature=temperature,
        max_new_tokens=max_new_tokens,
    )


def summarize_long_text(text: str,
                        model_id: str,
                        style: str = "bullet",
                        max_points: int = 7,
                        temperature: float = 0.2,
                        token_cap: int = 1200,
                        overlap: int = 120,
                        max_new_tokens: int = 512) -> str:
    """
    Chunk long text, summarize each chunk, then summarize the combined summaries.
    """
    text = text.strip()
    if not text:
        return ""

    chunks = chunk_text_by_tokens(text, max_tokens=token_cap, overlap=overlap)
    if not chunks:
        chunks = [text]

    partials: List[str] = []
    for ch in chunks:
        partials.append(
            summarize_chunk(
                ch,
                model_id=model_id,
                style=style,
                max_points=max_points,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
            )
        )

    merged = "\n".join(partials)
    final = summarize_chunk(
        merged,
        model_id=model_id,
        style=style,
        max_points=max_points,
        temperature=temperature,
        max_new_tokens=max_new_tokens,
    )
    return final

#FLASHCARDS
# ==========================
# HF Flashcard Generation
# ==========================

FLASHCARD_SYSTEM = (
    "You are an expert study coach. You create clear, concise flashcards "
    "from notes. Each flashcard is a question and answer pair that focuses "
    "on one specific concept."
)

def _hf_generate_flashcards(prompt: str,
                            model_id: str,
                            temperature: float = 0.3,
                            max_new_tokens: int = 512) -> str:
    """
    Flashcard generation using the same HF InferenceClient,
    but with a different system prompt.
    """
    client = _get_hf_client()

    # DEBUG (optional)
    print("Flashcards using model:", model_id)

    resp = client.chat_completion(
        model=model_id,
        messages=[
            {"role": "system", "content": FLASHCARD_SYSTEM},
            {"role": "user", "content": prompt},
        ],
        temperature=float(temperature),
        max_tokens=int(max_new_tokens),
      
    )

    return resp.choices[0].message.content.strip()



def generate_flashcards_chunk(text: str,
                              model_id: str,
                              n_cards: int = 6,
                              difficulty: str = "medium",
                              temperature: float = 0.3,
                              max_new_tokens: int = 512) -> List[Dict[str, str]]:
    """
    Generate flashcards (Q/A pairs) from a single chunk of text.
    Returns a list of dicts: {"question": ..., "answer": ...}
    """
    if not text.strip():
        return []

    user_prompt = f"""
Create {n_cards} high-quality flashcards from the notes below.

Difficulty: {difficulty}
Rules:
- Each flashcard must have a clear QUESTION and concise ANSWER.
- One concept per question.
- Focus on key definitions, formulas, lists, relationships, or important facts.
- Do NOT reference slide numbers or pages.
- Avoid yes/no questions.
- Output as JSON list of objects with 'question' and 'answer', like:
[
  {{"question": "What is ...?", "answer": "It is ..."}},
  ...
]

NOTES:
{text}
"""

    raw = _hf_generate_flashcards(
        user_prompt,
        model_id=model_id,
        temperature=temperature,
        max_new_tokens=max_new_tokens,
    )

    # Try to parse as JSON first
    try:
        data = json.loads(raw)
        if isinstance(data, list):
            cards = []
            for item in data:
                q = item.get("question") or item.get("q") or ""
                a = item.get("answer") or item.get("a") or ""
                if q.strip() and a.strip():
                    cards.append({"question": q.strip(), "answer": a.strip()})
            if cards:
                return cards
    except Exception:
        pass

    # Fallback: parse lines starting with Q:/A:
    cards = []
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    current_q, current_a = None, None
    for ln in lines:
        lower = ln.lower()
        if lower.startswith("q:"):
            if current_q and current_a:
                cards.append({"question": current_q.strip(), "answer": current_a.strip()})
                current_q, current_a = None, None
            current_q = ln[2:].strip()
        elif lower.startswith("a:"):
            current_a = ln[2:].strip()

    if current_q and current_a:
        cards.append({"question": current_q.strip(), "answer": current_a.strip()})

    return cards


def generate_flashcards_long_text(text: str,
                                  model_id: str,
                                  n_cards_total: int = 10,
                                  difficulty: str = "medium",
                                  temperature: float = 0.3,
                                  token_cap: int = 1200,
                                  overlap: int = 120,
                                  max_new_tokens: int = 512) -> List[Dict[str, str]]:
    """
    Chunk long text, generate some flashcards per chunk, then combine
    and trim to n_cards_total.
    """
    text = text.strip()
    if not text:
        return []

    chunks = chunk_text_by_tokens(text, max_tokens=token_cap, overlap=overlap)
    if not chunks:
        chunks = [text]

    cards: List[Dict[str, str]] = []
    # Distribute cards roughly evenly per chunk
    per_chunk = max(1, n_cards_total // max(1, len(chunks)))
    for ch in chunks:
        new_cards = generate_flashcards_chunk(
            ch,
            model_id=model_id,
            n_cards=per_chunk,
            difficulty=difficulty,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
        )
        cards.extend(new_cards)
        if len(cards) >= n_cards_total:
            break

    # Trim and deduplicate by question
    seen_q = set()
    deduped = []
    for c in cards:
        q = c["question"].strip()
        if q.lower() in seen_q:
            continue
        seen_q.add(q.lower())
        deduped.append(c)
        if len(deduped) >= n_cards_total:
            break

    return deduped


# ==========================
# Sidebar Options
# ==========================

with st.sidebar:
    st.header("Options")

    model_name = st.text_input(
    "HF model id",
    value="mistralai/Mistral-7B-Instruct-v0.2:featherless-ai",
    help="e.g. google/gemma-1.1-7b-it or meta-llama/Meta-Llama-3.1-8B-Instruct",
    )

    temperature = st.slider("Creativity (temperature)", 0.0, 1.0, 0.2, 0.1)
    token_cap = st.slider("Max tokens per chunk", 400, 3000, 1200, 100)
    overlap = st.slider("Token overlap", 0, 400, 120, 10)

    st.markdown("**Summary Style**")
    style = st.selectbox("Style", ["bullet", "paragraph"], index=0)
    max_points = st.slider("Max points", 3, 15, 7)

    st.divider()
    per_section = st.checkbox("Create per-section summaries", value=True)
    overall = st.checkbox("Create overall (merged) summary", value=True)

    st.divider()
    st.markdown("**Flashcards**")
    do_flashcards = st.checkbox("Generate flashcards", value=True)
    flash_difficulty = st.selectbox("Flashcard difficulty", ["easy", "medium", "hard"], index=1)
    n_cards_total = st.slider("Flashcards per file (approx)", 4, 40, 12, 2)

# ==========================
# File Upload + Main Logic
# ==========================

files = st.file_uploader("Upload PDF/PPTX", type=["pdf", "pptx"], accept_multiple_files=True)

if files:
    for f in files:
        data = f.read()
        name = f.name
        ext = name.lower().split(".")[-1]

        st.subheader(f"📄 {name}")

        try:
            if ext == "pdf":
                sections = extract_pdf_sections(data)
            elif ext == "pptx":
                sections = extract_pptx_sections(data)
            else:
                st.error("Unsupported file type: " + ext)
                continue
        except Exception as e:
            st.error(f"Failed to parse {name}: {e}")
            continue

        # Stats
        total_chars = 0
        for s in sections:
            if s.get("meta", {}).get("type") == "pptx":
                total_chars += len(s.get("text", "")) + len(s.get("notes", ""))
            else:
                total_chars += len(s.get("text", ""))
        st.caption(f"Extracted {len(sections)} {'pages' if ext=='pdf' else 'slides'} · {total_chars:,} characters")

        # Show extracted content
        with st.expander("Show extracted content", expanded=False):
            for s in sections:
                st.markdown(f"**{s.get('title','Section')}**")
                if s.get("meta", {}).get("type") == "pptx":
                    body = s.get("text", "").strip()
                    notes = s.get("notes", "").strip()
                    if body:
                        st.markdown("*Slide Content:*")
                        st.code(body)
                    if notes:
                        st.markdown("*Speaker Notes:*")
                        st.code(notes)
                    if not body and not notes:
                        st.write("(no text)")
                else:
                    text_blob = s.get("text", "").strip()
                    st.code(text_blob or "(no text)")

        # Summaries
        per_section_summaries: List[Dict] = []
        if per_section:
            st.markdown("**📝 Per-section summaries**")
            prog = st.progress(0)
            for i, s in enumerate(sections, start=1):
                if s.get("meta", {}).get("type") == "pptx":
                    text_blob = (s.get("text", "") + "\n\n" + s.get("notes", "")).strip()
                else:
                    text_blob = s.get("text", "").strip()

                if not text_blob:
                    per_section_summaries.append({"title": s.get("title", "Section"), "summary": ""})
                    prog.progress(i / len(sections))
                    continue

                try:
                    summary = summarize_long_text(
                        text_blob,
                        model_id=model_name,
                        style=style,
                        max_points=max_points,
                        temperature=temperature,
                        token_cap=token_cap,
                        overlap=overlap,
                    )
                except Exception as e:
                    summary = f"(Summarization error: {e})"

                per_section_summaries.append({"title": s.get("title", "Section"), "summary": summary})
                with st.expander(f"{s.get('title','Section')} — summary"):
                    st.write(summary or "—")
                prog.progress(i / len(sections))

        # Overall merged summary
        overall_summary = ""
        if overall:
            merged_texts = []
            for s in sections:
                if s.get("meta", {}).get("type") == "pptx":
                    merged_texts.append((s.get("text", "") + "\n\n" + s.get("notes", "")).strip())
                else:
                    merged_texts.append(s.get("text", "").strip())
            big = "\n\n".join(t for t in merged_texts if t)
            if big:
                try:
                    overall_summary = summarize_long_text(
                        big,
                        model_id=model_name,
                        style=style,
                        max_points=min(12, max_points + 3),
                        temperature=temperature,
                        token_cap=token_cap,
                        overlap=overlap,
                    )
                except Exception as e:
                    overall_summary = f"(Overall summary error: {e})"
                st.markdown("### 🌍 Overall Summary")
                st.write(overall_summary or "—")

         # 🔹 Flashcards (per file)
        all_flashcards: List[Dict[str, str]] = []
        if do_flashcards:
            st.markdown("**🎴 Flashcards (whole file)**")

            # Merge all text for this file
            merged_for_cards = []
            for s in sections:
                if s.get("meta", {}).get("type") == "pptx":
                    merged_for_cards.append((s.get("text", "") + "\n\n" + s.get("notes", "")).strip())
                else:
                    merged_for_cards.append(s.get("text", "").strip())
            card_text = "\n\n".join(t for t in merged_for_cards if t)

            if card_text:
                try:
                    all_flashcards = generate_flashcards_long_text(
                        card_text,
                        model_id=model_name,
                        n_cards_total=n_cards_total,
                        difficulty=flash_difficulty,
                        temperature=temperature,
                        token_cap=token_cap,
                        overlap=overlap,
                    )
                except Exception as e:
                    st.error(f"Flashcard generation error: {e}")
                    all_flashcards = []

                if all_flashcards:
                    for idx, c in enumerate(all_flashcards, start=1):
                        st.markdown(f"**Q{idx}.** {c['question']}")
                        st.markdown(f"• **A:** {c['answer']}")
                else:
                    st.write("_No flashcards generated._")
            else:
                st.write("_No text available for flashcards._")
        

        # Per-file summary downloads
        bundle = {
            "file": name,
            "per_section": per_section_summaries,
            "overall": overall_summary,
        }
        data_bytes = json.dumps(bundle, ensure_ascii=False, indent=2).encode("utf-8")
        st.download_button(
            label=f"Download summaries for {name} (JSON)",
            data=data_bytes,
            file_name=f"{name}.summaries.json",
            mime="application/json",
        )

else:
    st.info("Upload **.pdf** / **.pptx** files to extract and summarize using Hugging Face Inference API.")

