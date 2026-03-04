import asyncio
import os
import re
import unicodedata
from typing import List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from chat_chain import make_chat_chain
from kb_loader import load_kb_docs
from retriever import build_or_load_index, format_docs, load_index_if_fresh
from summarizer_chain import make_summarizer_chain
from translation import translate_texts

load_dotenv()

INDEX_DIR = os.getenv("FAISS_INDEX_DIR", "faiss_index")
KB_GLOB = os.getenv("KB_GLOB", "sample_kb/*")
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))
TOP_K = int(os.getenv("TOP_K", "8"))
ENABLE_RAG_INDEX = os.getenv("ENABLE_RAG_INDEX", "1") == "1"
ALLOW_MOCK_FALLBACK = os.getenv("ALLOW_MOCK_FALLBACK", "1") == "1"

app = FastAPI(title="Medical Summarizer API", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

KB_DOCS = []
VS = None
RETRIEVER = None
READY_EVENT = asyncio.Event()
READY_META = {"status": "initializing"}
LAST_REPORT_TEXT: Optional[str] = None

# Precompile regexes used by normalize_report_text for performance and clarity
_RE_LETTER_DIGIT = re.compile(r"(?<=[A-Za-z])(?=\d)")
_RE_DIGIT_LETTER = re.compile(r"(?<=\d)(?=[A-Za-zµ%/])")
_RE_PRE_CMP = re.compile(r"(?<=[A-Za-z0-9%/µ])(?=[<>≤≥])")
_RE_CMP_DIGIT = re.compile(r"([<>≤≥])(?=[0-9])")
_RE_SPACE_AROUND_CMP = re.compile(r"\s*([<>≤≥])\s*")
_RE_COLLAPSE_WS = re.compile(r"[ \t\f\v]+")


class SummarizeReq(BaseModel):
    report: str
    use_kb: bool = True


class ChatReq(BaseModel):
    question: str
    report: Optional[str] = None
    use_kb: bool = True


class TranslateItem(BaseModel):
    id: str
    text: str


class TranslateReq(BaseModel):
    items: List[TranslateItem]
    target_lang: str
    source_lang: str = "en"


def normalize_report_text(text: str) -> str:
    if not text:
        return text
    # Normalize compatibility characters (e.g. ligatures, fullwidth forms)
    text = unicodedata.normalize("NFKC", text)
    # Replace common non-breaking / thin spaces with normal space
    text = text.replace("\u00A0", " ").replace("\u2009", " ")
    # Remove control characters except newline and tab
    text = "".join(ch for ch in text if ord(ch) >= 0x20 or ch in "\n\t")

    # Insert spaces between letters and digits, digits and letters/units
    text = _RE_LETTER_DIGIT.sub(" ", text)
    text = _RE_DIGIT_LETTER.sub(" ", text)
    # Ensure spacing around comparison operators and before numeric values
    text = _RE_PRE_CMP.sub(" ", text)
    text = _RE_CMP_DIGIT.sub(r"\1 ", text)
    text = _RE_SPACE_AROUND_CMP.sub(r" \1 ", text)
    # Collapse repeated whitespace
    text = _RE_COLLAPSE_WS.sub(" ", text)
    return text.strip()


async def _async_build_index():
    global KB_DOCS, VS, RETRIEVER, READY_META
    try:
        if not ENABLE_RAG_INDEX:
            READY_META = {"ok": True, "status": "disabled", "reason": "ENABLE_RAG_INDEX=0"}
            return

        # Try to load an existing on-disk index first (avoids reading KB files)
        VS, RETRIEVER, meta = load_index_if_fresh(
            KB_GLOB, index_dir=INDEX_DIR, model_name=EMBED_MODEL, k=TOP_K
        )

        # If no fresh index is available, load KB docs and build the index
        if not VS:
            KB_DOCS = load_kb_docs(KB_GLOB)
            VS, RETRIEVER, meta = build_or_load_index(
                KB_DOCS,
                kb_glob=KB_GLOB,
                index_dir=INDEX_DIR,
                chunk_size=CHUNK_SIZE,
                chunk_overlap=CHUNK_OVERLAP,
                model_name=EMBED_MODEL,
                k=TOP_K,
            )
        READY_META = {"ok": True, "kb_docs": len(KB_DOCS), **meta}
    except Exception as exc:
        # Keep app available even if indexing fails.
        READY_META = {"ok": False, "status": "index_error", "error": str(exc)}
    finally:
        READY_EVENT.set()


@app.on_event("startup")
async def on_startup():
    asyncio.create_task(_async_build_index())


@app.get("/health")
async def health():
    return {"ready": READY_EVENT.is_set(), "meta": READY_META}


@app.post("/summarize")
async def summarize(req: SummarizeReq):
    global LAST_REPORT_TEXT
    report = normalize_report_text(req.report)
    if not report:
        raise HTTPException(status_code=400, detail="report cannot be empty")

    LAST_REPORT_TEXT = report

    if not READY_EVENT.is_set() and req.use_kb:
        return {
            "text": "KB index is still building. Retry shortly or disable KB for now.",
            "risks": None,
            "risk_notes": None,
            "ready": False,
            "meta": READY_META,
        }

    chain = make_summarizer_chain(
        retriever=RETRIEVER if (req.use_kb and RETRIEVER) else None,
        format_docs_fn=format_docs,
    )

    try:
        output = chain.invoke({"report": report})
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return {
        "text": output,
        "risks": None,
        "risk_notes": None,
        "ready": True,
        "meta": READY_META,
    }


@app.post("/chat")
async def chat(req: ChatReq):
    report = normalize_report_text(req.report or LAST_REPORT_TEXT or "")
    question = (req.question or "").strip()

    if not question:
        raise HTTPException(status_code=400, detail="question cannot be empty")
    if not report:
        return {
            "text": (
                "No patient report is available. Paste a report and summarize first, "
                "or include report text directly in this request."
            ),
            "ready": False,
        }

    chain = make_chat_chain(
        retriever=RETRIEVER if (req.use_kb and RETRIEVER) else None,
        format_docs_fn=format_docs,
    )
    try:
        answer = chain.invoke({"question": question, "report": report})
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return {"text": answer, "ready": True, "meta": READY_META}


@app.post("/translate")
async def translate(req: TranslateReq):
    if not req.items:
        return {"translations": [], "error": "No items provided."}

    texts = [item.text for item in req.items]
    try:
        translated = translate_texts(
            texts,
            source_lang=req.source_lang,
            target_lang=req.target_lang,
        )
        results = []
        for item, out_text in zip(req.items, translated):
            results.append(
                {
                    "id": item.id,
                    "original": item.text,
                    "translated": out_text,
                }
            )
        return {
            "translations": results,
            "source_lang": req.source_lang,
            "target_lang": req.target_lang,
        }
    except Exception as exc:
        if not ALLOW_MOCK_FALLBACK:
            return {"translations": [], "error": str(exc)}
        # Soft fallback keeps UX functional if model stack is unavailable.
        passthrough = []
        for item in req.items:
            passthrough.append(
                {
                    "id": item.id,
                    "original": item.text,
                    "translated": item.text,
                }
            )
        return {
            "translations": passthrough,
            "source_lang": req.source_lang,
            "target_lang": req.target_lang,
            "error": f"Translation model unavailable: {exc}",
        }
