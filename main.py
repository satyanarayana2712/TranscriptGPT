
import os
import re
import time
import shutil
from pathlib import Path
from functools import lru_cache
from urllib.parse import urlparse, parse_qs

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
import logging

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

# YouTube transcript extractor
from youtube_transcript_api import (
    YouTubeTranscriptApi,
    TranscriptsDisabled,
    NoTranscriptFound,
    VideoUnavailable,
)

# LangChain components
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_google_genai.chat_models import GoogleRateLimitError

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough


# --------------------------------------------------
# 1. PROJECT CONFIGURATION & OPTIMIZED PARAMETERS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data"
TRANSCRIPTS_PATH = DATA_PATH / "transcripts"
VECTORSTORE_DIR = BASE_DIR / "vectorstore"
DB_FAISS_PATH = VECTORSTORE_DIR / "db_faiss"

EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-001")

# Token-optimized parameters to conserve free API limits:
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 80

# Lean retrieval: 5 chunks for standard QA, max 7 for broad summaries
RETRIEVER_K = 5
RETRIEVER_FETCH_K = 15
MMR_LAMBDA = 0.7

# Moderate output limit to conserve token generation quota
MAX_OUTPUT_TOKENS = 1500
TEMPERATURE = 0.2

# Load environment variables from the project root .env file
load_dotenv(BASE_DIR / ".env")

# Use Google's Lite model (higher rate limit, faster, fewer quota restrictions)
PRIMARY_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite-preview")
FALLBACK_GEMINI_MODELS = [
    "gemini-3-flash-preview",
    "gemini-3.5-flash-lite",
]

GEMINI_MODEL = PRIMARY_GEMINI_MODEL


# --------------------------------------------------
# 2. FASTAPI APPLICATION & GLOBAL STATE
# --------------------------------------------------

app = FastAPI(
    title="YouTube Transcript RAG Q&A Assistant",
    description="Extract YouTube transcripts, index into FAISS with Gemini embeddings, and ask timestamped Q&A.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class LoadVideoRequest(BaseModel):
    url: str = ""


class AskRequest(BaseModel):
    query: str = ""
    url: str = ""

ACTIVE_STATE = {
    "video_id": None,
    "url": None,
    "db": None,
    "chain": None,
    "snippets_count": 0,
    "chunks_count": 0,
    "preview": "",
}

# In-memory query response cache (0 API tokens consumed for repeated questions)
QUERY_CACHE = {}


# --------------------------------------------------
# 3. CONCISE & TOKEN-EFFICIENT RAG PROMPT
# --------------------------------------------------

CUSTOM_PROMPT_TEMPLATE = """You are an AI teaching assistant answering questions using the YouTube video transcript excerpts below.

Guidelines:
1. Provide a direct, well-structured answer using bullet points and bold key terms.
2. Cite relevant timestamps (e.g. [MM:SS]) next to key points.
3. Be concise and factual based strictly on the transcript context.

Context:
{context}

Question:
{question}

Answer:"""


def set_custom_prompt():
    """Create the token-efficient prompt template for the RAG pipeline."""
    return PromptTemplate(
        template=CUSTOM_PROMPT_TEMPLATE,
        input_variables=["context", "question"],
    )


# --------------------------------------------------
# 4. LOAD GOOGLE GEMINI EMBEDDING MODEL (LIGHTWEIGHT FOR CLOUD)
# --------------------------------------------------

@lru_cache(maxsize=1)
def get_embedder():
    """Load the Google Gemini embedding model (no local PyTorch/GPU required)."""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError(
            "GOOGLE_API_KEY is missing. "
            "Add your Gemini API key to .env or your host environment variables."
        )
    print(f"[Embeddings] Using Google Gemini embeddings ({EMBEDDING_MODEL})...")
    return GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=api_key,
    )


# --------------------------------------------------
# 5. CONNECT TO GEMINI API WITH HIGH TOKEN LIMIT
# --------------------------------------------------

@lru_cache(maxsize=1)
def load_llm():
    """
    Connect to Google Gemini API with automatic retries and fallback models
    to handle 503 UNAVAILABLE (high demand) and 429 quota spikes gracefully.
    """
    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise ValueError(
            "GOOGLE_API_KEY is missing. "
            "Add your Gemini API key to the .env file."
        )

    print(f"[Gemini] Connecting to Google Gemini API (primary: {PRIMARY_GEMINI_MODEL})...")

    primary = ChatGoogleGenerativeAI(
        model=PRIMARY_GEMINI_MODEL,
        google_api_key=api_key,
        temperature=TEMPERATURE,
        max_output_tokens=MAX_OUTPUT_TOKENS,
        max_retries=1,
    )

    fallbacks = []
    for m in FALLBACK_GEMINI_MODELS:
        if m != PRIMARY_GEMINI_MODEL:
            fallbacks.append(
                ChatGoogleGenerativeAI(
                    model=m,
                    google_api_key=api_key,
                    temperature=TEMPERATURE,
                    max_output_tokens=MAX_OUTPUT_TOKENS,
                    max_retries=1,
                )
            )

    return primary.with_fallbacks(fallbacks)


# --------------------------------------------------
# 6. YOUTUBE TRANSCRIPT EXTRACTION
# --------------------------------------------------

def extract_video_id(url_or_id: str) -> str:
    """Extract the 11-character YouTube video ID."""
    if not url_or_id:
        return None

    cleaned = url_or_id.strip()

    if re.fullmatch(r"[0-9A-Za-z_-]{11}", cleaned):
        return cleaned

    patterns = [
        r"(?:v=|\/vi\/|youtu\.be\/|\/v\/|\/embed\/|\/shorts\/)([0-9A-Za-z_-]{11})",
        r"(?:watch\?.*v=)([0-9A-Za-z_-]{11})",
    ]
    for pattern in patterns:
        match = re.search(pattern, cleaned)
        if match:
            return match.group(1)

    try:
        parsed = urlparse(cleaned)
        if parsed.hostname in ("www.youtube.com", "youtube.com", "m.youtube.com"):
            if parsed.path == "/watch":
                qs = parse_qs(parsed.query)
                if "v" in qs:
                    return qs["v"][0]
            elif any(parsed.path.startswith(p) for p in ("/embed/", "/v/", "/shorts/")):
                parts = parsed.path.split("/")
                if len(parts) >= 3 and len(parts[2]) == 11:
                    return parts[2]
        elif parsed.hostname == "youtu.be":
            return parsed.path.lstrip("/")
    except Exception:
        pass

    return None


def format_seconds_to_timestamp(seconds: float) -> str:
    """Convert float seconds to [MM:SS] or [HH:MM:SS]."""
    total_seconds = int(seconds)
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def fetch_transcript_via_gemini(video_id: str) -> str:
    """
    Fallback when YouTube blocks cloud/datacenter IPs: pass the public YouTube URL
    directly to Google's Gemini API (Interactions API) to generate a timestamped transcript.
    """
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY is missing for Gemini YouTube URL fallback.")

    from google import genai

    video_url = f"https://www.youtube.com/watch?v={video_id}"
    prompt = (
        "Generate a complete, accurate transcript of the spoken content in this YouTube video. "
        "Format each segment on its own line starting with a timestamp like [MM:SS] "
        "(or [HH:MM:SS] if longer than one hour). "
        "Return ONLY the timestamped transcript lines with no intro, outro, or markdown code fences."
    )

    preferred = os.getenv("GEMINI_VIDEO_MODEL", "gemini-4-hydrogen").strip()
    candidates = [preferred]
    for m in ("gemini-4-hydrogen", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"):
        if m and m not in candidates:
            candidates.append(m)

    client = genai.Client(
        api_key=api_key,
        http_options={
            "timeout": 120_000,
            "retry_options": {"attempts": 1},
        },
    )

    last_err = None
    for model_name in candidates:
        try:
            print(f"[Transcript] Trying Gemini YouTube URL fallback (model={model_name}) for {video_id}...")
            interaction = client.interactions.create(
                model=model_name,
                input=[
                    {"type": "text", "text": prompt},
                    {"type": "video", "uri": video_url},
                ],
                store=False,
                timeout=120.0,
            )
            text = (interaction.output_text or "").strip()
            text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
            text = re.sub(r"\n?```$", "", text).strip()
            if text:
                print(f"[Transcript] Extracted transcript via Gemini ({model_name}) for {video_id}.")
                return text
        except Exception as exc:
            last_err = exc
            print(f"[Transcript Warning] Gemini video model '{model_name}' failed: {exc}")

    raise ValueError(f"Gemini YouTube URL fallback failed: {last_err}")


def fetch_youtube_transcript(video_id: str) -> tuple[str, list[dict]]:
    """
    Extract transcript for a YouTube video using YouTubeTranscriptApi.
    Falls back to Gemini API native YouTube URL understanding when cloud IPs are blocked.
    Formats lines with [MM:SS] timestamps and returns (full_text, snippets).
    """
    TRANSCRIPTS_PATH.mkdir(parents=True, exist_ok=True)
    cache_file = TRANSCRIPTS_PATH / f"{video_id}.txt"

    if cache_file.exists():
        print(f"[Transcript] Loading cached transcript for video: {video_id}")
        cached_text = cache_file.read_text(encoding="utf-8")
        return cached_text, []

    print(f"[Transcript] Fetching transcript from YouTube for video ID: {video_id}")

    gemini_fallback_text = None
    try:
        ytt_api = YouTubeTranscriptApi()
        transcript_list = ytt_api.list(video_id)

        transcript = None
        try:
            transcript = transcript_list.find_transcript(["en", "en-US", "en-GB"])
        except Exception:
            pass

        if not transcript:
            try:
                transcript = transcript_list.find_generated_transcript(["en", "en-US"])
            except Exception:
                pass

        if not transcript:
            for t in transcript_list:
                transcript = t
                break

        if not transcript:
            raise ValueError(f"No transcripts available for YouTube video '{video_id}'.")

        data = transcript.fetch()

    except TranscriptsDisabled:
        raise ValueError(
            f"Transcripts/subtitles are disabled for this YouTube video (ID: {video_id})."
        )
    except NoTranscriptFound:
        raise ValueError(
            f"No transcript found for YouTube video (ID: {video_id})."
        )
    except VideoUnavailable:
        raise ValueError(
            f"The YouTube video (ID: {video_id}) is unavailable, private, or invalid."
        )
    except Exception as exc:
        err_lower = str(exc).lower()
        is_ip_block = (
            type(exc).__name__ in ("RequestBlocked", "IpBlocked")
            or "blocking requests from your ip" in err_lower
            or "cloud provider" in err_lower
        )
        if is_ip_block:
            try:
                gemini_fallback_text = fetch_transcript_via_gemini(video_id)
            except Exception as gemini_exc:
                cached_ids = sorted(p.stem for p in TRANSCRIPTS_PATH.glob("*.txt"))
                hint = (
                    " Try one of the pre-cached demo videos instead: "
                    + ", ".join(f"https://www.youtube.com/watch?v={vid}" for vid in cached_ids)
                    if cached_ids
                    else ""
                )
                raise ValueError(
                    "YouTube blocked direct transcript access from this cloud server's IP, "
                    f"and the Gemini fallback also failed ({gemini_exc}).{hint}"
                )
        else:
            raise ValueError(
                f"Failed to extract transcript for video '{video_id}': {exc}"
            )

    if gemini_fallback_text is not None:
        full_transcript = gemini_fallback_text
        snippets = []
    else:
        lines = []
        snippets = []

        for item in data:
            start = getattr(item, "start", 0)
            text = getattr(item, "text", "")
            duration = getattr(item, "duration", 0)

            if not text and isinstance(item, dict):
                start = item.get("start", 0)
                text = item.get("text", "")
                duration = item.get("duration", 0)

            text = text.replace("\n", " ").strip()
            if not text:
                continue

            ts_str = format_seconds_to_timestamp(start)
            lines.append(f"[{ts_str}] {text}")
            snippets.append({
                "timestamp": ts_str,
                "seconds": start,
                "text": text,
                "duration": duration,
            })

        full_transcript = "\n".join(lines)

    if not full_transcript.strip():
        raise ValueError(
            f"Extracted transcript for video '{video_id}' is empty."
        )

    try:
        cache_file.write_text(full_transcript, encoding="utf-8")
        print(f"[Transcript] Cached transcript saved to: {cache_file}")
    except Exception as exc:
        print(f"[Transcript Warning] Could not cache transcript: {exc}")

    return full_transcript, snippets


# --------------------------------------------------
# 7. CREATE FAISS VECTOR DATABASE FOR VIDEO
# --------------------------------------------------

def create_vector_db_for_video(video_id: str, transcript_text: str = None):
    """
    Split the YouTube transcript into optimized chunks, tag metadata
    (chunk index & timestamp), generate embeddings, and save FAISS index.
    """
    if transcript_text is None:
        cache_file = TRANSCRIPTS_PATH / f"{video_id}.txt"
        if cache_file.exists():
            transcript_text = cache_file.read_text(encoding="utf-8")
        else:
            transcript_text, _ = fetch_youtube_transcript(video_id)

    print(f"\n[FAISS] Creating vector database for video: {video_id}...")

    document = Document(
        page_content=transcript_text,
        metadata={
            "source": f"https://www.youtube.com/watch?v={video_id}",
            "video_id": video_id,
        },
    )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    chunks = splitter.split_documents([document])

    if not chunks:
        raise ValueError(
            f"Transcript loaded for {video_id}, but no text chunks were created."
        )

    # Tag each chunk with its index and first timestamp
    for i, c in enumerate(chunks):
        ts_match = re.search(r"\[(\d+:\d+(?::\d+)?)\]", c.page_content)
        c.metadata["chunk_index"] = i
        c.metadata["start_time"] = ts_match.group(1) if ts_match else "00:00"

    print(f"[Splitter] Created {len(chunks)} optimized chunks for video {video_id}.")

    embeddings = get_embedder()

    db = FAISS.from_documents(
        chunks,
        embeddings,
    )

    video_db_path = VECTORSTORE_DIR / f"faiss_{video_id}"
    VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)

    db.save_local(str(video_db_path))
    db.save_local(str(DB_FAISS_PATH))
    (video_db_path / "embed_model.txt").write_text(EMBEDDING_MODEL, encoding="utf-8")
    (DB_FAISS_PATH / "embed_model.txt").write_text(EMBEDDING_MODEL, encoding="utf-8")

    print(f"[FAISS] Vector database saved at: {video_db_path}")

    return db, len(chunks)


# --------------------------------------------------
# 8. LOAD EXISTING FAISS DATABASE
# --------------------------------------------------

def load_vector_db(video_id: str = None):
    """
    Load the FAISS index for a specific video or default index.
    If no index exists, build one from the transcript.
    """
    embeddings = get_embedder()

    target_dir = (
        (VECTORSTORE_DIR / f"faiss_{video_id}")
        if video_id
        else DB_FAISS_PATH
    )

    index_file = target_dir / "index.faiss"
    pickle_file = target_dir / "index.pkl"
    marker_file = target_dir / "embed_model.txt"
    marker_matches = (
        marker_file.exists()
        and marker_file.read_text(encoding="utf-8").strip() == EMBEDDING_MODEL
    )

    if index_file.exists() and pickle_file.exists() and marker_matches:
        print(f"[FAISS] Loading existing vector database from {target_dir}...")
        return FAISS.load_local(
            str(target_dir),
            embeddings,
            allow_dangerous_deserialization=True,
        )

    if video_id:
        reason = "Embedding model changed" if index_file.exists() else "No vector database found"
        print(f"[FAISS] {reason} for {video_id}. Creating new index...")
        db, _ = create_vector_db_for_video(video_id)
        return db

    raise ValueError(
        "No vector database found. Please enter a YouTube video URL first."
    )


# --------------------------------------------------
# 9. FORMAT RETRIEVED CHUNKS CHRONOLOGICALLY
# --------------------------------------------------

def format_docs_chronological(docs):
    """
    Sort retrieved chunks in chronological order of appearance in the video,
    ensuring the LLM sees the logical progression of the lecture.
    """
    # Sort docs by chunk index if present
    sorted_docs = sorted(docs, key=lambda d: d.metadata.get("chunk_index", 0))

    formatted = []
    for doc in sorted_docs:
        ts = doc.metadata.get("start_time", "")
        header = f"--- [Segment around {ts}] ---" if ts else "--- [Segment] ---"
        formatted.append(f"{header}\n{doc.page_content}")

    return "\n\n".join(formatted)


# --------------------------------------------------
# 10. BUILD RAG PIPELINE WITH DIVERSE MMR SEARCH
# --------------------------------------------------

def is_summary_query(query: str) -> bool:
    """Check if the user is asking for a general overview or summary."""
    q = query.lower()
    summary_keywords = [
        "summar", "key point", "takeaway", "overview", "outline",
        "all topic", "main point", "what is this video about",
        "core concept", "big picture"
    ]
    return any(k in q for k in summary_keywords)


def retrieve_relevant_context(query: str, db=None):
    """
    Retrieve diverse, high-coverage transcript segments using MMR.
    Expands k if the query is an overview/summary request.
    """
    if db is None:
        db = ACTIVE_STATE["db"] or load_vector_db()

    # Lean k values to strictly conserve input tokens and free-tier limits
    k = 7 if is_summary_query(query) else RETRIEVER_K
    fetch_k = 20 if is_summary_query(query) else RETRIEVER_FETCH_K

    # Maximum Marginal Relevance (MMR) retrieval for diverse non-redundant passages
    retriever = db.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": k,
            "fetch_k": fetch_k,
            "lambda_mult": MMR_LAMBDA,
        }
    )

    docs = retriever.invoke(query)
    return format_docs_chronological(docs)


def build_rag_chain(db=None):
    """
    Build RAG chain:
    Query -> MMR Context Retriever -> Custom Prompt -> Gemini LLM -> StrOutputParser
    """
    if db is None:
        db = ACTIVE_STATE["db"] or load_vector_db()

    prompt = set_custom_prompt()
    llm = load_llm()

    rag_chain = (
        RunnableParallel(
            {
                "context": lambda q: retrieve_relevant_context(q, db),
                "question": RunnablePassthrough(),
            }
        )
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain


# --------------------------------------------------
# 11. LOAD OR SWITCH VIDEO
# --------------------------------------------------

def load_or_switch_video(url_or_id: str):
    """
    Process a YouTube URL:
    1. Extract video ID
    2. Fetch transcript (with timestamp markers)
    3. Build or load FAISS vector index
    4. Construct RAG chain
    5. Cache into ACTIVE_STATE
    """
    video_id = extract_video_id(url_or_id)
    if not video_id:
        raise ValueError("Invalid YouTube URL or video ID. Please check the URL.")

    # Check if this video is already active
    if ACTIVE_STATE["video_id"] == video_id and ACTIVE_STATE["chain"] is not None:
        return ACTIVE_STATE

    transcript_text, snippets = fetch_youtube_transcript(video_id)

    video_db_path = VECTORSTORE_DIR / f"faiss_{video_id}"
    index_file = video_db_path / "index.faiss"
    marker_file = video_db_path / "embed_model.txt"
    marker_matches = (
        marker_file.exists()
        and marker_file.read_text(encoding="utf-8").strip() == EMBEDDING_MODEL
    )

    if index_file.exists() and marker_matches:
        db = load_vector_db(video_id)
        chunks_count = max(1, len(transcript_text) // (CHUNK_SIZE - CHUNK_OVERLAP))
    else:
        db, chunks_count = create_vector_db_for_video(video_id, transcript_text)

    chain = build_rag_chain(db)

    preview_lines = transcript_text.split("\n")[:10]
    preview = "\n".join(preview_lines)

    ACTIVE_STATE["video_id"] = video_id
    ACTIVE_STATE["url"] = f"https://www.youtube.com/watch?v={video_id}"
    ACTIVE_STATE["db"] = db
    ACTIVE_STATE["chain"] = chain
    ACTIVE_STATE["snippets_count"] = len(snippets) if snippets else len(preview_lines)
    ACTIVE_STATE["chunks_count"] = chunks_count
    ACTIVE_STATE["preview"] = preview

    return ACTIVE_STATE


# --------------------------------------------------
# 12. GENERATE ANSWER
# --------------------------------------------------

def final_result(query: str, video_url: str = None) -> str:
    """Answer user question using the active YouTube video transcript."""
    if not query.strip():
        raise ValueError("Question cannot be empty.")

    if video_url:
        load_or_switch_video(video_url)

    # Check query cache first to avoid redundant API consumption
    cache_key = (ACTIVE_STATE.get("video_id"), query.strip().lower())
    if cache_key in QUERY_CACHE:
        print(f"[Cache Hit] Returning cached response for '{query}' (0 API tokens consumed).")
        return QUERY_CACHE[cache_key]

    if ACTIVE_STATE["chain"] is None:
        try:
            db = load_vector_db()
            ACTIVE_STATE["chain"] = build_rag_chain(db)
        except Exception:
            raise ValueError(
                "No YouTube video has been loaded yet. "
                "Please enter a YouTube video URL and click 'Extract & Index'."
            )

    rag_chain = ACTIVE_STATE["chain"]
    answer = str(rag_chain.invoke(query))

    # Save to memory cache
    QUERY_CACHE[cache_key] = answer

    return answer


# --------------------------------------------------
# 13. FASTAPI ROUTES
# --------------------------------------------------

@app.get("/", include_in_schema=False)
def index():
    return FileResponse(BASE_DIR / "templates" / "index.html")


@app.post("/load_video")
def load_video_endpoint(payload: LoadVideoRequest):
    """Extract YouTube transcript and build FAISS vector database."""
    url = payload.url.strip()

    if not url:
        return JSONResponse({"error": "Please provide a YouTube video URL."}, status_code=400)

    start_time = time.perf_counter()

    try:
        state = load_or_switch_video(url)
        elapsed = time.perf_counter() - start_time

        return {
            "status": "ok",
            "message": "YouTube transcript extracted and indexed successfully.",
            "video_id": state["video_id"],
            "url": state["url"],
            "thumbnail_url": f"https://img.youtube.com/vi/{state['video_id']}/hqdefault.jpg",
            "chunks_count": state["chunks_count"],
            "snippets_count": state["snippets_count"],
            "preview": state["preview"],
            "load_time_seconds": round(elapsed, 2),
        }

    except Exception as exc:
        logger.exception("Failed to load YouTube video transcript")
        return JSONResponse({"error": str(exc)}, status_code=400)


@app.post("/ask")
def ask(payload: AskRequest):
    """Answer question about YouTube transcript."""
    query = payload.query.strip()
    url = payload.url.strip()

    if not query:
        return JSONResponse({"error": "Please enter a question."}, status_code=400)

    start_time = time.perf_counter()

    try:
        if url:
            load_or_switch_video(url)

        answer = final_result(query)

    except Exception as exc:
        err_msg = str(exc)
        logger.exception("RAG question request failed")
        if "503" in err_msg or "high demand" in err_msg.lower():
            return JSONResponse(
                {
                    "error": "Google Gemini servers are temporarily experiencing high demand (503). Retries were attempted; please try submitting your question again in a moment."
                },
                status_code=503,
            )
        elif "429" in err_msg or "quota" in err_msg.lower():
            return JSONResponse(
                {
                    "error": "Gemini API free tier request quota temporarily reached. Please wait a moment or try again later."
                },
                status_code=429,
            )
        return JSONResponse({"error": err_msg}, status_code=500)

    elapsed = time.perf_counter() - start_time

    return {
        "result": answer,
        "response_time_seconds": round(elapsed, 2),
        "video_id": ACTIVE_STATE.get("video_id"),
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "message": "YouTube Transcript QA FastAPI server is running.",
        "active_video": ACTIVE_STATE.get("video_id"),
        "llm": f"Google Gemini ({GEMINI_MODEL})",
        "embedding_model": EMBEDDING_MODEL,
        "parameters": {
            "chunk_size": CHUNK_SIZE,
            "chunk_overlap": CHUNK_OVERLAP,
            "retriever_k": RETRIEVER_K,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "search_type": "MMR",
        },
    }


@app.post("/rebuild")
def rebuild():
    """Rebuild FAISS index with optimized parameters for active video."""
    video_id = ACTIVE_STATE.get("video_id")

    if not video_id:
        cached_transcripts = list(TRANSCRIPTS_PATH.glob("*.txt"))
        if cached_transcripts:
            video_id = cached_transcripts[0].stem
            ACTIVE_STATE["video_id"] = video_id

    if not video_id:
        return JSONResponse(
            {"error": "No active video to rebuild. Please load a YouTube video first."},
            status_code=400,
        )

    try:
        video_db_path = VECTORSTORE_DIR / f"faiss_{video_id}"
        if video_db_path.exists():
            shutil.rmtree(video_db_path)

        db, chunks = create_vector_db_for_video(video_id)
        ACTIVE_STATE["db"] = db
        ACTIVE_STATE["chain"] = build_rag_chain(db)
        ACTIVE_STATE["chunks_count"] = chunks

        return {
            "status": "ok",
            "message": f"Vector database rebuilt successfully with optimized parameters for video {video_id} ({chunks} chunks).",
        }

    except Exception as exc:
        logger.exception("Vector database rebuild failed")
        return JSONResponse({"error": str(exc)}, status_code=500)


# --------------------------------------------------
# 14. RUN FASTAPI APPLICATION
# --------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    DATA_PATH.mkdir(parents=True, exist_ok=True)
    TRANSCRIPTS_PATH.mkdir(parents=True, exist_ok=True)
    VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)

    print("\n===========================================")
    print("    YOUTUBE TRANSCRIPT RAG Q&A SYSTEM")
    print("===========================================")
    print(f"LLM: Google Gemini ({GEMINI_MODEL})")
    print(f"Max Output Tokens: {MAX_OUTPUT_TOKENS}")
    print(f"Retrieval: MMR (k={RETRIEVER_K}, fetch_k={RETRIEVER_FETCH_K})")
    print(f"Chunk Size: {CHUNK_SIZE} (Overlap: {CHUNK_OVERLAP})")
    print(f"Embeddings: Google Gemini ({EMBEDDING_MODEL})")
    print("Vector Database: FAISS")
    print("===========================================\n")

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", 8089)),
        reload=os.getenv("FASTAPI_RELOAD", "false").lower() == "true",
    )
