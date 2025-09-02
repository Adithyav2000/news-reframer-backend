import os
import json
import re
import logging
from typing import List, Optional, Dict, Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import OpenAI
from dotenv import load_dotenv

# ---------------- Logging ----------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("uvicorn")

# Load local .env in development; on Render the env vars are injected by the platform
load_dotenv()

# ---------------- Config -----------------
# ✅ Read secrets from environment (do NOT hardcode)
OPENAI_API_KEY = str(os.getenv("OPENAI_API_KEY"))
if not OPENAI_API_KEY:
    raise RuntimeError("Missing OPENAI_API_KEY env var")

# For CORS: exact origin of your frontend (set this in Render, e.g. https://news-frontend-xxxxx.onrender.com)
FRONTEND_ORIGIN = str(os.getenv("FRONTEND_ORIGIN"))
client = OpenAI(api_key=OPENAI_API_KEY)
logger.info(FRONTEND_ORIGIN)
ALLOWED_STYLES = [
    "neutral_summary",      # straight, factual, non-persuasive
    "curiosity_headline",   # honest curiosity (no clickbait/claims not in source)
    "human_interest",       # people-centered framing
    "economic_lens",        # costs, incentives, markets, budgets
    "sober_bullets"         # crisp bullets for scanning
]

# ---------------- FastAPI ----------------
app = FastAPI(title="News Reframer API", version="1.0.1")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[FRONTEND_ORIGIN],  # EXACT origin; set via env on Render
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)

# ---------------- Models -----------------
class RewriteRequest(BaseModel):
    query: str
    styles: Optional[List[str]] = None  # if None, use ALLOWED_STYLES

class RewriteResponse(BaseModel):
    outputs: Dict[str, str]             # values are always strings

# ---------------- Prompts ----------------
SYSTEM_RULES = """\
You are a responsible news reframer.
- Do NOT persuade or advocate for political outcomes or positions.
- Avoid targeted messaging to demographics.
- No hate, harassment, or sensational misinformation.
- Be concise, readable, and grounded. If the user input is unclear, assume a general topic.
- Do not invent facts. If uncertain, say so.
- Keep 'curiosity_headline' honest (no exaggeration or false urgency).
"""

PROMPT_TEMPLATE = """\
Topic from user: "{topic}"

Produce JSON with exactly these keys:
- neutral_summary: 3–5 sentences, balanced, non-persuasive.
- curiosity_headline: 1 headline (<= 120 chars), honest curiosity, no clickbait.
- human_interest: 2–4 sentences focusing on people affected.
- economic_lens: 2–4 sentences on costs/incentives/market impact.
- sober_bullets: 4–6 short bullets with key facts/unknowns; no spin.

Rules:
- No targeted political persuasion.
- No commands to take political action.
- If info is speculative or unknown, mark it as "uncertain".
- Output MUST be valid JSON only (no code fences, no comments).
"""

# ---------------- Helpers ----------------
def _extract_text_from_response(resp: Any) -> str:
    """
    Try multiple ways to extract plain text from OpenAI Responses API object.
    """
    # Newer SDKs often provide this convenience:
    txt = getattr(resp, "output_text", None)
    if isinstance(txt, str) and txt.strip():
        return txt

    # Fallback: traverse output -> content -> text
    try:
        return resp.output[0].content[0].text
    except Exception:
        pass

    # Last resort: JSON dump (will likely fail JSON parse afterward, but gives visibility)
    return json.dumps(resp.to_dict() if hasattr(resp, "to_dict") else resp)

def _strip_code_fences(s: str) -> str:
    s = s.strip()
    # remove single or triple backtick fences if they slipped in
    s = re.sub(r"^```(?:json)?", "", s).strip()
    s = re.sub(r"```$", "", s).strip()
    return s

def _normalize_outputs_to_strings(data: Dict[str, Any]) -> Dict[str, str]:
    """
    Ensure every value is a string. If a value is a list, join with newlines.
    If it's not a string/list, coerce to string safely.
    """
    norm: Dict[str, str] = {}
    for k, v in data.items():
        if isinstance(v, str):
            norm[k] = v
        elif isinstance(v, list):
            # join list items with newline; coerce sub-items to str
            norm[k] = "\n".join(str(x) for x in v if x is not None)
        else:
            norm[k] = str(v) if v is not None else ""
    return norm

# ---------------- Routes -----------------
@app.post("/api/rewrite", response_model=RewriteResponse)
def rewrite(req: RewriteRequest):
    styles = req.styles or ALLOWED_STYLES

    # Validate styles
    for s in styles:
        if s not in ALLOWED_STYLES:
            raise HTTPException(status_code=400, detail=f"Unsupported style: {s}")

    # Call OpenAI Responses API
    try:
        resp = client.responses.create(
            model="gpt-4o-mini",
            input=[
                {"role": "system", "content": SYSTEM_RULES},
                {"role": "user", "content": PROMPT_TEMPLATE.format(topic=req.query.strip())}
            ],
            temperature=0.7,
        )
    except Exception as e:
        logger.exception("OpenAI API call failed")
        raise HTTPException(status_code=502, detail=f"Upstream model error: {e}")

    # Extract text
    text = _extract_text_from_response(resp)
    cleaned = _strip_code_fences(text)

    # Parse JSON
    try:
        data = json.loads(cleaned)
        if not isinstance(data, dict):
            raise ValueError("Top-level JSON must be an object with the required keys.")
    except Exception as e:
        logger.error("Model did not return valid JSON: %s\nRaw: %s", e, cleaned[:500])
        raise HTTPException(status_code=502, detail=f"Model did not return valid JSON: {e}")

    # Filter to requested styles only
    filtered = {k: v for k, v in data.items() if k in styles}

    # Normalize values to strings for Pydantic
    outputs = _normalize_outputs_to_strings(filtered)

    return RewriteResponse(outputs=outputs)

@app.get("/health")
def health():
    return {"ok": True}
