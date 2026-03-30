"""Comparison route for OCR outputs."""

from fastapi import APIRouter

from moocr.api.schemas import CompareRequest, CompareResponse

router = APIRouter(prefix="/documents", tags=["compare"])


@router.post(
    "/compare",
    response_model=CompareResponse,
    summary="Compare two OCR text outputs using semantic similarity",
)
async def compare_documents(body: CompareRequest) -> CompareResponse:
    """
    Compute semantic similarity between two OCR text outputs.

    Uses a multilingual Sentence-BERT model to produce a cosine similarity
    score in [0, 1].  Scores >= 0.6 are considered semantically equivalent.
    """
    try:
        from sentence_transformers import SentenceTransformer, util

        model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
        emb_a = model.encode(body.text_a, convert_to_tensor=True)
        emb_b = model.encode(body.text_b, convert_to_tensor=True)
        score = float(util.cos_sim(emb_a, emb_b).item())
    except Exception:
        # Fallback: simple character-level Jaccard similarity
        set_a = set(body.text_a.split())
        set_b = set(body.text_b.split())
        intersection = len(set_a & set_b)
        union = len(set_a | set_b)
        score = intersection / union if union > 0 else 0.0

    if score >= 0.9:
        recommendation = "Texts are nearly identical — either output is reliable."
    elif score >= 0.6:
        recommendation = "Texts are semantically similar — minor differences detected."
    else:
        recommendation = "Texts diverge significantly — human review recommended."

    return CompareResponse(
        similarity_score=round(score, 4),
        recommendation=recommendation,
        details={
            "cosine_similarity": round(score, 4),
            "threshold_auto_accept": 0.6,
            "threshold_identical": 0.9,
        },
    )
