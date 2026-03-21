from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import numpy as np

app = FastAPI()
model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

# Topic labels in French (primary language for Abidjan users)
TOPIC_LABELS: dict[str, str] = {
    "general": "question générale vie quotidienne communauté",
    "transport": "transport trajet bus gbaka taxi route circulation embouteillage",
    "alert": "alerte urgence danger sécurité incident accident inondation",
    "food": "nourriture restaurant manger marché garba attiéké prix alimentaire",
    "health": "santé hôpital pharmacie médecin maladie clinique",
    "jobs": "emploi travail recrutement embauche stage offre salaire",
    "events": "événement fête concert sortie spectacle cérémonie",
    "housing": "logement maison appartement loyer location immobilier bail",
}

# Pre-compute topic embeddings at startup
topic_embeddings: dict[str, np.ndarray] = {}


@app.on_event("startup")
def precompute_topic_embeddings():
    for slug, label_text in TOPIC_LABELS.items():
        topic_embeddings[slug] = model.encode(label_text, normalize_embeddings=True)


class EmbedRequest(BaseModel):
    text: str


class EmbedBatchRequest(BaseModel):
    texts: list[str]


class ClassifyRequest(BaseModel):
    text: str | None = None
    embedding: list[float] | None = None


class TopicLabelsUpdate(BaseModel):
    labels: dict[str, str]


@app.post("/embed")
def embed(req: EmbedRequest):
    vector = model.encode(req.text).tolist()
    return {"embedding": vector}


@app.post("/embed-batch")
def embed_batch(req: EmbedBatchRequest):
    vectors = model.encode(req.texts).tolist()
    return {"embeddings": vectors}


@app.post("/classify")
def classify(req: ClassifyRequest):
    if req.embedding is not None:
        post_vec = np.array(req.embedding, dtype=np.float32)
        norm = np.linalg.norm(post_vec)
        if norm > 0:
            post_vec = post_vec / norm
    elif req.text is not None:
        post_vec = model.encode(req.text, normalize_embeddings=True)
    else:
        return {"error": "Provide either 'text' or 'embedding'"}, 400

    best_topic = "general"
    best_score = -1.0

    for slug, topic_vec in topic_embeddings.items():
        score = float(np.dot(post_vec, topic_vec))
        if score > best_score:
            best_score = score
            best_topic = slug

    return {"topic": best_topic, "confidence": round(best_score, 4)}


@app.post("/topics/update")
def update_topic_labels(req: TopicLabelsUpdate):
    """Recompute topic embeddings when topic list changes."""
    TOPIC_LABELS.clear()
    TOPIC_LABELS.update(req.labels)
    topic_embeddings.clear()
    for slug, label_text in TOPIC_LABELS.items():
        topic_embeddings[slug] = model.encode(label_text, normalize_embeddings=True)
    return {"status": "ok", "topics": list(TOPIC_LABELS.keys())}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": "paraphrase-multilingual-MiniLM-L12-v2",
        "topics_loaded": list(topic_embeddings.keys()),
    }
