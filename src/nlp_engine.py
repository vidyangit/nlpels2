from pathlib import Path
import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics.pairwise import cosine_similarity

def load_tickets(path):
    return pd.read_csv(path)

def tokenize(text):
    return re.findall(r"[a-zA-Z][a-zA-Z0-9']+", str(text).lower())

def train_embeddings(texts, dimensions=40):
    """Create distributional word embeddings using PPMI and truncated SVD."""
    vectorizer = CountVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False,
                                 stop_words="english", min_df=1)
    matrix = vectorizer.fit_transform(texts)
    vocab = vectorizer.get_feature_names_out()
    co = (matrix.T @ matrix).toarray().astype(float)
    np.fill_diagonal(co, 0)
    total = co.sum()
    row = co.sum(axis=1, keepdims=True)
    col = co.sum(axis=0, keepdims=True)
    denom = np.maximum(row @ col, 1e-12)
    ppmi = np.maximum(np.log((co * max(total, 1)) / denom + 1e-12), 0)
    k = max(2, min(dimensions, ppmi.shape[0] - 1, ppmi.shape[1] - 1))
    if ppmi.shape[0] <= 2:
        vectors = np.pad(ppmi, ((0, 0), (0, max(0, 2-ppmi.shape[1]))))
    else:
        vectors = TruncatedSVD(n_components=k, random_state=42).fit_transform(ppmi)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = vectors / np.maximum(norms, 1e-12)
    return {"vocab": list(vocab), "vectors": vectors, "index": {w:i for i,w in enumerate(vocab)}}

def nearest_words(emb, word, top_n=5):
    word = word.lower().strip()
    if word not in emb["index"]:
        return []
    idx = emb["index"][word]
    scores = emb["vectors"] @ emb["vectors"][idx]
    order = np.argsort(scores)[::-1]
    return [(emb["vocab"][i], float(scores[i])) for i in order if i != idx][:top_n]

def analogy(emb, a, b, c):
    idx = emb["index"]
    terms = [x.lower().strip() for x in (a,b,c)]
    if not all(x in idx for x in terms):
        return None
    target = emb["vectors"][idx[terms[1]]] - emb["vectors"][idx[terms[0]]] + emb["vectors"][idx[terms[2]]]
    scores = emb["vectors"] @ target
    for term in terms:
        scores[idx[term]] = -1
    return emb["vocab"][int(np.argmax(scores))]

def _average_vector(emb, text):
    ids = [emb["index"][w] for w in tokenize(text) if w in emb["index"]]
    if not ids:
        return np.zeros(emb["vectors"].shape[1])
    return emb["vectors"][ids].mean(axis=0)

def similar_tickets(emb, tickets, query, top_n=5):
    q = _average_vector(emb, query)
    matrix = np.vstack([_average_vector(emb, t) for t in tickets["ticket_text"]])
    sims = cosine_similarity(q.reshape(1,-1), matrix)[0]
    result = tickets.copy()
    result["similarity"] = sims
    return result.sort_values("similarity", ascending=False).head(top_n).reset_index(drop=True)

def train_category_model(tickets):
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1,2), stop_words="english")),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ])
    model.fit(tickets["ticket_text"], tickets["category"])
    return model

def predict_category(model, text):
    return model.predict([text])[0]

def analyze_with_huggingface(text):
    """Use pretrained Hugging Face token-classification pipelines; return graceful guidance if unavailable."""
    try:
        from transformers import pipeline
        pos_pipe = pipeline("token-classification",
            model="vblagoje/bert-english-uncased-finetuned-pos",
            aggregation_strategy="simple")
        ner_pipe = pipeline("token-classification",
            model="dslim/bert-base-NER",
            aggregation_strategy="simple")
        pos_raw = pos_pipe(text)
        ner_raw = ner_pipe(text)
        pos = [{"token": x.get("word",""), "POS": x.get("entity_group", x.get("entity","")),
                "confidence": round(float(x.get("score",0)),3)} for x in pos_raw]
        ner = [{"entity": x.get("word",""), "label": x.get("entity_group", x.get("entity","")),
                "confidence": round(float(x.get("score",0)),3)} for x in ner_raw]
        return pos, ner, "Hugging Face pretrained models ran successfully."
    except Exception as exc:
        return ([{"message": "POS model could not be loaded. Check internet access and installed transformers/torch."}],
                [{"message": "NER model could not be loaded. Check internet access and installed transformers/torch."}],
                f"Model loading failed: {type(exc).__name__}: {exc}. The rest of the app works offline.")

def embedding_plot(emb, wanted):
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    selected = [(w, emb["index"][w]) for w in wanted if w in emb["index"]]
    if len(selected) < 2:
        return None
    mat = np.vstack([emb["vectors"][i] for _,i in selected])
    coords = PCA(n_components=2).fit_transform(mat)
    fig, ax = plt.subplots(figsize=(8,5))
    ax.scatter(coords[:,0], coords[:,1])
    for (word,_), (x,y) in zip(selected, coords):
        ax.annotate(word, (x,y), xytext=(4,4), textcoords="offset points")
    ax.set_title("2D view of learned word embeddings (PCA)")
    ax.set_xlabel("Principal component 1")
    ax.set_ylabel("Principal component 2")
    ax.grid(alpha=.2)
    return fig
