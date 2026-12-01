"""Hybrid retrieval: keyword ranking fused with semantic (embedding) ranking."""
import math
import os
import re
from collections import Counter

# Pure Python on purpose: no compiled libraries to install or be blocked.
STOP = set("""
a about above after again against all also am an and any are as at be because been
before being below between both but by can cannot could did do does doing done down
during each either else ever every few for from further get had has have having he
her here hers herself him himself his how however if in into is it its itself just
me more most much must my myself neither never no nor not now of off often on once
only or other our ours ourselves out over own per please same shall she should since
so some such than that the their theirs them themselves then there these they this
those through to too under until up upon us very via was we were what whatever when
where whether which while who whom whose why will with within without would yet you
your yours yourself yourselves
company policy need want know tell many long work
""".split())
MIN_COVERAGE = 0.5  # share of the question's informative words a passage must contain
# A passage with few shared words is still accepted above this cosine similarity.
# The right value depends on the embedding model: check it with evaluate.py.
MIN_SIMILARITY = float(os.getenv("ORGLLM_MIN_SIMILARITY", "0.6"))
RRF_K = 60


def stem(word):
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)]
            break
    return word[:-1] if word.endswith("e") and len(word) > 3 else word


def tokenize(text):
    return [stem(w) for w in re.findall(r"[a-z0-9]+", text.lower())
            if w not in STOP and len(w) > 1]


def _ngrams(text):
    """Character 3 to 5-grams taken inside each word."""
    for word in text.lower().split():
        word = f" {word} "
        for n in (3, 4, 5):
            for start in range(max(len(word) - n + 1, 1)):
                yield word[start:start + n]
            if len(word) <= n:  # count a short word only once
                break


def char_similarity(question, texts):
    """Cosine similarity of TF-IDF weighted character n-grams."""
    docs = [Counter(_ngrams(t)) for t in texts]
    df = Counter(gram for d in docs for gram in d)
    idf = {g: math.log((1 + len(docs)) / (1 + count)) + 1 for g, count in df.items()}

    def vector(counts):
        weights = {g: c * idf[g] for g, c in counts.items() if g in idf}
        norm = math.sqrt(sum(w * w for w in weights.values())) or 1
        return {g: w / norm for g, w in weights.items()}

    query = vector(Counter(_ngrams(question)))
    return [sum(w * d.get(g, 0) for g, w in query.items())
            for d in map(vector, docs)]


def search(question, chunks, top_k=4):
    """Return the best chunks, or [] when nothing supports the question.

    `chunks` must already be permission-filtered: all statistics come from them,
    so restricted documents cannot influence what a user sees.
    """
    query = set(tokenize(question))
    if not query or not chunks:
        return []
    texts = [f"{c['title']} {c['section']} {c['text']}" for c in chunks]
    docs = [Counter(tokenize(t)) for t in texts]
    n = len(docs)
    avg_len = sum(sum(d.values()) for d in docs) / n or 1
    df = {t: sum(t in d for d in docs) for t in query}
    idf = {t: math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5)) for t in query}

    bm25 = [
        sum(idf[t] * d[t] * 2.5 / (d[t] + 1.5 * (0.25 + 0.75 * sum(d.values()) / avg_len))
            for t in query if t in d)
        for d in docs]
    similarity = char_similarity(question, texts)

    best_bm25, best_similarity = max(bm25) or 1, max(similarity) or 1
    score = [0.7 * k / best_bm25 + 0.3 * c / best_similarity
             for k, c in zip(bm25, similarity)]
    total = sum(idf.values())
    results = []
    for i in sorted(range(n), key=lambda i: -score[i]):
        coverage = sum(idf[t] for t in query if t in docs[i]) / total
        if coverage >= MIN_COVERAGE:
            results.append({**chunks[i], "score": score[i], "coverage": coverage,
                            "keyword_match": True})
        if len(results) == top_k:
            break
    # Drop weak trailing matches so citations stay relevant.
    return [r for r in results if r["score"] >= 0.5 * results[0]["score"]]


def cosine(a, b):
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b)) / norm if norm else 0.0


def hybrid_search(question, chunks, query_vector, vectors, top_k=4, min_similarity=None):
    """Merge keyword and semantic rankings with Reciprocal Rank Fusion."""
    threshold = MIN_SIMILARITY if min_similarity is None else min_similarity
    keyword = search(question, chunks, top_k=20)
    similarity = {c["id"]: cosine(query_vector, vectors[c["id"]])
                  for c in chunks if c["id"] in vectors}
    semantic = sorted(similarity, key=similarity.get, reverse=True)[:20]

    fused = Counter()
    for ranking in ([c["id"] for c in keyword], semantic):
        for rank, chunk_id in enumerate(ranking, 1):
            fused[chunk_id] += 1 / (RRF_K + rank)

    supported = {c["id"] for c in keyword}
    supported |= {i for i in semantic if similarity[i] >= threshold}
    by_id = {c["id"]: c for c in chunks}
    matched = {c["id"] for c in keyword}
    return [{**by_id[i], "score": score, "similarity": similarity.get(i),
             "keyword_match": i in matched}
            for i, score in fused.most_common() if i in supported][:top_k]
