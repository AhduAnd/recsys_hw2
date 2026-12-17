"""Текстовая разметка и модель релевантности пары статей."""

import re

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


def _similarity(matrix, src, dst, batch=12_000):
    result = np.empty(len(src), dtype="f")
    for start in range(0, len(src), batch):
        block = slice(start, start + batch)
        a, b = matrix[src[block]], matrix[dst[block]]
        if isinstance(matrix, np.ndarray):
            result[block] = np.einsum("ij,ij->i", a, b)
        else:
            result[block] = np.asarray(a.multiply(b).sum(axis=1)).ravel()
    return result


def _words(text):
    return [word[:5] for word in re.findall(r"[а-яёa-z]{4,}", text.lower())]


def label_pairs(graph, texts, seed, dim, lex_min, lex_strong, semantic_min):
    """Слабая разметка по тексту статьи. Эти два сходства не входят в признаки."""
    items = np.flatnonzero(graph.catalog)
    local = np.cumsum(graph.catalog, dtype=np.int32) - 1
    a, b = local[graph.src], local[graph.dst]
    vectorizer = TfidfVectorizer(analyzer=_words, min_df=5, max_df=0.15,
                                 sublinear_tf=True, max_features=45_000, dtype=np.float32)
    x = vectorizer.fit_transform(texts[i] for i in items)
    x.sort_indices()
    lexical = _similarity(x, a, b)
    encoded = TruncatedSVD(n_components=dim, n_iter=4, random_state=seed).fit_transform(x)
    semantic = _similarity(normalize(encoded), a, b)
    usable = np.diff(x.indptr) > 0
    labeled = usable[a] & usable[b]
    related = (lexical >= lex_strong) | ((lexical >= lex_min) & (semantic >= semantic_min))
    return related, labeled


def pair_features(g, titles):
    """Только признаки заголовков и графа из H. Порядок столбцов фиксирован."""
    a, b = g.src, g.dst
    word = TfidfVectorizer(analyzer=_words, min_df=2, dtype=np.float32)
    char = TfidfVectorizer(analyzer="char", ngram_range=(3, 3), min_df=3, dtype=np.float32)
    title_word = _similarity(word.fit_transform(titles).sorted_indices(), a, b)
    title_char = _similarity(char.fit_transform(titles).sorted_indices(), a, b)
    left, right = g.positives[a], g.positives[b]
    features = {
        "title_words": title_word, "title_chars": title_char, "pagerank_score": g.pagerank_score,
        "common": g.common, "cosine": g.common / np.sqrt(left * right),
        "confidence": g.common / left, "reverse": g.common / right,
        "anchor_likes": left, "item_likes": right, "anchor_views": g.views[a],
        "item_views": g.views[b], "anchor_rate": g.rate[a], "item_rate": g.rate[b],
    }
    return np.column_stack([v.astype("f", copy=False) for v in features.values()])


def booster(seed, rounds, leaves):
    return HistGradientBoostingClassifier(
        max_iter=rounds, max_leaf_nodes=leaves, learning_rate=0.1, l2_regularization=2,
        min_samples_leaf=60, early_stopping=False, random_state=seed,
    )


def relevance_oof(graph, features, y, labeled, seed, rounds, leaves, sample, folds=3):
    """Обе ориентации пары попадают в один фолд. Каждая оценка вне обучения."""
    lo = np.minimum(graph.src, graph.dst).astype(np.int64)
    hi = np.maximum(graph.src, graph.dst)
    key = lo * len(graph.catalog) + hi
    groups = ((key * 2654435761 + seed) % 4294967291) % folds
    rng = np.random.default_rng(seed)
    pred = np.empty(len(y), np.float32)
    for k in range(folds):
        pool = np.flatnonzero(labeled & (groups != k))
        train = rng.choice(pool, size=min(sample, len(pool)), replace=False)
        model = booster(seed + k, rounds, leaves).fit(features[train], y[train])
        idx = np.flatnonzero(groups == k)
        pred[idx] = model.predict_proba(features[idx])[:, 1]
    return pred
