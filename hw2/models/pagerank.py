"""Personalized PageRank на двудольном графе положительных оценок."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import bmat, diags
from scipy.sparse.csgraph import connected_components
from sklearn.utils.extmath import randomized_svd

from .data import likes, support


@dataclass
class Graph:
    src: np.ndarray
    dst: np.ndarray
    pagerank_score: np.ndarray
    common: np.ndarray
    views: np.ndarray
    positives: np.ndarray
    catalog: np.ndarray
    rate: np.ndarray


def _tail_factors(b, alpha, rank, seed):
    """Факторизуем сумму вкладов путей длины 4, 6, 8, ... по графу лайков."""
    degree = support(b).astype(np.float32)
    user_degree = np.maximum(1, np.diff(b.indptr)).astype(np.float32)
    root = np.sqrt(degree)
    s = diags(1 / np.sqrt(user_degree)) @ b @ diags(1 / root)

    # Два шага со статьи на статью: T = D^(-1/2) @ (S.T @ S) @ D^(1/2).
    # PPR на статьях: (1-alpha) * sum_k (alpha^2 * T)^k.
    # Члены k=0,1 учитываем отдельно. Для k>=2 суммируем геометрический ряд.
    _, singular, vt = randomized_svd(
        s, n_components=min(rank, min(s.shape)), n_iter=6, random_state=seed
    )
    z = (alpha * np.minimum(singular, 1.0)) ** 2
    factors = vt.T * (z / np.sqrt(1 - z))
    left = (1 - alpha) * factors / root[:, None]
    right = factors * root[:, None]
    return np.ascontiguousarray(left), np.ascontiguousarray(right)


def _top_neighbors(scores, limit):
    """Среди равных весов сначала выбираем меньший индекс статьи."""
    k = min(len(scores), limit)
    cutoff = np.partition(scores, -k)[-k]
    ids = np.flatnonzero(scores > max(0.0, cutoff))
    if cutoff > 0 and len(ids) < k:
        ids = np.r_[ids, np.flatnonzero(scores == cutoff)[:k - len(ids)]]
    return ids[np.lexsort((ids, -scores[ids]))]


def build_graph(history, min_likes, limit, alpha, prior, rank, seed, batch=256):
    """Для каждой статьи возвращаем до limit соседей по приближённому PPR."""
    if min_likes < 1 or limit < 1 or rank < 1 or not 0 < alpha < 1:
        raise ValueError("Проверяем min_likes, limit, rank и вероятность перехода alpha.")
    views = support(history)
    binary = likes(history)
    pos = support(binary)
    catalog = pos >= min_likes
    items = np.flatnonzero(catalog).astype(np.int32)
    if not len(items):
        raise ValueError("Нет статей с достаточным числом лайков.")
    rate = (pos + prior * (pos.sum() / views.sum())) / (views + prior)
    b = binary[:, items].tocsr()
    degree = pos[items].astype(np.float32)
    weighted = diags(1 / np.maximum(1, np.diff(b.indptr)), dtype="f") @ b
    left, right = _tail_factors(b, alpha, rank, seed)

    # Даже при округлении не переходим между несвязанными компонентами графа.
    adjacency = bmat([[None, b], [b.T, None]], format="csr")
    components = connected_components(adjacency, directed=False)[1][b.shape[0]:]
    disconnected = np.unique(components).size > 1
    del adjacency

    lengths = np.zeros(len(items), np.int32)
    dst = np.empty(len(items) * limit, np.int32)
    scores = np.empty(len(dst), np.float32)
    common = np.empty_like(scores)
    end = 0
    for start in range(0, len(items), batch):
        stop = min(start + batch, len(items))
        sources = b[:, start:stop].T.tocsr()
        # Добавляем точный вклад двух переходов к приближению длинных путей.
        block = left[start:stop] @ right.T
        step = (sources @ weighted).tocoo()
        block[step.row, step.col] += (
            (1 - alpha) * alpha**2 * step.data / degree[start + step.row]
        )
        # Нулевой шаг ведёт в саму опору, которую исключаем из выдачи.
        counts = sources @ b
        begin = end
        for row, v in enumerate(block):
            i = start + row
            v[i] = 0
            if disconnected:
                v[components != components[i]] = 0
            chosen = _top_neighbors(v, limit)
            lengths[i] = len(chosen)
            out = slice(end, end + len(chosen))
            dst[out] = chosen
            scores[out] = v[chosen]
            end += len(chosen)
        if end > begin:
            rows = np.repeat(np.arange(stop - start), lengths[start:stop])
            common[begin:end] = np.asarray(counts[rows, dst[begin:end]]).ravel()
        del block, counts, step

    src = np.repeat(items, lengths)
    dst = items[dst[:end]]
    assert (src != dst).all() and np.isfinite(scores[:end]).all()
    return Graph(src, dst, scores[:end], common[:end], views, pos, catalog, rate)


def check_pagerank(history, g, alpha, limit, seed, sample=16, tol=1e-8, max_iter=160):
    """Сверяем верхушки списков с прямой итерацией PPR без усечения спектра."""
    items = np.flatnonzero(g.catalog)
    b = likes(history)[:, items].astype(np.float64)
    bt = b.T.tocsr()
    anchors = np.random.default_rng(seed).choice(len(items), min(sample, len(items)), replace=False)
    initial = np.zeros((len(items), len(anchors)))
    initial[anchors, np.arange(len(anchors))] = 1
    item_degree = np.diff(bt.indptr)[:, None]
    user_degree = np.maximum(1, np.diff(b.indptr))[:, None]
    p = initial.copy()
    for _ in range(max_iter):
        users = alpha * (b @ (p / item_degree))
        new = (1 - alpha) * initial + alpha * (bt @ (users / user_degree))
        error = np.abs(new - p).sum(axis=0).max()
        p = new
        if error < tol:
            break
    else:
        raise RuntimeError("Итерации PPR не сошлись.")

    overlap = []
    for col, anchor in enumerate(anchors):
        p[anchor, col] = 0
        reference = items[_top_neighbors(p[:, col], limit)]
        if len(reference):
            actual = g.dst[g.src == items[anchor]]
            overlap.append(np.isin(reference, actual).mean())
    return np.array(overlap)
