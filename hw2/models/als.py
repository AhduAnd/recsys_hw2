"""ALS по известным оценкам и косинусная близость статей из списков PPR."""

import numpy as np
from threadpoolctl import threadpool_limits


def _update(observed, fixed, regularization):
    """Решаем отдельную задачу гребневой регрессии для каждой непустой строки."""
    dim = fixed.shape[1]
    result = np.zeros((observed.shape[0], dim), dtype=fixed.dtype)
    penalty = regularization * np.eye(dim, dtype=fixed.dtype)
    for row, (lo, hi) in enumerate(zip(observed.indptr[:-1], observed.indptr[1:])):
        if lo == hi:
            continue
        vectors = fixed[observed.indices[lo:hi]]
        target = observed.data[lo:hi]
        result[row] = np.linalg.solve(vectors.T @ vectors + penalty, vectors.T @ target)
    return result


def fit_als(history, catalog, factors, iterations, regularization, seed):
    """Возвращаем векторы статей в исходной нумерации. Обучаемся только на H."""
    if factors < 1 or iterations < 1 or regularization <= 0:
        raise ValueError("Размерность, число итераций и регуляризация должны быть положительными.")
    # В H единица означает лайк, -1 - оценку 0, пропуски в CSR не записаны.
    ratings = history[:, catalog].tocsr().astype(np.float64)
    ratings.eliminate_zeros()
    ratings.data[:] = ratings.data > 0
    # Сохраняем явные нули в обеих матрицах для расчёта X.T @ X на всех известных оценках.
    transposed = ratings.T.tocsr()
    rng = np.random.default_rng(seed)
    items = rng.normal(0.0, 0.1, size=(ratings.shape[1], factors))
    with threadpool_limits(limits=1, user_api="blas"):
        for _ in range(iterations):
            users = _update(ratings, items, regularization)
            items = _update(transposed, users, regularization)

    embeddings = np.zeros((history.shape[1], factors), dtype=np.float32)
    embeddings[catalog] = items
    return embeddings


def als_similarity(embeddings, src, dst, batch=50_000):
    """Считаем косинусы только для заданных пар, сохраняя порядок рёбер PPR."""
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    unit = np.divide(embeddings, norms, out=np.zeros_like(embeddings), where=norms > 0)
    scores = np.empty(len(src), dtype=np.float32)
    for start in range(0, len(src), batch):
        block = slice(start, start + batch)
        scores[block] = np.einsum("ij,ij->i", unit[src[block]], unit[dst[block]])
    return np.clip(scores, -1.0, 1.0)
