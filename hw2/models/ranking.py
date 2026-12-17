"""Обучение аттрактивности и проверка порядка внутри списков."""

import numpy as np
import pandas as pd

from .i2i import booster


def edge_table(g, mask):
    """Индексы рёбер для каждой опоры. -1 обозначает конец списка."""
    edges = np.flatnonzero(mask).astype(np.int32)
    rows = g.src[edges]
    sizes = np.bincount(rows, minlength=len(g.catalog))
    offsets = sizes.cumsum() - sizes
    table = np.full((len(sizes), sizes.max()), -1, np.int32)
    table[rows, np.arange(len(edges)) - offsets[rows]] = edges
    return table


def rows(matrix):
    for lo, hi in zip(matrix.indptr[:-1], matrix.indptr[1:]):
        yield matrix.indices[lo:hi], matrix.data[lo:hi]


def observations(g, table, known, heldout):
    """Выбираем только реально оценённые пары (пользователь, опора, кандидат)."""
    values = np.zeros(len(g.catalog), dtype=np.int8)
    user_ids, edge_ids, labels = [], [], []
    for u, ((seen, past), (new, future)) in enumerate(zip(rows(known), rows(heldout))):
        anchors = seen[(past > 0) & g.catalog[seen]]
        ids = table[anchors].ravel()
        ids = ids[ids >= 0]
        values[new] = future
        ratings = values[g.dst[ids]]
        values[new] = 0
        observed = ratings != 0
        if observed.any():
            edge_ids.append(ids[observed])
            labels.append(ratings[observed] > 0)
            user_ids.append(np.full(len(labels[-1]), u, np.int32))
    return tuple(np.concatenate(x) for x in (user_ids, edge_ids, labels))


def fit_attraction(features, rel, keep, train_obs, seed, rounds, leaves):
    _, ids, y = train_obs
    assert keep[ids].all() and y.any() and not y.all()
    x = np.column_stack((features, rel))
    model = booster(seed, rounds, leaves)
    model.fit(x[ids], y)
    score = np.full(len(keep), np.nan, np.float32)
    score[keep] = model.predict_proba(x[keep])[:, 1]
    return score


def group_ndcg(g, observations, scores, k, valid, targets):
    """NDCG по всем группам с единицами и отдельно по группам с обоими классами."""
    users, edges, y = observations
    eligible = valid[users]
    users, edges, y = users[eligible], edges[eligible], y[eligible]
    key = users.astype(np.int64) * len(g.catalog) + g.src[edges]
    _, group, sizes = np.unique(key, return_inverse=True, return_counts=True)
    positives = np.bincount(group, weights=y).astype(int)
    weights = 1 / np.log2(np.arange(k) + 2)
    ideal = np.r_[0, weights.cumsum()][np.minimum(positives, k)]
    result = {}
    for name, score in scores.items():
        order = np.lexsort((g.dst[edges], -score[edges], group))
        rank = np.arange(len(y)) - np.repeat(sizes.cumsum() - sizes, sizes)
        top = rank < k
        dcg = np.bincount(group[order[top]], weights=y[order[top]] * weights[rank[top]],
                          minlength=len(sizes))
        result[name] = np.divide(dcg, ideal, out=np.zeros_like(dcg), where=ideal > 0)
    # Одну цель пользователя могут рекомендовать несколько опор.
    # В статистике покрытия учитываем каждую пару (пользователь, статья) один раз.
    total_users = int(valid.sum())
    total_targets = targets[valid].nnz
    positives_key = users[y].astype(np.int64) * len(g.catalog) + g.dst[edges[y]]
    records, coverage = [], []
    for label, mask in (("Есть единица", positives > 0),
                        ("Есть 0 и 1", (positives > 0) & (positives < sizes))):
        covered = np.unique(positives_key[mask[group[y]]])
        n_users = np.unique(covered // len(g.catalog)).size
        coverage.append({"Группы": label, "Пользователи": n_users,
                         "Вне оценки (польз.)": total_users - n_users,
                         "Цели": covered.size, "Вне оценки (цели)": total_targets - covered.size,
                         "Исключено групп": int((~mask).sum())})
        records.append({"Группы": label, "Число групп": mask.sum(), "Оценок": sizes[mask].sum(),
                        **{name: v[mask].mean() for name, v in result.items()}})
    return (pd.DataFrame(records).set_index("Группы"),
            pd.DataFrame(coverage).set_index("Группы"))


def _ordered_edges(g, keep, score):
    """Внутри опоры сортируем по убыванию прогноза, затем по индексу статьи."""
    edges = np.flatnonzero(keep)
    return edges[np.lexsort((g.dst[edges], -score[edges], g.src[edges]))]


def leaders(g, keep, score):
    """Используем тот же порядок, что и при расчёте RRF. Пустому списку ставим -1."""
    order = _ordered_edges(g, keep, score)
    result = np.full(len(g.catalog), -1, np.int32)
    if order.size:
        first = order[np.r_[True, np.diff(g.src[order]) != 0]]
        result[g.src[first]] = first
    return result


def reciprocal(g, keep, score, offset):
    """Один вклад в RRF за каждую опору, которая рекомендует статью."""
    order = _ordered_edges(g, keep, score)
    sizes = np.bincount(g.src[order])
    rank = np.arange(1, len(order) + 1) - np.repeat(sizes.cumsum() - sizes, sizes)
    result = np.zeros(len(keep), np.float32)
    result[order] = 1.0 / (offset + rank)
    return result
