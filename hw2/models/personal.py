"""Объединение i2i-списков, персональный бустинг и метрики полной выдачи."""

import numpy as np
import pandas as pd

from .i2i import booster
from .ranking import edge_table, reciprocal, rows


def _top(items, scores, k):
    return np.lexsort((items, -scores))[:k]


def _pools(g, table, known):
    """Формируем все пути от пользователя к новым статьям. Фильтруем и нули, и единицы."""
    seen = np.zeros(len(g.catalog), dtype=bool)
    for u, (items, ratings) in enumerate(rows(known)):
        anchors = items[(ratings > 0) & g.catalog[items]]
        edges = table[anchors].ravel()
        seen[items] = True
        edges = edges[(edges >= 0) & ~seen[g.dst[edges]]]
        seen[items] = False
        yield u, edges, len(anchors), (ratings > 0).mean() if len(ratings) else 0.0


def _shortlist(g, edges, m):
    """Лимит M применяем после объединения опор и дедупликации."""
    items, inverse = np.unique(g.dst[edges], return_inverse=True)
    total = np.bincount(inverse, weights=g.pagerank_score[edges])
    order = _top(items, total, m)
    return items[order], total[order], inverse, order


def candidate_report(g, keep, known, valid, targets, m, related, labeled):
    table = edge_table(g, np.ones_like(keep))
    hits = np.zeros((2, valid.sum()), dtype=np.int32)
    sizes = np.zeros_like(hits)
    relevant = np.zeros(len(g.catalog), dtype=bool)
    truth = targets[valid]
    for u, edges, _, _ in _pools(g, table, known[valid]):
        goal = truth.indices[truth.indptr[u]:truth.indptr[u + 1]]
        relevant[goal] = True
        for row, subset in enumerate((edges, edges[keep[edges]])):
            items = _shortlist(g, subset, m)[0]
            sizes[row, u] = len(items)
            hits[row, u] = relevant[items].sum()
        relevant[goal] = False

    records = []
    for row, (name, mask) in enumerate([("До", np.ones_like(keep)), ("После", keep)]):
        marked = labeled & mask
        records.append({
            "Фильтр": name, "Размечено пар": marked.sum(), "Доля связанных": related[marked].mean(),
            "Длина i2i": mask.sum() / g.catalog.sum(), "Кандидатов на пользователя": sizes[row].mean(),
            f"Recall@{m}": (hits[row] / np.diff(truth.indptr)).mean(),
        })
    return pd.DataFrame(records).set_index("Фильтр")


class PersonalRanker:
    def __init__(self, g, keep, rel, attr, m, k, offset):
        self.g, self.keep, self.m, self.k = g, keep, m, k
        all_edges = np.ones_like(keep)
        self.full = edge_table(g, all_edges)
        self.filtered = edge_table(g, keep)
        self.base_rr = reciprocal(g, all_edges, rel, offset)
        self.rel_rr = reciprocal(g, keep, rel, offset)
        self.attr_rr = reciprocal(g, keep, attr, offset)
        self.rel, self.attr = rel, attr

    def _features(self, edges, n, ratio):
        g = self.g
        items, ppr_sum, inv, top = _shortlist(g, edges, self.m)
        counts = np.bincount(inv)[top]

        def total(v):
            return np.bincount(inv, weights=v[edges])[top]

        # Первые два столбца задают два сравниваемых порядка по RRF.
        x = np.column_stack((
            total(self.rel_rr), total(self.attr_rr), ppr_sum, counts,
            total(self.rel) / counts, total(self.attr) / counts,
            g.positives[items], g.views[items], g.rate[items],
            np.full(len(items), n), np.full(len(items), ratio),
        )).astype(np.float32)
        return items, x

    def fit(self, known, heldout, seed, rounds, leaves):
        """Берём метки из R только после сбора кандидатов по H и A."""
        values = np.zeros(len(self.g.catalog), dtype=np.int8)
        x_train, y_train = [], []
        for u, edges, n, ratio in _pools(self.g, self.filtered, known):
            if not len(edges):
                continue
            items, x = self._features(edges, n, ratio)
            sl = slice(heldout.indptr[u], heldout.indptr[u + 1])
            values[heldout.indices[sl]] = heldout.data[sl]
            y = values[items]
            values[heldout.indices[sl]] = 0
            observed = y != 0
            if observed.any():
                x_train.append(x[observed])
                y_train.append(y[observed] > 0)
        y = np.concatenate(y_train)
        self.model = booster(seed, rounds, leaves).fit(np.vstack(x_train), y)
        return np.bincount(y, minlength=2)

    def recommend(self, known, batch=1024):
        """Только известные оценки. Общий набор кандидатов у всех методов после фильтра."""
        g, k = self.g, self.k
        names = ["Популярность", "Релевантность до фильтра", "Релевантность",
                 "Аттрактивность", "Персональный бустинг"]
        out = np.full((len(names), known.shape[0], k), -1, np.int32)
        pop = np.flatnonzero(g.catalog)
        pop = pop[_top(pop, g.positives[pop], np.diff(known.indptr).max() + k)]
        seen = np.zeros(len(g.catalog), dtype=bool)
        pending = []
        for u, edges, n, ratio in _pools(g, self.full, known):
            history = known.indices[known.indptr[u]:known.indptr[u + 1]]
            seen[history] = True
            popular = pop[~seen[pop]][:k]
            out[0, u, :len(popular)] = popular
            seen[history] = False

            # Контрольный вариант с тем же лимитом M без фильтра.
            items, _, inv, top = _shortlist(g, edges, self.m)
            rr = np.bincount(inv, weights=self.base_rr[edges])[top]
            out[1, u, :len(items)] = items[_top(items, rr, k)]
            passed = edges[self.keep[edges]]
            if len(passed):
                items, x = self._features(passed, n, ratio)
                for col in (0, 1):
                    out[2 + col, u, :len(items)] = items[_top(items, x[:, col], k)]
                pending.append((u, items, x))
            if pending and ((u + 1) % batch == 0 or u + 1 == known.shape[0]):
                probs = self.model.predict_proba(np.vstack([v[2] for v in pending]))[:, 1]
                start = 0
                for user, items, _ in pending:
                    scores = probs[start:start + len(items)]
                    out[4, user, :len(items)] = items[_top(items, scores, k)]
                    start += len(items)
                pending.clear()
        return dict(zip(names, out))


def complete_top10(predictions):
    """Дополняем только свободные места, сохраняя порядок и исключая повторы."""
    popular = predictions["Популярность"]
    completed = {}
    for name, recs in predictions.items():
        result = recs.copy()
        for u in np.flatnonzero((recs < 0).any(axis=1)):
            chosen = recs[u, recs[u] >= 0]
            reserve = popular[u, ~np.isin(popular[u], chosen)]
            result[u, len(chosen):] = reserve[:recs.shape[1] - len(chosen)]
        assert (result >= 0).all()
        completed[name] = result
    return completed


def evaluate(predictions, known, catalog, valid, targets):
    """Макроусреднение. Пропущенные цели остаются в IDCG и знаменателе Recall."""
    users = np.flatnonzero(valid)
    counts = np.diff(targets.indptr)[valid]
    result = []
    for name, recs in predictions.items():
        ids = recs[valid]
        k = ids.shape[1]
        filled = ids >= 0
        assert catalog[ids[filled]].all()
        ordered = np.sort(ids, axis=1)
        assert not ((np.diff(ordered, axis=1) == 0) & (ordered[:, 1:] >= 0)).any()
        row = np.broadcast_to(users[:, None], ids.shape)[filled]
        assert not np.asarray(known[row, ids[filled]]).any()
        hits = np.zeros(ids.shape, dtype=np.float64)
        hits[filled] = np.asarray(targets[row, ids[filled]]).ravel()
        weights = 1 / np.log2(np.arange(k) + 2)
        ideal = weights.cumsum()[np.minimum(k, counts) - 1]
        result.append({"Метод": name, f"NDCG@{k}": ((hits @ weights) / ideal).mean(),
                       f"Recall@{k}": (hits.sum(axis=1) / counts).mean(),
                       "Длина": filled.sum(axis=1).mean()})
    return pd.DataFrame(result).set_index("Метод")
