"""Чтение архива и воспроизводимое разбиение без временных меток."""

import csv
import gzip
import hashlib
import json
import shutil
import tarfile
from array import array
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from scipy.sparse import csr_matrix

URL = "https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=1"
SHA256 = "fccb1606c88648bfb991a92d15f94fa0fd789ccb0e1f74111f14915c28dcfeb3"
FILES = ("user_ratings.gz", "item_meta.gz")


def prepare(root=Path("data")):
    folder = root / "zen_dataset"
    folder.mkdir(parents=True, exist_ok=True)
    if all((folder / f).is_file() for f in FILES):
        return folder
    archive = root / "zen_dataset.tar.gz"
    if not archive.exists():
        part = archive.with_suffix(".part")
        with urlopen(URL, timeout=120) as src, part.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        part.replace(archive)
    with archive.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
            raise ValueError(f"Контрольная сумма не совпала. Загрузите {archive} заново.")
    with tarfile.open(archive, "r:gz") as tar:
        for name in FILES:
            member = tar.getmember(f"zen_dataset/{name}")
            if not member.isfile():
                raise ValueError(name)
            path = folder / name
            with tar.extractfile(member) as src, path.with_suffix(".part").open("wb") as dst:
                shutil.copyfileobj(src, dst)
            path.with_suffix(".part").replace(path)
    return folder


def _rows(path):
    csv.field_size_limit(2**30)
    with gzip.open(path, "rt", encoding="utf-8", newline="") as src:
        reader = csv.reader(src)
        next(reader)
        yield from reader


def read_meta(folder, chars=1500):
    keys, titles, texts = [], [], []
    for _, key, title, body in _rows(folder / "item_meta.gz"):
        keys.append(key)
        titles.append(title.strip())
        texts.append(body.strip()[:chars])
    assert len(set(keys)) == len(keys)
    return {key: i for i, key in enumerate(keys)}, titles, texts


def read_ratings(folder, index, *, test=False):
    """Индексы общие для всех частей. В CSR храним -1 для 0, +1 для 1 и 0 для пропуска."""
    users, pointers = [], [0]
    items, values = array("i"), array("b")
    for row in _rows(folder / "user_ratings.gz"):
        users.append(row[1])
        ratings = json.loads(row[3 if test else 2].replace("'", '"'))
        items.extend(map(index.__getitem__, ratings))
        values.extend(ratings.values())
        pointers.append(len(items))
    assert len(set(users)) == len(users)
    y = np.frombuffer(values, dtype=np.int8)
    assert y.min() >= 0 and y.max() <= 1
    y[y == 0] = -1
    mat = csr_matrix((y, np.frombuffer(items, dtype=np.int32), np.array(pointers, np.int32)),
                     shape=(len(users), len(index)))
    mat.sort_indices()
    return users, mat


def split_train(train, seed, fractions):
    """Перемешиваем события каждой строки, сохраняя заданные пропорции с округлением."""
    rng = np.random.default_rng(seed)
    boundaries = np.cumsum(fractions)
    assert np.isclose(boundaries[-1], 1)
    labels = np.empty(train.nnz, dtype=np.uint8)
    for a, b in zip(train.indptr[:-1], train.indptr[1:]):
        start = a
        for j, offset in enumerate(np.rint((b - a) * boundaries).astype(int)):
            labels[start:a + offset] = j
            start = a + offset
        rng.shuffle(labels[a:b])
    parts = []
    for j in range(len(fractions)):
        mask = labels == j
        ptr = np.zeros(train.shape[0] + 1, np.int32)
        # В исходных trainRatings нет пустых строк.
        assert (np.diff(train.indptr) > 0).all()
        ptr[1:] = np.add.reduceat(mask, train.indptr[:-1]).cumsum()
        parts.append(csr_matrix((train.data[mask], train.indices[mask], ptr), shape=train.shape))
    assert sum(x.nnz for x in parts) == train.nnz
    return parts


def likes(ratings):
    return (ratings > 0).astype(np.float32)


def support(ratings):
    return np.bincount(ratings.indices, minlength=ratings.shape[1])


def eligible(known, heldout, catalog):
    """Оставляем только новые положительные цели. Потери считаем последовательно."""
    targets = likes(heldout)
    total = targets.nnz
    targets.data *= catalog[targets.indices]
    targets.eliminate_zeros()
    inside = targets.nnz
    targets = targets - targets.multiply(known != 0)
    targets.eliminate_zeros()
    available = likes(known)
    anchors = np.bincount(available.tocoo().row, weights=catalog[available.indices],
                          minlength=known.shape[0]) > 0
    has_goal = np.diff(targets.indptr) > 0
    valid = anchors & has_goal
    stats = {
        "Пользователи": len(valid), "Без доступной цели": int((~has_goal).sum()),
        "С целью, без опоры": int((has_goal & ~anchors).sum()), "Оценены": int(valid.sum()),
        "Цели (1)": total, "Вне каталога": total - inside, "Уже известны": inside - targets.nnz,
        "Без опоры": targets[~anchors].nnz, "Осталось целей": targets[valid].nnz,
    }
    assert stats["Осталось целей"] == total - sum(stats[k] for k in
                                                 ("Вне каталога", "Уже известны", "Без опоры"))
    return valid, targets, stats
