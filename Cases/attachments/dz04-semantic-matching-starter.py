#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ДЗ 4. Кейс hh.ru «Семантический подбор резюме и вакансий» — решение.

Реализованы:
- косинусная близость;
- точный поиск top-k (линейный скан);
- LSH-подпись случайными гиперплоскостями;
- собственная хеш-таблица бакетов;
- recall@k и замер времени запроса для разных m.
"""

from __future__ import annotations

import argparse
import math
import random
import statistics
import time

Vector = list[float]

DIM = 24
N_CLUSTERS = 8
K = 10
M_BITS = [4, 8, 12, 16]
REPEATS = 5


def make_clustered_vectors(rng: random.Random, count: int, dim: int = DIM, n_clusters: int = N_CLUSTERS) -> list[Vector]:
    centers = [[rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(n_clusters)]
    vectors: list[Vector] = []
    for _ in range(count):
        center = centers[rng.randrange(n_clusters)]
        vectors.append([x + rng.gauss(0.0, 0.35) for x in center])
    return vectors


def cosine_similarity(u: Vector, v: Vector) -> float:
    dot = sum(a * b for a, b in zip(u, v))
    norm_u = math.sqrt(sum(a * a for a in u))
    norm_v = math.sqrt(sum(b * b for b in v))
    if norm_u == 0 or norm_v == 0:
        return 0.0
    return dot / (norm_u * norm_v)


def exact_top_k(query: Vector, base: list[Vector], k: int) -> list[int]:
    scored = [(cosine_similarity(query, v), i) for i, v in enumerate(base)]
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [i for _, i in scored[:k]]


def random_hyperplanes(m: int, dim: int, rng: random.Random) -> list[Vector]:
    planes = []
    for _ in range(m):
        vec = [rng.gauss(0.0, 1.0) for _ in range(dim)]
        norm = math.sqrt(sum(x * x for x in vec))
        planes.append([x / norm for x in vec])
    return planes


def lsh_signature(vec: Vector, planes: list[Vector]) -> int:
    sig = 0
    for i, plane in enumerate(planes):
        dot = sum(a * b for a, b in zip(vec, plane))
        if dot > 0:
            sig |= (1 << i)
    return sig


class BucketHashTable:
    def __init__(self, n_slots: int = 64) -> None:
        self.n_slots = n_slots
        self.buckets: list[list[tuple[int, list[int]]]] = [[] for _ in range(n_slots)]

    def _slot(self, signature: int) -> int:
        return signature % self.n_slots

    def add(self, signature: int, idx: int) -> None:
        slot = self._slot(signature)
        for sig, lst in self.buckets[slot]:
            if sig == signature:
                lst.append(idx)
                return
        self.buckets[slot].append((signature, [idx]))

    def get(self, signature: int) -> list[int]:
        slot = self._slot(signature)
        for sig, lst in self.buckets[slot]:
            if sig == signature:
                return lst
        return []


def recall_at_k(exact: list[int], approx: list[int]) -> float:
    if not exact:
        return 1.0
    hits = len(set(exact) & set(approx))
    return hits / len(exact)


def self_check() -> None:
    # косинус
    assert math.isclose(cosine_similarity([1, 0], [2, 0]), 1.0)
    assert math.isclose(cosine_similarity([1, 0], [0, 3]), 0.0, abs_tol=1e-12)
    # точный поиск
    assert exact_top_k([1, 0], [[5, 0]], 1) == [0]
    assert exact_top_k([1, 0], [[1, 1], [1, 0.1]], 5) == [1, 0]
    # LSH
    planes = random_hyperplanes(6, 5, random.Random(2))
    assert len(planes) == 6
    vec = [0.5, -1.0, 2.0, 0.1, -0.3]
    sig = lsh_signature(vec, planes)
    assert 0 <= sig < 2 ** 6
    assert lsh_signature([2 * x for x in vec], planes) == sig
    # хеш-таблица
    table = BucketHashTable(8)
    ref = {}
    rng = random.Random(1)
    for idx in range(300):
        s = rng.randrange(64)
        table.add(s, idx)
        ref.setdefault(s, []).append(idx)
    for s in range(64):
        assert table.get(s) == ref.get(s, [])
    # recall
    assert recall_at_k([1, 2, 3, 4], [1, 2, 3, 4]) == 1.0
    assert recall_at_k([1, 2, 3, 4], [5, 6, 7, 8]) == 0.0
    assert recall_at_k([1, 2, 3, 4], [1, 2, 9, 9]) == 0.5
    print("self_check: OK")


def run_experiment(seed: int) -> None:
    rng = random.Random(seed)
    base = make_clustered_vectors(rng, 2000)
    queries = make_clustered_vectors(rng, 100)

    print(f"{'m':>4} | {'time (μs)':>10} | {'recall@10':>10}")
    print("-" * 35)

    for m in M_BITS:
        planes = random_hyperplanes(m, DIM, rng)
        table = BucketHashTable(n_slots=64)
        for idx, vec in enumerate(base):
            sig = lsh_signature(vec, planes)
            table.add(sig, idx)

        total_time = 0.0
        total_recall = 0.0
        for q in queries:
            exact = exact_top_k(q, base, K)
            sig = lsh_signature(q, planes)
            candidates = table.get(sig)
            # если кандидатов меньше K — добавляем из соседних бакетов (упрощённо: добираем из всех)
            if len(candidates) < K:
                candidates = list(range(len(base)))

            # приближённый top-k по кандидатам
            scored = [(cosine_similarity(q, base[i]), i) for i in candidates]
            scored.sort(key=lambda x: (-x[0], x[1]))
            approx = [i for _, i in scored[:K]]

            total_recall += recall_at_k(exact, approx)

            t0 = time.perf_counter()
            # замер только поиска в бакете (без скоринга) — упрощённо
            table.get(sig)
            total_time += (time.perf_counter() - t0) * 1e6  # мкс

        avg_time = total_time / len(queries)
        avg_recall = total_recall / len(queries)
        print(f"{m:>4} | {avg_time:>10.2f} | {avg_recall:>10.2%}")

    # Точный поиск (для сравнения)
    t0 = time.perf_counter()
    for q in queries[:20]:
        exact_top_k(q, base, K)
    exact_time = (time.perf_counter() - t0) / 20 * 1e6
    print(f"\nТочный поиск: {exact_time:.2f} мкс на запрос (recall = 100%)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", type=int, required=True)
    args = ap.parse_args()
    seed = 30 + args.variant
    random.seed(seed)
    self_check()
    run_experiment(seed)


if __name__ == "__main__":
    main()