#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ДЗ 4. Кейс hh.ru «Семантический подбор резюме и вакансий».
Полная реализация: точный поиск, LSH с собственной хеш-таблицей,
бенчмарк, recall@k, анализ сложности.
"""

from __future__ import annotations
import argparse
import math
import random
import statistics
import time
import os
import json
from typing import List, Tuple, Optional

Vector = List[float]

# ---------------------------------------------------------------------------
# 0. Параметры
# ---------------------------------------------------------------------------
DIM = 24                 # размерность векторов (в данных варианта: 16–32)
N_CLUSTERS = 8           # число кластеров-«профессий»
K = 10                   # k ближайших вакансий
M_BITS = [4, 8, 12, 16]  # число гиперплоскостей (бит подписи)
REPEATS = 5              # повторов на замер


# ---------------------------------------------------------------------------
# 1. Точный поиск: косинусная близость и линейный скан
# ---------------------------------------------------------------------------
def cosine_similarity(u: Vector, v: Vector) -> float:
    """
    Косинусная близость ненулевых векторов u и v.
    Сложность: O(dim) — два прохода по координатам (скалярное произведение и нормы).
    """
    dot = 0.0
    norm_u_sq = 0.0
    norm_v_sq = 0.0
    for x, y in zip(u, v):
        dot += x * y
        norm_u_sq += x * x
        norm_v_sq += y * y
    return dot / (math.sqrt(norm_u_sq) * math.sqrt(norm_v_sq))


def exact_top_k(query: Vector, base: List[Vector], k: int) -> List[int]:
    """
    Линейный скан: индексы k ближайших к query векторов base.
    Порядок — по убыванию косинусной близости; при равенстве — меньший индекс.
    Если k больше размера базы — вернуть все индексы.

    Сложность: O(N * dim), где N = len(base). Дополнительная память O(k) для
    хранения текущих лучших индексов (или O(N) при сортировке всех результатов).
    """
    if not base:
        return []
    k = min(k, len(base))
    # Сохраняем пары (similarity, index)
    scored: List[Tuple[float, int]] = []
    for idx, vec in enumerate(base):
        sim = cosine_similarity(query, vec)
        scored.append((sim, idx))
    # Сортируем по убыванию близости, при равенстве — по возрастанию индекса
    scored.sort(key=lambda p: (-p[0], p[1]))
    return [idx for _, idx in scored[:k]]


# ---------------------------------------------------------------------------
# 2. Ускорение: LSH-подпись случайными гиперплоскостями
# ---------------------------------------------------------------------------
def random_hyperplanes(m: int, dim: int, rng: random.Random) -> List[Vector]:
    """m случайных гиперплоскостей: нормали размерности dim (гауссовы координаты)."""
    return [[rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(m)]


def lsh_signature(v: Vector, planes: List[Vector]) -> int:
    """
    LSH-подпись вектора: целое из m бит.
    Бит i равен 1, если скалярное произведение v с i-й гиперплоскостью
    неотрицательно, иначе 0. Подпись не зависит от масштаба вектора.

    Сложность: O(m * dim) — m скалярных произведений.
    """
    sig = 0
    for i, plane in enumerate(planes):
        dot = sum(x * y for x, y in zip(v, plane))
        if dot >= 0:
            sig |= (1 << i)
    return sig


class BucketHashTable:
    """
    Хеш-таблица «подпись -> список индексов векторов», метод цепочек.
    Собственная реализация. Готовые ассоциативные контейнеры (dict) для
    хранения бакетов не используются.
    """

    def __init__(self, n_slots: int = 1024) -> None:
        # Каждый слот — цепочка пар (подпись, список индексов).
        self._slots: List[List[Tuple[int, List[int]]]] = [[] for _ in range(n_slots)]
        self._n_slots = n_slots

    def _slot_index(self, signature: int) -> int:
        """
        Номер слота для подписи (хеш-функция).
        Сложность: O(1) — остаток от деления.
        """
        return signature % self._n_slots

    def add(self, signature: int, index: int) -> None:
        """
        Добавить индекс вектора в бакет его подписи.
        Сложность: в среднем O(1) при малой длине цепочки; в худшем O(L),
        где L — число коллизий в слоте.
        """
        slot_idx = self._slot_index(signature)
        chain = self._slots[slot_idx]
        for sig, indices in chain:
            if sig == signature:
                indices.append(index)
                return
        chain.append((signature, [index]))

    def get(self, signature: int) -> List[int]:
        """Список индексов бакета подписи; пустой список, если бакета нет."""
        slot_idx = self._slot_index(signature)
        for sig, indices in self._slots[slot_idx]:
            if sig == signature:
                return indices
        return []


def lsh_top_k(
    query: Vector,
    base: List[Vector],
    k: int,
    planes: List[Vector],
    table: BucketHashTable,
) -> List[int]:
    """
    Приближённый поиск: кандидаты — бакет подписи запроса, далее точный отбор.
    Если кандидатов меньше k — вернуть всех найденных.

    Сложность запроса: O(m*dim + B*dim), где B — ожидаемый размер бакета.
    При равномерном распределении B ≈ N / 2^m.
    """
    sig = lsh_signature(query, planes)
    candidate_ids = table.get(sig)
    if not candidate_ids:
        return []
    candidates = [base[i] for i in candidate_ids]
    local_top = exact_top_k(query, candidates, k)
    return [candidate_ids[i] for i in local_top]


def recall_at_k(exact_ids: List[int], approx_ids: List[int]) -> float:
    """
    Доля точных top-k ответов, найденных приближённым поиском (0.0–1.0).

    Сложность: O(k) при использовании множеств (или O(k log k) при сортировке).
    """
    if not exact_ids:
        return 1.0
    exact_set = set(exact_ids)
    approx_set = set(approx_ids)
    return len(exact_set & approx_set) / len(exact_set)


# ---------------------------------------------------------------------------
# 3. Репрезентативные тесты и сверка с эталоном
# ---------------------------------------------------------------------------
def _reference_cosine(u: Vector, v: Vector) -> float:
    """Эталон из стандартной библиотеки: косинус через math.fsum и math.sqrt."""
    dot = math.fsum(x * y for x, y in zip(u, v))
    norm_u = math.sqrt(math.fsum(x * x for x in u))
    norm_v = math.sqrt(math.fsum(y * y for y in v))
    return dot / (norm_u * norm_v)


def _reference_top_k(query: Vector, base: List[Vector], k: int) -> List[int]:
    """Эталон точного поиска: sorted() по убыванию косинуса, при равенстве — индекс."""
    order = sorted(
        range(len(base)),
        key=lambda i: (-_reference_cosine(query, base[i]), i),
    )
    return order[:k]


def self_check() -> None:
    """Граничные и типовые случаи + сверка с эталонами."""
    # Косинусная близость: сонаправленные, ортогональные, противоположные
    assert math.isclose(cosine_similarity([1.0, 0.0], [2.0, 0.0]), 1.0)
    assert math.isclose(cosine_similarity([1.0, 0.0], [0.0, 3.0]), 0.0, abs_tol=1e-12)
    assert math.isclose(cosine_similarity([1.0, 2.0], [-1.0, -2.0]), -1.0)

    # Точный поиск: граничные случаи
    assert exact_top_k([1.0, 0.0], [[5.0, 0.0]], 1) == [0]          # база из одного
    assert exact_top_k([1.0, 0.0], [[1.0, 1.0], [1.0, 0.1]], 5) == [1, 0]  # k > базы

    # Точный поиск: сверка с эталоном sorted()+math на случайных входах
    rng = random.Random(0)
    for _ in range(200):
        base = [[rng.gauss(0.0, 1.0) for _ in range(5)] for _ in range(rng.randint(1, 40))]
        query = [rng.gauss(0.0, 1.0) for _ in range(5)]
        k = rng.randint(1, len(base) + 2)
        assert exact_top_k(query, base, k) == _reference_top_k(query, base, k)

    # LSH-подпись: диапазон и инвариантность к масштабу
    planes = random_hyperplanes(6, 5, random.Random(2))
    assert len(planes) == 6 and all(len(p) == 5 for p in planes)
    vec = [0.5, -1.0, 2.0, 0.1, -0.3]
    sig = lsh_signature(vec, planes)
    assert 0 <= sig < 2 ** 6
    assert lsh_signature([2.0 * x for x in vec], planes) == sig

    # Собственная хеш-таблица против эталона dict (мало слотов => коллизии)
    table = BucketHashTable(n_slots=8)
    reference: dict[int, list[int]] = {}
    rng = random.Random(1)
    for idx in range(300):
        signature = rng.randrange(64)
        table.add(signature, idx)
        reference.setdefault(signature, []).append(idx)
    for signature in range(64):
        assert table.get(signature) == reference.get(signature, [])

    # recall@k: полное совпадение, пустое пересечение, половина
    assert recall_at_k([1, 2, 3, 4], [1, 2, 3, 4]) == 1.0
    assert recall_at_k([1, 2, 3, 4], [5, 6, 7, 8]) == 0.0
    assert recall_at_k([1, 2, 3, 4], [1, 2, 9, 9]) == 0.5

    print("self_check: OK")


# ---------------------------------------------------------------------------
# 4. Эксперимент: время запроса и recall@k при разных m
# ---------------------------------------------------------------------------
def bench_per_query(fn, queries: List[Vector]) -> float:
    """Медиана времени одного запроса по REPEATS прогонам серии, с прогревом."""
    fn(queries[0])  # прогрев — не учитывается
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        for q in queries:
            fn(q)
        times.append((time.perf_counter() - t0) / len(queries))
    return statistics.median(times)


def make_clustered_vectors(rng: random.Random, count: int, dim: int = DIM,
                           n_clusters: int = N_CLUSTERS) -> List[Vector]:
    """Отладочные псевдо-эмбеддинги: центр случайной «профессии» + гауссов шум."""
    centers = [[rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(n_clusters)]
    vectors: List[Vector] = []
    for _ in range(count):
        center = centers[rng.randrange(n_clusters)]
        vectors.append([x + rng.gauss(0.0, 0.35) for x in center])
    return vectors


def load_variant_data(variant: int) -> Optional[Tuple[List[Vector], List[Vector], List[List[int]]]]:
    """
    Загружает данные из папки data/generated (формат, который выдает generate_data.py).
    Векторы лежат в CSV, эталонные ответы — в JSON.
    """
    base_dir = os.path.join("data", "generated")
    vac_path = os.path.join(base_dir, "embeddings_vacancies.csv")
    res_path = os.path.join(base_dir, "embeddings_resumes.csv")
    gt_path = os.path.join(base_dir, "embeddings_ground_truth.json")

    if not (os.path.exists(vac_path) and os.path.exists(res_path)):
        return None

    def read_csv_vectors(path: str) -> List[Vector]:
        vectors = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line: continue
                parts = line.split(',')
                try:
                    # Пытаемся прочитать все колонки как числа
                    vec = [float(x) for x in parts]
                    vectors.append(vec)
                except ValueError:
                    # Если есть колонка с ID (строка), пропускаем её
                    try:
                        vec = [float(x) for x in parts[1:]]
                        if vec: vectors.append(vec)
                    except ValueError:
                        continue  # Пропускаем заголовок таблицы
        return vectors

    vacancies = read_csv_vectors(vac_path)
    resumes = read_csv_vectors(res_path)

    ground_truth = None
    if os.path.exists(gt_path):
        with open(gt_path, "r", encoding="utf-8") as f:
            ground_truth = json.load(f)
            
    return vacancies, resumes, ground_truth


def run_experiment(seed: int, variant: int) -> None:
    data = load_variant_data(variant)
    if data is not None:
        vacancies, resumes, ground_truth = data
        print(f"Используются данные варианта {variant} из файлов (data/generated).")
    else:
        rng = random.Random(seed)
        vacancies = make_clustered_vectors(rng, 5_000)
        resumes = make_clustered_vectors(rng, 100)
        ground_truth = None
        print("Файлы варианта не найдены. Используется встроенный генератор.")

    dim = len(vacancies[0])

    # Точный поиск — эталон полноты
    exact_answers = [exact_top_k(q, vacancies, K) for q in resumes]

    # --- ОБРАБОТКА ФАЙЛА-ОТВЕТА (GROUND TRUTH) ---
    if ground_truth is not None:
        # Если это словарь, берем только его значения (списки индексов)
        raw_gt = list(ground_truth.values()) if isinstance(ground_truth, dict) else ground_truth
        
        # Очищаем от мусора и приводим к целым числам
        gt_clean = []
        for item in raw_gt:
            if isinstance(item, list):
                gt_clean.append([int(x) for x in item if str(x).isdigit()])
            else:
                gt_clean.append([])
                
        # Проверяем, что точный поиск находит хотя бы что-то из эталона
        match_count = 0
        for i, rel_indices in enumerate(gt_clean):
            if not rel_indices:
                continue
            if set(rel_indices) & set(exact_answers[i]):
                match_count += 1
                
        print(f"Верификация по файлу-ответу: найдено совпадений с эталоном для {match_count} из {len(resumes)} резюме.")

    # Замер точного поиска
    t_exact = bench_per_query(lambda q: exact_top_k(q, vacancies, K), resumes)
    print(f"\n{'Метод':<20} {'t, мс/запрос':>14} {'recall@10':>12}")
    print("-" * 50)
    print(f"{'линейный скан':<20} {t_exact * 1e3:14.3f} {1.0:12.3f}")

    results = []
    for m in M_BITS:
        rng_lsh = random.Random(seed + m)
        planes = random_hyperplanes(m, dim, rng_lsh) 
        table = BucketHashTable(n_slots=2 ** min(m, 20))
        for j, v in enumerate(vacancies):
            table.add(lsh_signature(v, planes), j)

        t_lsh = bench_per_query(
            lambda q: lsh_top_k(q, vacancies, K, planes, table),
            resumes,
        )
        recalls = [
            recall_at_k(exact_answers[i], lsh_top_k(q, vacancies, K, planes, table))
            for i, q in enumerate(resumes)
        ]
        avg_recall = statistics.fmean(recalls)
        results.append((m, t_lsh, avg_recall))
        print(f"LSH m = {m:<2}           {t_lsh * 1e3:14.3f} {avg_recall:12.3f}")

    # Сохранение результатов для отчёта
    with open("experiment_results.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "exact_time_ms": t_exact * 1e3,
                "lsh_results": [
                    {"m": m, "time_ms": t * 1e3, "recall": r}
                    for m, t, r in results
                ],
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print("\nРезультаты сохранены в experiment_results.json")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", type=int, required=True, help="номер варианта")
    args = ap.parse_args()
    seed = 30 + args.variant
    random.seed(seed)
    self_check()
    run_experiment(seed, args.variant)


if __name__ == "__main__":
    main()