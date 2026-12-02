#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ЛР 8. Хеш-таблица с отдельным цепочечным хешированием.

Реализация, верификация и экспериментальное исследование.
"""

from __future__ import annotations

import argparse
import random
import statistics
import string
import time
from typing import Callable

import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# 1. Хеш-функции для строковых ключей
# ---------------------------------------------------------------------------

P = 31  # основание полинома (простое число, близкое к размеру алфавита)


def poly_hash(key: str, mod: int) -> int:
    """Полиномиальный хеш строки по модулю mod.

    h(s) = (s[0]·P^(k-1) + s[1]·P^(k-2) + … + s[k-1]) mod mod,
    где s[i] — код символа (ord).
    Схема Горнера: h = (h * P + ord(ch)) % mod на каждом шаге.
    """
    h = 0
    for ch in key:
        h = (h * P + ord(ch)) % mod
    return h


def bad_hash(key: str, mod: int) -> int:
    """Заведомо плохая хеш-функция: только первый символ ключа."""
    return (ord(key[0]) if key else 0) % mod


# ---------------------------------------------------------------------------
# 2. Хеш-таблица с отдельными цепочками
# ---------------------------------------------------------------------------

class HashTable:
    """Хеш-таблица: бакеты — списки пар (ключ, значение).

    Инварианты (проверяются в check_invariants):
    1) каждая пара лежит в бакете с индексом hash_fn(ключ, число бакетов);
    2) сумма длин всех цепочек равна len(таблицы);
    3) ключи внутри таблицы не повторяются.
    """

    INITIAL_CAPACITY = 8

    def __init__(
        self,
        capacity: int = INITIAL_CAPACITY,
        hash_fn: Callable[[str, int], int] = poly_hash,
        max_load_factor: float = 0.75,
    ) -> None:
        self._buckets: list[list[tuple[str, object]]] = [[] for _ in range(capacity)]
        self._size = 0
        self._hash_fn = hash_fn
        # max_load_factor=float("inf") отключает rehash
        self._max_load_factor = max_load_factor

    def _bucket_index(self, key: str) -> int:
        """Индекс бакета для ключа при текущем числе бакетов."""
        return self._hash_fn(key, len(self._buckets))

    @property
    def load_factor(self) -> float:
        """Коэффициент загрузки α = размер / число бакетов."""
        return self._size / len(self._buckets)

    def put(self, key: str, value: object) -> None:
        """Вставить пару или обновить значение существующего ключа.

        После вставки нового ключа при load_factor > max_load_factor
        вызывается _rehash().
        """
        idx = self._bucket_index(key)
        bucket = self._buckets[idx]
        for i, (k, _v) in enumerate(bucket):
            if k == key:
                bucket[i] = (key, value)  # обновление
                return
        bucket.append((key, value))  # новая пара
        self._size += 1
        if self.load_factor > self._max_load_factor:
            self._rehash()

    def get(self, key: str, default: object = None) -> object:
        """Вернуть значение по ключу или default, если ключа нет."""
        idx = self._bucket_index(key)
        for k, v in self._buckets[idx]:
            if k == key:
                return v
        return default

    def delete(self, key: str) -> None:
        """Удалить ключ; если ключа нет — возбудить KeyError."""
        idx = self._bucket_index(key)
        bucket = self._buckets[idx]
        for i, (k, _v) in enumerate(bucket):
            if k == key:
                del bucket[i]
                self._size -= 1
                return
        raise KeyError(key)

    def __len__(self) -> int:
        return self._size

    def _rehash(self) -> None:
        """Удвоить число бакетов и заново распределить все пары."""
        old_buckets = self._buckets
        new_capacity = len(old_buckets) * 2
        self._buckets = [[] for _ in range(new_capacity)]
        self._size = 0
        for bucket in old_buckets:
            for key, value in bucket:
                self.put(key, value)  # put сам разложит по новым индексам

    def chain_lengths(self) -> list[int]:
        """Длины всех цепочек — сырьё для гистограммы."""
        return [len(bucket) for bucket in self._buckets]


# ---------------------------------------------------------------------------
# 3. Верификация
# ---------------------------------------------------------------------------

def check_invariants(table: HashTable) -> None:
    """Программная проверка инвариантов таблицы."""
    n_buckets = len(table._buckets)
    seen: set[str] = set()
    for i, bucket in enumerate(table._buckets):
        for key, _value in bucket:
            assert table._hash_fn(key, n_buckets) == i, (
                f"ключ {key!r} лежит не в своём бакете"
            )
            assert key not in seen, f"ключ {key!r} встречается дважды"
            seen.add(key)
    assert sum(table.chain_lengths()) == len(table), (
        "сумма длин цепочек не равна размеру таблицы"
    )


def random_keys(rng: random.Random, n: int, length: int = 8) -> list[str]:
    """n различных случайных строковых ключей фиксированной длины."""
    keys: set[str] = set()
    while len(keys) < n:
        keys.add("".join(rng.choice(string.ascii_lowercase) for _ in range(length)))
    return list(keys)


def self_check() -> None:
    """Граничные и типовые случаи + сверка поведения с эталоном dict."""
    t = HashTable()
    assert len(t) == 0
    assert t.get("нет") is None

    t.put("a", 1)
    t.put("a", 2)  # обновление, а не дубликат
    assert len(t) == 1 and t.get("a") == 2

    t.delete("a")
    assert len(t) == 0
    try:
        t.delete("a")
        raise AssertionError("delete отсутствующего ключа обязан дать KeyError")
    except KeyError:
        pass

    # rehash: после массовой вставки α не превышает порога, ключи не теряются
    t = HashTable()
    rng = random.Random(0)
    for key in random_keys(rng, 100):
        t.put(key, 0)
    assert len(t) == 100 and t.load_factor <= t._max_load_factor
    check_invariants(t)

    # сверка с dict на последовательности случайных операций
    t, etalon = HashTable(), {}
    keys = random_keys(rng, 40)
    for _ in range(2000):
        key, op = rng.choice(keys), rng.random()
        if op < 0.5:
            value = rng.randint(0, 999)
            t.put(key, value)
            etalon[key] = value
        elif op < 0.8:
            assert t.get(key, -1) == etalon.get(key, -1)
        elif key in etalon:
            t.delete(key)
            del etalon[key]
        assert len(t) == len(etalon)
        check_invariants(t)
    print("self_check: OK")


# ---------------------------------------------------------------------------
# 4. Эксперимент: гистограмма длин цепочек
# ---------------------------------------------------------------------------

def chain_length_experiment(seed: int, n_keys: int = 2000, capacity: int = 512) -> None:
    """Распределение длин цепочек: poly_hash против bad_hash."""
    rng = random.Random(seed)
    keys = random_keys(rng, n_keys)
    results = {}
    for name, fn in [("poly_hash", poly_hash), ("bad_hash", bad_hash)]:
        table = HashTable(
            capacity=capacity, hash_fn=fn, max_load_factor=float("inf")
        )
        for key in keys:
            table.put(key, 0)
        check_invariants(table)
        lengths = table.chain_lengths()
        results[name] = lengths
        print(
            f"{name}: max цепочка = {max(lengths)}, "
            f"пустых бакетов = {lengths.count(0)} из {capacity}"
        )

    # Гистограммы
    for name, lengths in results.items():
        plt.figure(figsize=(8, 5))
        plt.hist(lengths, bins=range(0, max(lengths) + 2), align="left",
                 edgecolor="black", alpha=0.7)
        plt.title(f"Распределение длин цепочек: {name}")
        plt.xlabel("Длина цепочки")
        plt.ylabel("Число бакетов")
        plt.grid(True, alpha=0.3)
        plt.savefig(f"lab08_hist_{name}.png", dpi=120, bbox_inches="tight")
        plt.close()
    print("Гистограммы сохранены: lab08_hist_poly_hash.png, lab08_hist_bad_hash.png")


# ---------------------------------------------------------------------------
# 5. Бенчмарк: среднее время операций от α
# ---------------------------------------------------------------------------

ALPHAS = [0.1, 0.25, 0.5, 0.75, 1.0, 2.0]
CAPACITY = 4096
N_PROBES = 1000
REPEATS = 5


def bench(fn: Callable[[], None]) -> float:
    """Медиана времени выполнения fn() по REPEATS запускам, с прогревом."""
    fn()  # прогрев
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def run_benchmarks(seed: int) -> None:
    """Среднее время get и put при разных α + сравнение с dict."""
    rng = random.Random(seed)
    print("\nсреднее время операций, мкс/операция:")
    print(f"{'α':>5} | {'get HashTable':>14} {'get dict':>10} | "
          f"{'put HashTable':>14} {'put dict':>10}")
    print("-" * 65)

    for alpha in ALPHAS:
        n = int(CAPACITY * alpha)
        keys = random_keys(rng, n)

        table = HashTable(capacity=CAPACITY, max_load_factor=float("inf"))
        etalon: dict[str, int] = {}
        for key in keys:
            table.put(key, 0)
            etalon[key] = 0

        probes = [rng.choice(keys) for _ in range(N_PROBES)]

        def probe_table() -> None:
            for key in probes:
                table.get(key)

        def probe_dict() -> None:
            for key in probes:
                etalon.get(key)

        # put (обновление существующих ключей)
        new_values = {key: i for i, key in enumerate(probes)}

        def put_table() -> None:
            for key, val in new_values.items():
                table.put(key, val)

        def put_dict() -> None:
            for key, val in new_values.items():
                etalon[key] = val

        t_get_table = bench(probe_table) / N_PROBES * 1e6
        t_get_dict = bench(probe_dict) / N_PROBES * 1e6
        t_put_table = bench(put_table) / len(new_values) * 1e6
        t_put_dict = bench(put_dict) / len(new_values) * 1e6

        print(
            f"{alpha:>5} | {t_get_table:>14.3f} {t_get_dict:>10.3f} | "
            f"{t_put_table:>14.3f} {t_put_dict:>10.3f}"
        )

    # График «время get от α»
    # (собираем данные ещё раз для графика)
    get_times_table: list[float] = []
    get_times_dict: list[float] = []
    for alpha in ALPHAS:
        n = int(CAPACITY * alpha)
        keys = random_keys(rng, n)
        table = HashTable(capacity=CAPACITY, max_load_factor=float("inf"))
        etalon = {}
        for key in keys:
            table.put(key, 0)
            etalon[key] = 0
        probes = [rng.choice(keys) for _ in range(N_PROBES)]

        def probe_table() -> None:
            for key in probes:
                table.get(key)

        def probe_dict() -> None:
            for key in probes:
                etalon.get(key)

        get_times_table.append(bench(probe_table) / N_PROBES * 1e6)
        get_times_dict.append(bench(probe_dict) / N_PROBES * 1e6)

    plt.figure(figsize=(8, 5))
    plt.plot(ALPHAS, get_times_table, marker="o", label="HashTable (свой код)")
    plt.plot(ALPHAS, get_times_dict, marker="s", label="dict (встроенный)")
    plt.title("Среднее время get от коэффициента загрузки α")
    plt.xlabel("α (коэффициент загрузки)")
    plt.ylabel("Время, мкс/операция")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.savefig("lab08_get_vs_alpha.png", dpi=120, bbox_inches="tight")
    plt.close()
    print("График сохранён: lab08_get_vs_alpha.png")


# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", type=int, required=True, help="номер варианта")
    args = ap.parse_args()
    seed = 30 + args.variant
    random.seed(seed)

    self_check()
    chain_length_experiment(seed)
    run_benchmarks(seed)


if __name__ == "__main__":
    main()