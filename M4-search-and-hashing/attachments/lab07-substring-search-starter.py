#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ЛР 7. Сравнительный анализ КМП, Рабина–Карпа и Бойера–Мура.

Реализация алгоритмов поиска подстрок, верификация и бенчмарки.
"""

from __future__ import annotations

import argparse
import random
import statistics
import time
from typing import Callable


# 1. Алгоритмы поиска подстрок

def naive_search(text: str, pattern: str) -> tuple[list[int], int]:
    """Наивный поиск. Сложность: O(n * m). Эталон для сверки."""
    n, m = len(text), len(pattern)
    if m == 0:
        return [], 0
    occurrences = []
    comparisons = 0
    for i in range(n - m + 1):
        j = 0
        while j < m:
            comparisons += 1
            if text[i + j] != pattern[j]:
                break
            j += 1
        if j == m:
            occurrences.append(i)
    return occurrences, comparisons


def prefix_function(pattern: str) -> list[int]:
    """Префикс-функция шаблона. Сложность: O(m)."""
    m = len(pattern)
    pi = [0] * m
    j = 0
    for i in range(1, m):
        while j > 0 and pattern[i] != pattern[j]:
            j = pi[j - 1]
        if pattern[i] == pattern[j]:
            j += 1
        pi[i] = j
    return pi


def kmp_search(text: str, pattern: str) -> tuple[list[int], int]:
    """Поиск Кнута–Морриса–Пратта. Сложность: O(n + m)."""
    n, m = len(text), len(pattern)
    if m == 0:
        return [], 0
    pi = prefix_function(pattern)
    occurrences = []
    comparisons = 0
    j = 0
    for i in range(n):
        while j > 0 and text[i] != pattern[j]:
            comparisons += 1
            j = pi[j - 1]
        comparisons += 1
        if text[i] == pattern[j]:
            j += 1
        if j == m:
            occurrences.append(i - m + 1)
            j = pi[j - 1]  # продолжаем поиск для перекрывающихся вхождений
    return occurrences, comparisons


def rabin_karp_search(text: str, pattern: str, base: int = 256,
                       mod: int = 1_000_000_007) -> tuple[list[int], int]:
    """Поиск Рабина–Карпа. Средняя сложность: O(n + m), худшая: O(n * m)."""
    n, m = len(text), len(pattern)
    if m == 0:
        return [], 0
    if m > n:
        return [], 0

    comparisons = 0
    # Вычисляем хеш шаблона и первого окна текста
    pattern_hash = 0
    window_hash = 0
    h = 1
    for _ in range(m - 1):
        h = (h * base) % mod
    for i in range(m):
        pattern_hash = (base * pattern_hash + ord(pattern[i])) % mod
        window_hash = (base * window_hash + ord(text[i])) % mod

    occurrences = []
    for i in range(n - m + 1):
        if pattern_hash == window_hash:
            # Проверяем посимвольно (защита от коллизий)
            match = True
            for k in range(m):
                comparisons += 1
                if text[i + k] != pattern[k]:
                    match = False
                    break
            if match:
                occurrences.append(i)
        # Пересчитываем хеш для следующего окна
        if i < n - m:
            window_hash = (base * (window_hash - ord(text[i]) * h) + ord(text[i + m])) % mod
            if window_hash < 0:
                window_hash += mod
    return occurrences, comparisons


def bad_char_table(pattern: str) -> dict[str, int]:
    """Таблица плохого символа: индекс последнего вхождения символа в шаблон."""
    table = {}
    for i, ch in enumerate(pattern):
        table[ch] = i
    return table


def good_suffix_table(pattern: str) -> list[int]:
    """Таблица хорошего суффикса (упрощённая версия для эвристики)."""
    m = len(pattern)
    # Для простоты используем стандартную реализацию через префикс-функцию
    # от перевёрнутого шаблона, но для сдвига по хорошему суффиксу
    # достаточно и более простой эвристики. Здесь — классическая таблица.
    shift = [0] * (m + 1)
    border = [0] * (m + 1)
    i, j = m, m + 1
    border[i] = j
    while i > 0:
        while j <= m and pattern[i - 1] != pattern[j - 1]:
            if shift[j] == 0:
                shift[j] = j - i
            j = border[j]
        i -= 1
        j -= 1
        border[i] = j
    # Вторая фаза
    j = border[0]
    for i in range(m + 1):
        if shift[i] == 0:
            shift[i] = j
        if i == j:
            j = border[j]
    return shift


def boyer_moore_search(text: str, pattern: str) -> tuple[list[int], int]:
    """Поиск Бойера–Мура с эвристиками плохого символа и хорошего суффикса."""
    n, m = len(text), len(pattern)
    if m == 0:
        return [], 0
    if m > n:
        return [], 0

    bad_char = bad_char_table(pattern)
    good_suffix = good_suffix_table(pattern)

    occurrences = []
    comparisons = 0
    shift = 0
    while shift <= n - m:
        j = m - 1
        while j >= 0:
            comparisons += 1
            if text[shift + j] != pattern[j]:
                break
            j -= 1
        if j < 0:
            occurrences.append(shift)
            shift += good_suffix[0]
        else:
            bad_char_shift = j - bad_char.get(text[shift + j], -1)
            good_suffix_shift = good_suffix[j + 1]
            shift += max(1, bad_char_shift, good_suffix_shift)
    return occurrences, comparisons


# ===================================================================
# 2. Верификация
# ===================================================================

def reference_occurrences(text: str, pattern: str) -> list[int]:
    """Эталон: все вхождения через str.find с шагом 1."""
    if not pattern:
        return []
    result = []
    pos = text.find(pattern)
    while pos != -1:
        result.append(pos)
        pos = text.find(pattern, pos + 1)
    return result


def self_check() -> None:
    """Граничные случаи и сверка с эталоном."""
    assert reference_occurrences("aaaa", "aa") == [0, 1, 2]
    assert reference_occurrences("abc", "abcd") == []

    assert prefix_function("abcabcd") == [0, 0, 0, 1, 2, 3, 0]
    assert prefix_function("aabaaab") == [0, 1, 0, 1, 2, 2, 3]

    algorithms = [naive_search, kmp_search, rabin_karp_search, boyer_moore_search]
    for search in algorithms:
        name = search.__name__
        occ, _ = search("aaaa", "aa")
        assert occ == [0, 1, 2], f"{name}: перекрывающиеся вхождения теряются"
        occ, _ = search("abc", "abc")
        assert occ == [0], f"{name}: шаблон, равный тексту"
        occ, _ = search("abc", "abcd")
        assert occ == [], f"{name}: шаблон длиннее текста"
        occ, _ = search("", "a")
        assert occ == [], f"{name}: пустой текст"
        occ, _ = search("abc", "")
        assert occ == [], f"{name}: пустой шаблон"

    rng = random.Random(0)
    for _ in range(300):
        text = "".join(rng.choice("ab") for _ in range(rng.randint(1, 60)))
        pattern = "".join(rng.choice("ab") for _ in range(rng.randint(1, 5)))
        expected = reference_occurrences(text, pattern)
        for search in algorithms:
            occ, comparisons = search(text, pattern)
            assert occ == expected, (
                f"{search.__name__}: text={text!r}, pattern={pattern!r}, "
                f"получено {occ}, ожидалось {expected}"
            )
            assert comparisons >= 0
    print("self_check: OK")


# ===================================================================
# 3. Данные и бенчмарк
# ===================================================================

TEXT_SIZE = 100_000
PATTERN_LENGTHS = [4, 16, 64]
REPEATS = 5

LEXICON = [
    "data", "search", "pattern", "index", "hash", "log", "event",
    "system", "error", "server", "signal", "buffer", "stream",
    "packet", "record",
]


def make_small_alphabet_text(rng: random.Random, length: int) -> str:
    return "".join(rng.choice("ab") for _ in range(length))


def make_natural_text(rng: random.Random, length: int) -> str:
    words = []
    total = 0
    while total < length:
        word = rng.choice(LEXICON)
        words.append(word)
        total += len(word) + 1
    return " ".join(words)[:length]


def plant_pattern(rng: random.Random, text: str, pattern: str, count: int) -> str:
    chars = list(text)
    for _ in range(count):
        pos = rng.randrange(0, len(chars) - len(pattern) + 1)
        chars[pos:pos + len(pattern)] = pattern
    return "".join(chars)


def bench(search: Callable, text: str, pattern: str) -> float:
    search(text, pattern)  # прогрев
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        search(text, pattern)
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def run_benchmarks(seed: int) -> None:
    rng = random.Random(seed)
    texts = {
        "малый алфавит (ab)": make_small_alphabet_text(rng, TEXT_SIZE),
        "естественно-подобный": make_natural_text(rng, TEXT_SIZE),
    }
    algorithms = [
        ("наивный", naive_search),
        ("КМП", kmp_search),
        ("Рабин–Карп", rabin_karp_search),
        ("Бойер–Мур", boyer_moore_search),
    ]

    for text_name, text in texts.items():
        print(f"\n--- Текст: {text_name} ---")
        for m in PATTERN_LENGTHS:
            start = rng.randrange(0, len(text) - m + 1)
            pattern = text[start:start + m]
            sample = plant_pattern(rng, text, pattern, 5)
            print(f"\n  |P| = {m}")
            for name, search in algorithms:
                occurrences, comparisons = search(sample, pattern)
                t = bench(search, sample, pattern)
                print(f"    {name:<12} вхождений = {len(occurrences):>5} "
                      f"сравнений = {comparisons:>10} t = {t:.6f} c")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", type=int, required=True)
    args = ap.parse_args()

    seed = 30 + args.variant
    print(f"Вариант {args.variant}, seed = {seed}")

    self_check()
    run_benchmarks(seed)


if __name__ == "__main__":
    main()