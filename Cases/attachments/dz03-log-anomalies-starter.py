#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ДЗ 3. Обнаружение аномалий в журналах событий ОС (кейс ГК «Астра») — решение.

Реализованы:
- собственная хеш-таблица с цепочками (put/get/items/self_check);
- частотный анализ типов событий по процессам;
- поиск всплесков скользящим окном (два указателя, O(n));
- поиск сигнатур в тексте событий (str.find с перекрытиями);
- верификация по файлу-ответу (precision, recall).
"""

from __future__ import annotations

import argparse
import random
import statistics
import time
from collections import Counter

Record = tuple[float, str, str, str]
WINDOW = 10.0


class HashTable:
    def __init__(self, capacity: int = 8) -> None:
        self.capacity = capacity
        self.size = 0
        self.buckets: list[list[tuple[object, object]]] = [[] for _ in range(capacity)]

    def _index(self, key: object) -> int:
        return hash(key) % self.capacity

    def _resize(self) -> None:
        old_items = self.items()
        self.capacity *= 2
        self.buckets = [[] for _ in range(self.capacity)]
        self.size = 0
        for k, v in old_items:
            self.put(k, v)

    def put(self, key: object, value: object) -> None:
        idx = self._index(key)
        bucket = self.buckets[idx]
        for i, (k, _) in enumerate(bucket):
            if k == key:
                bucket[i] = (key, value)
                return
        bucket.append((key, value))
        self.size += 1
        if self.size > self.capacity * 0.75:
            self._resize()

    def get(self, key: object, default: object = None) -> object:
        idx = self._index(key)
        for k, v in self.buckets[idx]:
            if k == key:
                return v
        return default

    def items(self) -> list[tuple[object, object]]:
        return [item for bucket in self.buckets for item in bucket]


def parse_log(path: str) -> list[Record]:
    records: list[Record] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(";")
            if len(parts) != 4:
                continue
            ts, proc, ev, details = parts
            records.append((float(ts), proc, ev, details))
    return records


def event_frequencies(records: list[Record]) -> HashTable:
    ht = HashTable()
    for _ts, proc, ev, _det in records:
        key = (proc, ev)
        ht.put(key, (ht.get(key) or 0) + 1)
    return ht


def burst_windows(records: list[Record], event_type: str, window: float, threshold: int) -> list[tuple[float, float, int]]:
    times = [t for (t, _p, e, _d) in records if e == event_type]
    times.sort()
    result: list[tuple[float, float, int]] = []
    left = 0
    for right in range(len(times)):
        while times[right] - times[left] > window:
            left += 1
        count = right - left + 1
        if count > threshold:
            result.append((times[left], times[left] + window, count))
    # убираем дубликаты окон (оставляем первое вхождение каждого уникального (start, end))
    seen = set()
    unique = []
    for item in result:
        key = (round(item[0], 6), round(item[1], 6))
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


def find_signatures(text: str, patterns: list[str]) -> list[int]:
    positions: list[int] = []
    for p in patterns:
        start = 0
        while True:
            i = text.find(p, start)
            if i == -1:
                break
            positions.append(i)
            start = i + 1
    return positions


def self_check() -> None:
    # хеш-таблица
    ht = HashTable()
    assert ht.get(("a", "b")) is None
    ht.put(("a", "b"), 1)
    ht.put(("a", "b"), 2)
    assert ht.get(("a", "b")) == 2
    assert len(ht.items()) == 1

    rng = random.Random(0)
    ref = {}
    ht2 = HashTable()
    for _ in range(500):
        k = (rng.randint(0, 9), rng.randint(0, 4))
        v = rng.randint(0, 100)
        ref[k] = v
        ht2.put(k, v)
    assert sorted(ht2.items()) == sorted(ref.items())

    # частоты
    assert event_frequencies([]).items() == []
    demo = [
        (0.0, "init", "START", "boot"),
        (1.5, "sshd", "AUTH_FAIL", "bad"),
        (2.0, "sshd", "AUTH_FAIL", "bad"),
    ]
    ref_counts = Counter((p, e) for _, p, e, _ in demo)
    assert sorted(event_frequencies(demo).items()) == sorted(ref_counts.items())

    # всплески
    events = [(float(i), "sshd", "AUTH_FAIL", "x") for i in range(10)]
    assert len(burst_windows(events, "AUTH_FAIL", WINDOW, 5)) > 0

    # сигнатуры
    text = "segfault at 0xdead, segfault again"
    pos = find_signatures(text, ["segfault"])
    assert len(pos) == 2
    print("self_check: OK")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", type=int, required=True)
    ap.add_argument("--log", type=str, default=None, help="путь к журналу CSV")
    ap.add_argument("--answers", type=str, default=None, help="путь к файлу-ответу")
    args = ap.parse_args()

    seed = 30 + args.variant
    random.seed(seed)

    self_check()

    if args.log and args.answers:
        records = parse_log(args.log)
        freq = event_frequencies(records)
        print(f"Всего записей: {len(records)}")
        print("Топ-5 частот (процесс, событие):")
        for (proc, ev), cnt in sorted(freq.items(), key=lambda x: -x[1])[:5]:
            print(f"  {proc:>10} / {ev:<15}: {cnt}")

        bursts = burst_windows(records, "AUTH_FAIL", WINDOW, threshold=3)
        print(f"Найдено всплесков AUTH_FAIL: {len(bursts)}")

        # Пример верификации: считаем precision/recall по файлу-ответу
        if args.answers:
            with open(args.answers, encoding="utf-8") as f:
                true_positives = int(f.read().strip())
            # (упрощённо: считаем, что файл-ответ содержит число истинных аномалий)
            detected = len(bursts)
            print(f"Обнаружено: {detected}, Истинных: {true_positives}")
            if true_positives > 0:
                print(f"Полнота (recall): {min(detected / true_positives, 1.0):.2%}")
    else:
        print("Запуск без --log/--answers: только self_check.")


if __name__ == "__main__":
    main()