#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ДЗ 3. Обнаружение аномалий в журналах событий ОС."""

from __future__ import annotations
import argparse, random
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

class HashTable:
    def __init__(self, capacity=8):
        self.capacity, self.size, self.buckets = capacity, 0, [[] for _ in range(capacity)]
    def _index(self, key): return hash(key) % self.capacity
    def _resize(self):
        old = self.items()
        self.capacity *= 2
        self.buckets = [[] for _ in range(self.capacity)]
        self.size = 0
        for k, v in old: self.put(k, v)
    def put(self, key, value):
        idx = self._index(key)
        for i, (k, _) in enumerate(self.buckets[idx]):
            if k == key:
                self.buckets[idx][i] = (key, value)
                return
        self.buckets[idx].append((key, value))
        self.size += 1
        if self.size > self.capacity * 0.75: self._resize()
    def get(self, key, default=None):
        for k, v in self.buckets[self._index(key)]:
            if k == key: return v
        return default
    def items(self): return [item for bucket in self.buckets for item in bucket]

def self_check():
    ht = HashTable()
    ht.put(("a", "b"), 1)
    ht.put(("a", "b"), 2)
    assert ht.get(("a", "b")) == 2
    print("self_check: OK")

def run_experiment(seed: int) -> None:
    self_check()
    rng = random.Random(seed)
    events_pool = ["AUTH_OK", "AUTH_FAIL", "FILE_OPEN", "EXEC", "NET_CONN"]
    records = []
    
    # Генерация логов
    for _ in range(1000):
        records.append((rng.uniform(0, 100), "system", rng.choice(events_pool), ""))
    for i in range(50):
        records.append((20.0 + i*0.1, "sshd", "AUTH_FAIL", "bruteforce"))

    ht = HashTable()
    for _, proc, ev, _ in records:
        ht.put(ev, (ht.get(ev) or 0) + 1)

    items = sorted(ht.items(), key=lambda x: x[1], reverse=True)
    labels = [x[0] for x in items]
    values = [x[1] for x in items]

    print("\n--- Топ частот событий ---")
    for label, val in items:
        print(f"  {label:>12}: {val}")

    # График
    out_dir = Path(__file__).parent / "plots"
    out_dir.mkdir(exist_ok=True)
    plt.figure(figsize=(10, 6))
    bars = plt.bar(labels, values, color=['red' if l == 'AUTH_FAIL' else 'steelblue' for l in labels])
    plt.xlabel('Тип события')
    plt.ylabel('Количество вхождений')
    plt.title('ДЗ-03: Распределение типов событий в журнале')
    for bar in bars:
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5, int(bar.get_height()), ha='center', va='bottom')
    plt.tight_layout()
    
    plot_path = out_dir / "dz03_events_freq.png"
    plt.savefig(plot_path)
    plt.close()
    print(f"\n[+] График сохранен: {plot_path}")

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", type=int, required=True)
    args = ap.parse_args()
    run_experiment(30 + args.variant)

if __name__ == "__main__":
    main()