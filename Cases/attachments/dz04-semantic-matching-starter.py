#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ДЗ 4. Кейс hh.ru «Семантический подбор»."""

from __future__ import annotations
import argparse, math, random, time
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DIM, N_CLUSTERS, K = 24, 8, 10

def make_vectors(rng, count):
    centers = [[rng.gauss(0, 1) for _ in range(DIM)] for _ in range(N_CLUSTERS)]
    return [[x + rng.gauss(0, 0.35) for x in centers[rng.randrange(N_CLUSTERS)]] for _ in range(count)]

def cosine(u, v):
    dot = sum(a * b for a, b in zip(u, v))
    nu, nv = math.sqrt(sum(a * a for a in u)), math.sqrt(sum(b * b for b in v))
    return dot / (nu * nv) if nu and nv else 0.0

def get_sig(vec, planes):
    sig = 0
    for i, p in enumerate(planes):
        if sum(a * b for a, b in zip(vec, p)) > 0: sig |= (1 << i)
    return sig

def self_check():
    assert abs(cosine([1, 0], [2, 0]) - 1.0) < 1e-6
    print("self_check: OK")

def run_experiment(seed: int):
    self_check()
    rng = random.Random(seed)
    base, queries = make_vectors(rng, 2000), make_vectors(rng, 100)

    m_bits = [4, 8, 12, 16, 20]
    recall_vals, time_vals = [], []

    print(f"\n{'m':>4} | {'time (μs)':>12} | {'recall@10':>10}")
    print("-" * 35)

    for m in m_bits:
        planes = [[rng.gauss(0, 1) for _ in range(DIM)] for _ in range(m)]
        buckets = {}
        for idx, v in enumerate(base):
            sig = get_sig(v, planes)
            if sig not in buckets: buckets[sig] = []
            buckets[sig].append(idx)

        total_rec = 0
        t0 = time.perf_counter()
        
        for q in queries:
            exact = [i for _, i in sorted([(cosine(q, v), i) for i, v in enumerate(base)], key=lambda x: -x[0])[:K]]
            sig = get_sig(q, planes)
            cand = buckets.get(sig, [])
            approx = [i for _, i in sorted([(cosine(q, base[i]), i) for i in cand], key=lambda x: -x[0])[:K]]
            total_rec += len(set(exact) & set(approx)) / K
            
        avg_time = (time.perf_counter() - t0) / len(queries) * 1000 # мс -> мкс
        avg_recall = total_rec / len(queries)
        
        print(f"{m:>4} | {avg_time * 1000:>12.2f} | {avg_recall:>10.2%}")
        recall_vals.append(avg_recall)
        time_vals.append(avg_time * 1000)

    # График
    out_dir = Path(__file__).parent / "plots"
    out_dir.mkdir(exist_ok=True)
    fig, ax1 = plt.subplots(figsize=(10, 6))
    
    color = 'tab:red'
    ax1.set_xlabel('Количество бит подписи (m)')
    ax1.set_ylabel('Recall@10', color=color)
    ax1.plot(m_bits, recall_vals, 'o-', color=color, linewidth=2, markersize=8)
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.set_ylim(0, 1.1)
    ax1.grid(True, ls="--", alpha=0.6)

    ax2 = ax1.twinx()  
    color = 'tab:blue'
    ax2.set_ylabel('Время поиска (мкс)', color=color)
    ax2.plot(m_bits, time_vals, 's--', color=color, linewidth=2, markersize=8)
    ax2.tick_params(axis='y', labelcolor=color)

    plt.title('ДЗ-04: Компромисс LSH — Точность vs Скорость')
    fig.tight_layout()
    
    plot_path = out_dir / "dz04_lsh_tradeoff.png"
    plt.savefig(plot_path)
    plt.close()
    print(f"\n[+] График сохранен: {plot_path}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", type=int, required=True)
    args = ap.parse_args()
    run_experiment(30 + args.variant)

if __name__ == "__main__":
    main()