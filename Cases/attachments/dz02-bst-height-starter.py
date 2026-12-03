#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ДЗ 2. Эксперимент: высота BST и деградация операций.

Генерирует график деградации дерева.
"""

from __future__ import annotations

import argparse
import math
import random
import statistics
import time
import os
from pathlib import Path
import matplotlib
matplotlib.use('Agg') # Для работы без открытия окон
import matplotlib.pyplot as plt

class Node:
    __slots__ = ("key", "left", "right")
    def __init__(self, key: int) -> None:
        self.key = key
        self.left: Node | None = None
        self.right: Node | None = None

def insert_iter(root: Node | None, key: int) -> Node:
    new_node = Node(key)
    if root is None:
        return new_node
    current = root
    while True:
        if key < current.key:
            if current.left is None:
                current.left = new_node
                break
            current = current.left
        elif key > current.key:
            if current.right is None:
                current.right = new_node
                break
            current = current.right
        else:
            break
    return root

def build_bst(keys: list[int]) -> Node | None:
    root: Node | None = None
    for key in keys:
        root = insert_iter(root, key)
    return root

def tree_height(root: Node | None) -> int:
    if root is None:
        return -1
    max_depth = 0
    stack = [(root, 0)]
    while stack:
        node, depth = stack.pop()
        max_depth = max(max_depth, depth)
        if node.left: stack.append((node.left, depth + 1))
        if node.right: stack.append((node.right, depth + 1))
    return max_depth

def avg_depth(root: Node | None) -> float:
    if root is None: return 0.0
    total_depths = 0
    nodes_count = 0
    stack = [(root, 0)]
    while stack:
        node, depth = stack.pop()
        total_depths += depth
        nodes_count += 1
        if node.left: stack.append((node.left, depth + 1))
        if node.right: stack.append((node.right, depth + 1))
    return total_depths / nodes_count

def run_experiment(seed: int) -> None:
    rng = random.Random(seed)
    sizes = [100, 500, 1000, 5000, 10000]
    
    # Данные для графиков
    n_vals = []
    h_rand_vals = []
    h_sorted_vals = []
    log2_vals = []

    print(f"{'n':>6} | {'random h':>10} | {'random avg':>12} | {'sorted h':>10} | {'sorted avg':>12} | {'log2(n)':>8}")
    print("-" * 75)
    
    for n in sizes:
        random_keys = rng.sample(range(n * 10), n)
        sorted_keys = list(range(n))

        root_rand = build_bst(random_keys)
        root_sorted = build_bst(sorted_keys)

        h_rand = tree_height(root_rand)
        avg_rand = avg_depth(root_rand)
        h_sorted = tree_height(root_sorted)
        avg_sorted = avg_depth(root_sorted)

        print(f"{n:>6} | {h_rand:>10} | {avg_rand:>12.2f} | {h_sorted:>10} | {avg_sorted:>12.2f} | {math.log2(n):>8.1f}")
        
        n_vals.append(n)
        h_rand_vals.append(h_rand)
        h_sorted_vals.append(h_sorted)
        log2_vals.append(math.log2(n))

    # --- ПОСТРОЕНИЕ ГРАФИКА ---
    out_dir = Path(__file__).parent / "plots"
    out_dir.mkdir(exist_ok=True)
    
    plt.figure(figsize=(10, 6))
    plt.plot(n_vals, h_rand_vals, 'o-', color='green', label='Случайные данные')
    plt.plot(n_vals, h_sorted_vals, 's-', color='red', label='Отсортированные данные')
    plt.plot(n_vals, log2_vals, '--', color='blue', label='Теоретический O(log n)')
    
    plt.xscale('log')
    plt.xlabel('Количество элементов (n)')
    plt.ylabel('Высота дерева (h)')
    plt.title('ДЗ-02: Высота BST в зависимости от типа входных данных')
    plt.legend()
    plt.grid(True, which="both", ls="--")
    plt.tight_layout()
    
    plot_path = out_dir / "dz02_bst_height.png"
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