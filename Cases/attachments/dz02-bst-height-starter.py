#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ДЗ 2. Эксперимент: высота BST и деградация операций — решение.

Реализованы:
- итеративная вставка (защита от RecursionError на вырожденных деревьях);
- итеративное измерение высоты, суммы глубин и количества узлов;
- генерация случайного и упорядоченного потоков вставок;
- сравнение с теоретическими оценками log2(n) и n.
"""

from __future__ import annotations

import argparse
import math
import random
import statistics
import time


class Node:
    __slots__ = ("key", "left", "right")

    def __init__(self, key: int) -> None:
        self.key = key
        self.left: Node | None = None
        self.right: Node | None = None


def insert_iter(root: Node | None, key: int) -> Node:
    """Итеративная вставка ключа в BST. Возвращает корень."""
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
            break  # дубликаты игнорируются
    return root


def build_bst(keys: list[int]) -> Node | None:
    root: Node | None = None
    for key in keys:
        root = insert_iter(root, key)
    return root


def tree_height(root: Node | None) -> int:
    """Высота дерева (число рёбер). Пустое: -1; один узел: 0. Итеративно."""
    if root is None:
        return -1
    max_depth = 0
    stack: list[tuple[Node, int]] = [(root, 0)]
    while stack:
        node, depth = stack.pop()
        max_depth = max(max_depth, depth)
        if node.left:
            stack.append((node.left, depth + 1))
        if node.right:
            stack.append((node.right, depth + 1))
    return max_depth


def sum_depths(root: Node | None) -> int:
    if root is None:
        return 0
    total = 0
    stack: list[tuple[Node, int]] = [(root, 0)]
    while stack:
        node, depth = stack.pop()
        total += depth
        if node.left:
            stack.append((node.left, depth + 1))
        if node.right:
            stack.append((node.right, depth + 1))
    return total


def count_nodes(root: Node | None) -> int:
    if root is None:
        return 0
    count = 0
    stack = [root]
    while stack:
        node = stack.pop()
        count += 1
        if node.left:
            stack.append(node.left)
        if node.right:
            stack.append(node.right)
    return count


def avg_depth(root: Node | None) -> float:
    n = count_nodes(root)
    if n == 0:
        return 0.0
    return sum_depths(root) / n


def inorder_keys(root: Node | None) -> list[int]:
    result: list[int] = []
    stack: list[Node] = []
    current = root
    while stack or current:
        while current:
            stack.append(current)
            current = current.left
        current = stack.pop()
        result.append(current.key)
        current = current.right
    return result


def self_check() -> None:
    """Граничные деревья и сверка с sorted()."""
    assert tree_height(None) == -1
    assert tree_height(Node(10)) == 0
    assert avg_depth(None) == 0.0

    keys = [5, 2, 8, 1, 9, 3]
    root = build_bst(keys)
    assert inorder_keys(root) == sorted(keys)
    assert count_nodes(root) == len(keys)
    # для идеально сбалансированного дерева из 7 узлов высота = 2
    balanced = build_bst([4, 2, 6, 1, 3, 5, 7])
    assert tree_height(balanced) == 2
    # вырожденное дерево (упорядоченная вставка) из 10 узлов имеет высоту 9
    degenerate = build_bst(list(range(10)))
    assert tree_height(degenerate) == 9
    print("self_check: OK")


def run_experiment(seed: int) -> None:
    rng = random.Random(seed)
    sizes = [100, 500, 1000, 5000, 10000]
    print(f"{'n':>6} | {'random h':>10} | {'random avg':>12} | "
          f"{'sorted h':>10} | {'sorted avg':>12} | {'log2(n)':>8} | {'n':>6}")
    print("-" * 80)
    for n in sizes:
        random_keys = rng.sample(range(n * 10), n)
        sorted_keys = list(range(n))

        root_rand = build_bst(random_keys)
        root_sorted = build_bst(sorted_keys)

        h_rand = tree_height(root_rand)
        avg_rand = avg_depth(root_rand)
        h_sorted = tree_height(root_sorted)
        avg_sorted = avg_depth(root_sorted)

        print(f"{n:>6} | {h_rand:>10} | {avg_rand:>12.2f} | "
              f"{h_sorted:>10} | {avg_sorted:>12.2f} | {math.log2(n):>8.1f} | {n:>6}")

    # Замер поиска (среднее время на один запрос)
    print("\n--- Время поиска (медиана на 1000 запросов) ---")
    for n in [1000, 5000, 10000]:
        random_keys = rng.sample(range(n * 10), n)
        sorted_keys = list(range(n))
        root_rand = build_bst(random_keys)
        root_sorted = build_bst(sorted_keys)

        queries_rand = rng.sample(random_keys, min(1000, n))
        queries_sorted = rng.sample(sorted_keys, min(1000, n))

        def search_time(root, queries):
            times = []
            for _ in range(5):
                t0 = time.perf_counter()
                for q in queries:
                    # итеративный поиск
                    cur = root
                    while cur:
                        if q == cur.key:
                            break
                        elif q < cur.key:
                            cur = cur.left
                        else:
                            cur = cur.right
                times.append(time.perf_counter() - t0)
            return statistics.median(times) / len(queries) * 1e6  # мкс на запрос

        tr = search_time(root_rand, queries_rand)
        ts = search_time(root_sorted, queries_sorted)
        print(f"n={n:>5}: random = {tr:>6.2f} мкс, sorted = {ts:>6.2f} мкс")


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