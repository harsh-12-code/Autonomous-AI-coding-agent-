"""22-problem algorithmic benchmark covering arrays, strings, recursion, DP, trees, and graphs."""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class BenchmarkProblem:
    id: str
    title: str
    category: Literal[
        "arrays",
        "strings",
        "recursion",
        "dynamic_programming",
        "trees",
        "graphs",
    ]
    difficulty: Literal["easy", "medium", "hard"]
    entry_function: str
    prompt: str
    reference_pytest: str


BENCHMARK_PROBLEMS: list[BenchmarkProblem] = [
    # ---------------- ARRAYS (4) ----------------
    BenchmarkProblem(
        id="arr_01_two_sum",
        title="Two Sum",
        category="arrays",
        difficulty="easy",
        entry_function="two_sum",
        prompt=(
            "Implement `two_sum(nums: list[int], target: int) -> list[int]` that returns the "
            "0-based indices `[i, j]` (`i != j`) of two numbers in `nums` that add up to `target`. "
            "Raise `ValueError` if no valid pair exists."
        ),
        reference_pytest="""
import pytest
from solution import two_sum

def test_basic():
    res = two_sum([2, 7, 11, 15], 9)
    assert sorted(res) == [0, 1]

def test_duplicates():
    res = two_sum([3, 3], 6)
    assert sorted(res) == [0, 1]

def test_negative_numbers():
    res = two_sum([-3, 4, 3, 90], 0)
    assert sorted(res) == [0, 2]

def test_no_solution():
    with pytest.raises(ValueError):
        two_sum([1, 2, 3], 10)
""",
    ),
    BenchmarkProblem(
        id="arr_02_max_subarray",
        title="Maximum Subarray Sum",
        category="arrays",
        difficulty="medium",
        entry_function="max_subarray",
        prompt=(
            "Implement `max_subarray(nums: list[int]) -> int` that finds the contiguous non-empty "
            "subarray with the largest sum and returns its sum. Raise `ValueError` if `nums` is empty."
        ),
        reference_pytest="""
import pytest
from solution import max_subarray

def test_mixed():
    assert max_subarray([-2, 1, -3, 4, -1, 2, 1, -5, 4]) == 6

def test_all_negative():
    assert max_subarray([-5, -2, -9]) == -2

def test_single():
    assert max_subarray([42]) == 42

def test_empty():
    with pytest.raises(ValueError):
        max_subarray([])
""",
    ),
    BenchmarkProblem(
        id="arr_03_merge_intervals",
        title="Merge Overlapping Intervals",
        category="arrays",
        difficulty="medium",
        entry_function="merge_intervals",
        prompt=(
            "Implement `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges "
            "all overlapping closed intervals `[start, end]` and returns non-overlapping intervals sorted by start."
        ),
        reference_pytest="""
from solution import merge_intervals

def test_overlapping():
    assert merge_intervals([[1, 3], [2, 6], [8, 10], [15, 18]]) == [[1, 6], [8, 10], [15, 18]]

def test_touching():
    assert merge_intervals([[1, 4], [4, 5]]) == [[1, 5]]

def test_unsorted_nested():
    assert merge_intervals([[6, 8], [1, 9], [2, 4], [4, 7]]) == [[1, 9]]

def test_empty():
    assert merge_intervals([]) == []
""",
    ),
    BenchmarkProblem(
        id="arr_04_product_except_self",
        title="Product of Array Except Self",
        category="arrays",
        difficulty="medium",
        entry_function="product_except_self",
        prompt=(
            "Implement `product_except_self(nums: list[int]) -> list[int]` returning an array `answer` "
            "where `answer[i]` equals the product of all elements of `nums` except `nums[i]`, "
            "without using division and in O(n) time."
        ),
        reference_pytest="""
from solution import product_except_self

def test_standard():
    assert product_except_self([1, 2, 3, 4]) == [24, 12, 8, 6]

def test_with_zero():
    assert product_except_self([-1, 1, 0, -3, 3]) == [0, 0, 9, 0, 0]

def test_multiple_zeros():
    assert product_except_self([0, 4, 0]) == [0, 0, 0]

def test_empty():
    assert product_except_self([]) == []
""",
    ),
    # ---------------- STRINGS (4) ----------------
    BenchmarkProblem(
        id="str_01_longest_unique_substring",
        title="Longest Substring Without Repeating Characters",
        category="strings",
        difficulty="medium",
        entry_function="length_of_longest_substring",
        prompt=(
            "Implement `length_of_longest_substring(s: str) -> int` returning the length of the "
            "longest substring without repeating characters."
        ),
        reference_pytest="""
from solution import length_of_longest_substring

def test_examples():
    assert length_of_longest_substring("abcabcbb") == 3
    assert length_of_longest_substring("bbbbb") == 1
    assert length_of_longest_substring("pwwkew") == 3

def test_empty_and_spaces():
    assert length_of_longest_substring("") == 0
    assert length_of_longest_substring(" ") == 1
    assert length_of_longest_substring("abba") == 2
""",
    ),
    BenchmarkProblem(
        id="str_02_valid_parentheses",
        title="Valid Parentheses",
        category="strings",
        difficulty="easy",
        entry_function="is_valid_parentheses",
        prompt=(
            "Implement `is_valid_parentheses(s: str) -> bool` checking whether brackets "
            "`()`, `[]`, `{}` in `s` are balanced and properly nested."
        ),
        reference_pytest="""
from solution import is_valid_parentheses

def test_valid():
    assert is_valid_parentheses("()[]{}") is True
    assert is_valid_parentheses("{[()]}") is True
    assert is_valid_parentheses("") is True

def test_invalid():
    assert is_valid_parentheses("(]") is False
    assert is_valid_parentheses("([)]") is False
    assert is_valid_parentheses("(") is False
    assert is_valid_parentheses("]") is False
""",
    ),
    BenchmarkProblem(
        id="str_03_group_anagrams",
        title="Group Anagrams",
        category="strings",
        difficulty="medium",
        entry_function="group_anagrams",
        prompt=(
            "Implement `group_anagrams(strs: list[str]) -> list[list[str]]` that groups strings "
            "which are anagrams of each other."
        ),
        reference_pytest="""
from solution import group_anagrams

def _normalize(groups):
    return sorted(sorted(g) for g in groups)

def test_standard():
    res = group_anagrams(["eat", "tea", "tan", "ate", "nat", "bat"])
    assert _normalize(res) == _normalize([["bat"], ["nat", "tan"], ["ate", "eat", "tea"]])

def test_empty_strings():
    assert _normalize(group_anagrams(["", ""])) == [["", ""]]
    assert group_anagrams([]) == []
""",
    ),
    BenchmarkProblem(
        id="str_04_edit_distance",
        title="Levenshtein Edit Distance",
        category="strings",
        difficulty="hard",
        entry_function="edit_distance",
        prompt=(
            "Implement `edit_distance(word1: str, word2: str) -> int` returning the minimum number of "
            "insertions, deletions, or character substitutions required to convert `word1` to `word2`."
        ),
        reference_pytest="""
from solution import edit_distance

def test_standard():
    assert edit_distance("horse", "ros") == 3
    assert edit_distance("intention", "execution") == 5

def test_edge_empty_and_equal():
    assert edit_distance("", "") == 0
    assert edit_distance("abc", "") == 3
    assert edit_distance("", "abcd") == 4
    assert edit_distance("same", "same") == 0
""",
    ),
    # ---------------- RECURSION & BACKTRACKING (3) ----------------
    BenchmarkProblem(
        id="rec_01_subsets",
        title="Power Set (All Subsets)",
        category="recursion",
        difficulty="medium",
        entry_function="subsets",
        prompt=(
            "Implement `subsets(nums: list[int]) -> list[list[int]]` returning all distinct subsets "
            "(the power set) of a list of unique integers `nums`."
        ),
        reference_pytest="""
from solution import subsets

def test_three():
    res = subsets([1, 2, 3])
    normalized = sorted(sorted(s) for s in res)
    expected = sorted([[], [1], [2], [3], [1, 2], [1, 3], [2, 3], [1, 2, 3]])
    assert normalized == expected

def test_empty():
    assert subsets([]) == [[]]
""",
    ),
    BenchmarkProblem(
        id="rec_02_generate_parentheses",
        title="Generate Balanced Parentheses",
        category="recursion",
        difficulty="medium",
        entry_function="generate_parentheses",
        prompt=(
            "Implement `generate_parentheses(n: int) -> list[str]` returning all combinations of "
            "`n` pairs of well-formed parentheses. Return `[]` if `n <= 0`."
        ),
        reference_pytest="""
from solution import generate_parentheses

def test_n3():
    expected = {"((()))", "(()())", "(())()", "()(())", "()()()"}
    assert set(generate_parentheses(3)) == expected

def test_edge():
    assert generate_parentheses(1) == ["()"]
    assert generate_parentheses(0) == []
""",
    ),
    BenchmarkProblem(
        id="rec_03_permutations",
        title="All Permutations",
        category="recursion",
        difficulty="medium",
        entry_function="permute",
        prompt=(
            "Implement `permute(nums: list[int]) -> list[list[int]]` returning all possible "
            "permutations of distinct integers `nums`."
        ),
        reference_pytest="""
from solution import permute

def test_three():
    res = permute([1, 2, 3])
    assert len(res) == 6
    assert set(tuple(x) for x in res) == {
        (1, 2, 3), (1, 3, 2), (2, 1, 3), (2, 3, 1), (3, 1, 2), (3, 2, 1)
    }

def test_single_and_empty():
    assert permute([1]) == [[1]]
    assert permute([]) == [[]]
""",
    ),
    # ---------------- DYNAMIC PROGRAMMING (4) ----------------
    BenchmarkProblem(
        id="dp_01_house_robber",
        title="House Robber",
        category="dynamic_programming",
        difficulty="medium",
        entry_function="rob_houses",
        prompt=(
            "Implement `rob_houses(nums: list[int]) -> int` returning the maximum sum of non-adjacent "
            "non-negative integers you can pick from `nums`."
        ),
        reference_pytest="""
from solution import rob_houses

def test_cases():
    assert rob_houses([1, 2, 3, 1]) == 4
    assert rob_houses([2, 7, 9, 3, 1]) == 12
    assert rob_houses([2, 1, 1, 2]) == 4

def test_edge():
    assert rob_houses([]) == 0
    assert rob_houses([5]) == 5
""",
    ),
    BenchmarkProblem(
        id="dp_02_coin_change",
        title="Coin Change (Minimum Coins)",
        category="dynamic_programming",
        difficulty="medium",
        entry_function="coin_change",
        prompt=(
            "Implement `coin_change(coins: list[int], amount: int) -> int` returning the fewest "
            "number of coins needed to make `amount`, or `-1` if `amount` cannot be formed."
        ),
        reference_pytest="""
from solution import coin_change

def test_standard():
    assert coin_change([1, 2, 5], 11) == 3
    assert coin_change([2], 3) == -1
    assert coin_change([1], 0) == 0

def test_greedy_trap():
    assert coin_change([1, 3, 4], 6) == 2
""",
    ),
    BenchmarkProblem(
        id="dp_03_lis",
        title="Longest Increasing Subsequence",
        category="dynamic_programming",
        difficulty="medium",
        entry_function="length_of_lis",
        prompt=(
            "Implement `length_of_lis(nums: list[int]) -> int` returning the length of the "
            "longest strictly increasing subsequence in `nums`."
        ),
        reference_pytest="""
from solution import length_of_lis

def test_standard():
    assert length_of_lis([10, 9, 2, 5, 3, 7, 101, 18]) == 4
    assert length_of_lis([0, 1, 0, 3, 2, 3]) == 4
    assert length_of_lis([7, 7, 7, 7]) == 1

def test_edge():
    assert length_of_lis([]) == 0
    assert length_of_lis([-5, -2, -1]) == 3
""",
    ),
    BenchmarkProblem(
        id="dp_04_knapsack",
        title="0/1 Knapsack",
        category="dynamic_programming",
        difficulty="medium",
        entry_function="knapsack_01",
        prompt=(
            "Implement `knapsack_01(weights: list[int], values: list[int], capacity: int) -> int` "
            "returning the maximum total value achievable without exceeding `capacity`."
        ),
        reference_pytest="""
from solution import knapsack_01

def test_standard():
    assert knapsack_01([1, 3, 4, 5], [1, 4, 5, 7], 7) == 9

def test_edge():
    assert knapsack_01([], [], 10) == 0
    assert knapsack_01([5, 6], [10, 20], 3) == 0
    assert knapsack_01([2, 3], [5, 8], 0) == 0
""",
    ),
    # ---------------- TREES (3) ----------------
    BenchmarkProblem(
        id="tree_01_level_order",
        title="Binary Tree Level Order Traversal",
        category="trees",
        difficulty="medium",
        entry_function="level_order",
        prompt=(
            "Define `class TreeNode` with attributes `val: int = 0`, `left: TreeNode | None = None`, "
            "`right: TreeNode | None = None`, and implement `level_order(root: TreeNode | None) -> list[list[int]]` "
            "returning node values level by level from left to right."
        ),
        reference_pytest="""
from solution import TreeNode, level_order

def test_tree():
    root = TreeNode(3, TreeNode(9), TreeNode(20, TreeNode(15), TreeNode(7)))
    assert level_order(root) == [[3], [9, 20], [15, 7]]

def test_edge():
    assert level_order(None) == []
    assert level_order(TreeNode(1)) == [[1]]
""",
    ),
    BenchmarkProblem(
        id="tree_02_validate_bst",
        title="Validate Binary Search Tree",
        category="trees",
        difficulty="medium",
        entry_function="is_valid_bst",
        prompt=(
            "Define `class TreeNode` (`val`, `left`, `right`) and implement "
            "`is_valid_bst(root: TreeNode | None) -> bool` checking whether the tree is a strict BST "
            "(all left subtree nodes < node.val < all right subtree nodes)."
        ),
        reference_pytest="""
from solution import TreeNode, is_valid_bst

def test_valid():
    root = TreeNode(2, TreeNode(1), TreeNode(3))
    assert is_valid_bst(root) is True
    assert is_valid_bst(None) is True

def test_subtree_violation():
    root = TreeNode(5, TreeNode(1), TreeNode(4, TreeNode(3), TreeNode(6)))
    assert is_valid_bst(root) is False
    trap = TreeNode(10, TreeNode(5), TreeNode(15, TreeNode(6), TreeNode(20)))
    assert is_valid_bst(trap) is False
""",
    ),
    BenchmarkProblem(
        id="tree_03_max_depth",
        title="Maximum Depth & Diameter of Binary Tree",
        category="trees",
        difficulty="easy",
        entry_function="max_depth",
        prompt=(
            "Define `class TreeNode` (`val`, `left`, `right`) and implement "
            "`max_depth(root: TreeNode | None) -> int` returning the maximum number of nodes along "
            "the longest path from root down to a leaf."
        ),
        reference_pytest="""
from solution import TreeNode, max_depth

def test_depth():
    root = TreeNode(3, TreeNode(9), TreeNode(20, TreeNode(15), TreeNode(7)))
    assert max_depth(root) == 3
    assert max_depth(None) == 0
    assert max_depth(TreeNode(1, TreeNode(2, TreeNode(3)))) == 3
""",
    ),
    # ---------------- GRAPHS (4) ----------------
    BenchmarkProblem(
        id="graph_01_num_islands",
        title="Number of Islands",
        category="graphs",
        difficulty="medium",
        entry_function="num_islands",
        prompt=(
            "Implement `num_islands(grid: list[list[str]]) -> int` counting connected islands of `'1'` "
            "(4-directionally connected) surrounded by `'0'`. Do not mutate the caller's input grid."
        ),
        reference_pytest="""
from solution import num_islands

def test_islands():
    grid = [
        ["1", "1", "0", "0", "0"],
        ["1", "1", "0", "0", "0"],
        ["0", "0", "1", "0", "0"],
        ["0", "0", "0", "1", "1"],
    ]
    snapshot = [row[:] for row in grid]
    assert num_islands(grid) == 3
    assert grid == snapshot

def test_empty():
    assert num_islands([]) == 0
    assert num_islands([["0", "0"]]) == 0
""",
    ),
    BenchmarkProblem(
        id="graph_02_course_schedule",
        title="Course Schedule (Cycle Detection)",
        category="graphs",
        difficulty="medium",
        entry_function="can_finish",
        prompt=(
            "Implement `can_finish(num_courses: int, prerequisites: list[list[int]]) -> bool` where "
            "`[a, b]` means course `b` must be taken before course `a`. Return `True` iff all courses "
            "can be completed without dependency cycles."
        ),
        reference_pytest="""
from solution import can_finish

def test_acyclic_and_cyclic():
    assert can_finish(2, [[1, 0]]) is True
    assert can_finish(2, [[1, 0], [0, 1]]) is False
    assert can_finish(4, [[1, 0], [2, 1], [3, 2]]) is True
    assert can_finish(3, [[0, 1], [1, 2], [2, 0]]) is False

def test_no_prereqs():
    assert can_finish(3, []) is True
""",
    ),
    BenchmarkProblem(
        id="graph_03_dijkstra",
        title="Network Delay Time (Dijkstra)",
        category="graphs",
        difficulty="medium",
        entry_function="network_delay_time",
        prompt=(
            "Implement `network_delay_time(times: list[list[int]], n: int, k: int) -> int` where "
            "`times` contains directed weighted edges `[u, v, w]` (`1 <= u, v <= n`, `w >= 0`). "
            "Return the minimum time for all `n` nodes to receive a signal sent from `k`, or `-1` if unreachable."
        ),
        reference_pytest="""
from solution import network_delay_time

def test_dijkstra():
    assert network_delay_time([[2, 1, 1], [2, 3, 1], [3, 4, 1]], 4, 2) == 2
    assert network_delay_time([[1, 2, 1]], 2, 1) == 1
    assert network_delay_time([[1, 2, 1]], 2, 2) == -1
""",
    ),
    BenchmarkProblem(
        id="graph_04_connected_components",
        title="Connected Components in Undirected Graph",
        category="graphs",
        difficulty="easy",
        entry_function="count_components",
        prompt=(
            "Implement `count_components(n: int, edges: list[list[int]]) -> int` returning the number "
            "of connected components in an undirected graph with `n` vertices labeled `0..n-1`."
        ),
        reference_pytest="""
from solution import count_components

def test_components():
    assert count_components(5, [[0, 1], [1, 2], [3, 4]]) == 2
    assert count_components(5, [[0, 1], [1, 2], [2, 3], [3, 4]]) == 1
    assert count_components(4, []) == 4
    assert count_components(0, []) == 0
""",
    ),
]
