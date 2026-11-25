"""Independently verify descriptive edit-path ambiguity and observed coordinates."""

from functools import lru_cache
from itertools import product

import numpy as np
from benchmark import GenerationDiagnostics
from describe_completed import EditPathDescription, edit_distance_and_path_count


def exhaustive_optima(query, reference):
    """Enumerate edit-operation choices on tiny strings; return uncapped counts."""

    @lru_cache(None)
    def paths(i, j):
        if i == len(query) or j == len(reference):
            return len(query) - i + len(reference) - j, 1
        candidates = []
        for a, b, penalty in [
            (i + 1, j, 1),
            (i, j + 1, 1),
            (i + 1, j + 1, query[i] != reference[j]),
        ]:
            cost, count = paths(a, b)
            candidates.append((cost + penalty, count))
        best = min(cost for cost, _ in candidates)
        return best, sum(count for cost, count in candidates if cost == best)

    return paths(0, 0)


def test_optimal_alignment_count_against_enumeration():
    strings = ["".join(x) for size in range(4) for x in product("AC", repeat=size)]
    for query, reference in product(strings, repeat=2):
        expected_distance, expected_count = exhaustive_optima(query, reference)
        actual = edit_distance_and_path_count(
            *[np.frombuffer(x.encode(), dtype=np.uint8) for x in (query, reference)]
        )
        assert actual == (expected_distance, min(2, expected_count))


def test_indel_coordinates_and_ambiguity():
    examples = [
        ("ACG", "AG"),
        ("AG", "ACG"),
        ("AAAA", "AAA"),
        ("ACG", "ACG"),
        ("ACT", "ACG"),
    ]
    for query, reference in examples:
        saved = GenerationDiagnostics.edits(query, reference)
        description = EditPathDescription.describe(query, reference, saved)
        expected_distance, count = exhaustive_optima(query, reference)
        assert description["edit_distance"] == expected_distance
        assert description["multiple_optimal_edit_alignments"] == (count > 1)
        for event in description["events_on_one_optimal_path"]:
            if event["kind"] == "insertion":
                assert event["query_end"] - event["query_start"] == event["bases"]
                assert event["reference_start"] == event["reference_end"]
            else:
                assert (
                    event["reference_end"] - event["reference_start"] == event["bases"]
                )
                assert event["query_start"] == event["query_end"]
