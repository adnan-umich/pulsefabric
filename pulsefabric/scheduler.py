"""Round-robin tournament scheduler for node pairs."""

from itertools import combinations


def generate_all_pairs(nodes: list[str]) -> list[tuple[str, str]]:
    """Return all unique (nodeA, nodeB) pairs with A < B (alphabetical)."""
    return sorted(combinations(sorted(nodes), 2))


def schedule_rounds(nodes: list[str]) -> list[list[tuple[str, str]]]:
    """Schedule pairs into rounds where no node appears twice per round.

    Uses the circle method (round-robin tournament algorithm).
    For N nodes: N-1 rounds (N rounds if N is odd), each with floor(N/2) pairs.
    """
    ns = sorted(nodes)
    if len(ns) < 2:
        return []

    # If odd number, add a dummy so the algorithm works
    if len(ns) % 2 == 1:
        ns.append(None)

    n = len(ns)
    rounds: list[list[tuple[str, str]]] = []

    for r in range(n - 1):
        round_pairs: list[tuple[str, str]] = []
        for i in range(n // 2):
            a = ns[i]
            b = ns[n - 1 - i]
            if a is None or b is None:
                continue  # skip the dummy bye
            pair = (min(a, b), max(a, b))
            round_pairs.append(pair)
        rounds.append(round_pairs)

        # Rotate: fix ns[0], rotate the rest
        ns = [ns[0]] + [ns[-1]] + ns[1:-1]

    return rounds
