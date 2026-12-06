"""Reservations and exact-potential updates for a frozen inspection round."""

from itertools import combinations
from math import prod

TOLERANCE = 1e-12


def batch_value(vectors, cost):
    """Coverage of the chosen vectors minus one cost per active slot."""
    if not vectors:
        return 0.0
    residual = [prod(1 - score for score in column) for column in zip(*vectors, strict=True)]
    return 1 - sum(residual) / len(residual) - cost * len(vectors)


def common_value(picks, score_matrices, cost):
    return batch_value([scores[crop] for crop, scores in zip(picks, score_matrices, strict=True)
                        if crop is not None], cost)


def best_reservation(picks, score_matrices, agent, cost, private_view):
    local = score_matrices[agent]
    occupied = {
        choice: local[choice] if private_view else score_matrices[other][choice]
        for other, choice in enumerate(picks) if other != agent and choice is not None
    }
    if not local:
        return None, 0.0, 0.0
    evidence_count = len(next(iter(local.values())))
    residual = tuple(
        prod(1 - scores[index] for scores in occupied.values()) for index in range(evidence_count)
    )

    def gain(scores):
        return sum(score * remainder for score, remainder in zip(scores, residual, strict=True)) / evidence_count - cost

    current = picks[agent]
    current_gain = gain(local[current]) if current is not None else 0.0
    # Keep the old reservation on ties. Idle is also a feasible action.
    best, best_gain = (None, 0.0) if current_gain < -TOLERANCE else (current, current_gain)
    for crop, scores in local.items():
        if crop not in occupied:
            candidate = gain(scores)
            if candidate > best_gain + TOLERANCE:
                best, best_gain = crop, candidate
    return best, best_gain, best_gain - current_gain


def allocate(score_matrices, order, cost, *, sweeps=False, private_view=False):
    """One pass or strict better responses. All model inspections run after this."""
    if sweeps and private_view:
        raise ValueError("Private-view utilities do not support the common-potential convergence check.")
    picks = [None] * len(score_matrices)
    moves = []
    sweep = 0
    while True:
        sweep += 1
        changed = False
        for agent in order:
            old = picks[agent]
            new, gain, improvement = best_reservation(picks, score_matrices, agent, cost, private_view)
            if old == new:
                continue
            before = common_value(picks, score_matrices, cost) if not private_view else None
            picks[agent] = new
            after = common_value(picks, score_matrices, cost) if not private_view else None
            if not private_view and (
                after <= before or abs((after - before) - improvement) > TOLERANCE
            ):
                raise RuntimeError("A strict response failed the exact potential identity.")
            moves.append({"sweep": sweep, "agent": agent, "from": old, "to": new,
                          "net_gain": gain, "utility_improvement": improvement,
                          "potential_after": after})
            changed = True
        if sweep == 1:
            first_pass = picks.copy()
        if not sweeps or not changed:
            break

    remaining = [
        best_reservation(picks, score_matrices, agent, cost, private_view)[2] for agent in order
    ]
    return picks, {
        "first_pass": first_pass, "moves": moves, "sweeps": sweep,
        "revisions": sum(move["sweep"] > 1 for move in moves),
        "max_unilateral_improvement": max(remaining, default=0.0),
        "potential_before_revisions": None if private_view else common_value(first_pass, score_matrices, cost),
        "potential_after": None if private_view else common_value(picks, score_matrices, cost),
    }


def shared_optimum(scores, slots, cost):
    """Enumerate crop sets once when all enabled slots share a score matrix."""
    values = tuple(scores.values())
    return max(
        batch_value(combo, cost)
        for count in range(min(slots, len(values)) + 1)
        for combo in combinations(values, count)
    )
