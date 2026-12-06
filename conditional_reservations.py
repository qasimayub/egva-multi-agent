"""Affordable reservations for several possible steps of a sequential search."""

from collections import defaultdict
from itertools import product
from math import prod

from allocation import crop_evidence_scores


def forecast_paths(priors, primary, available, unresolved, cost, depth, preferred_crop):
    """Enumerate weighted continuations under the two-worker outcome heuristic."""
    peaks = {index: max(vector[index] for vector in priors.values()) for index in unresolved}
    paths = defaultdict(float)

    def visit(crop_id, remaining, items, path, weight):
        if len(path) == depth:
            paths[path] += weight
            return
        candidates = [tile for tile in remaining if tile.id != crop_id]
        likelihoods = [0.9 * priors[crop_id][index] / peaks[index] for index in items]
        for found in product((False, True), repeat=len(items)):
            chance = prod(p if flag else 1 - p for p, flag in zip(likelihoods, found, strict=True))
            if not chance:
                continue
            open_items = [index for index, flag in zip(items, found, strict=True) if not flag]
            vectors = crop_evidence_scores(priors, candidates, [], open_items)
            choice = preferred_crop(vectors, cost)
            if choice is None:
                paths[path] += weight * chance
            else:
                visit(choice, candidates, open_items, (*path, choice), weight * chance)

    visit(primary, available, unresolved, (), 1.0)
    return dict(paths)


def reserve_backups(paths, buffered, slots, minimum_use):
    """Greedily maximize the weighted usable prefix of the planned paths."""
    covered = set(buffered)
    reservations = []
    for _ in range(slots):
        gains = defaultdict(float)
        for path, weight in paths.items():
            for index, tile in enumerate(path):
                if tile in covered:
                    continue
                # A new result can also unlock observations already held in the buffer.
                length = 1
                for later in path[index + 1:]:
                    if later not in covered:
                        break
                    length += 1
                gains[tile] += weight * length
                break
        best = min(gains, key=lambda tile: (-gains[tile], tile), default=None)
        if best is None or gains[best] < minimum_use or gains[best] <= 0:
            break
        reservations.append((best, gains[best]))
        covered.add(best)
    return reservations
