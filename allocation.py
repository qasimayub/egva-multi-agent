"""Geometry and single-agent evidence allocation for the V*Bench pilot."""

from dataclasses import dataclass
from itertools import combinations, product
from math import hypot, prod


@dataclass(frozen=True)
class Box:
    left: int
    top: int
    right: int
    bottom: int

    @property
    def xyxy(self):
        return self.left, self.top, self.right, self.bottom

    @property
    def width(self):
        return self.right - self.left

    @property
    def height(self):
        return self.bottom - self.top

    @property
    def center(self):
        return self.left + self.width / 2, self.top + self.height / 2

    @property
    def area(self):
        return self.width * self.height

    def intersection(self, other):
        width = min(self.right, other.right) - max(self.left, other.left)
        height = min(self.bottom, other.bottom) - max(self.top, other.top)
        return max(0, width) * max(0, height)

    def covers(self, other):
        return self.intersection(other) >= other.area

    def global_point(self, x, y):
        return self.left + self.width * x / 1000, self.top + self.height * y / 1000


@dataclass(frozen=True)
class Crop:
    id: str
    row: int
    col: int
    box: Box

    def adjacent(self, other):
        return abs(self.row - other.row) + abs(self.col - other.col) == 1


def make_grid(width, height, size, overlap):
    if not 1 <= size <= min(width, height) or not 0 <= overlap < 1:
        raise ValueError("Grid and overlap must fit the image.")

    def axis(length):
        extent = length / (size - (size - 1) * overlap)
        stride = (1 - overlap) * extent
        bounds = [
            (round(index * stride), length if index == size - 1 else round(index * stride + extent))
            for index in range(size)
        ]
        if len(set(bounds)) != size or any(low >= high for low, high in bounds):
            raise ValueError("Crop intervals collapsed. Use less overlap or fewer tiles.")
        return bounds

    return [
        Crop(f"r{row}c{col}", row, col, Box(left, top, right, bottom))
        for row, (top, bottom) in enumerate(axis(height))
        for col, (left, right) in enumerate(axis(width))
    ]


@dataclass(frozen=True)
class Observation:
    status: str
    point: tuple[float, float] | None = None
    value: str | None = None

    def x_interval(self, crop):
        if self.point is None:
            return crop.box.left, crop.box.right
        # A local point is approximate. Defer when the two estimates could overlap.
        x = self.point[0]
        margin = max(4, crop.box.width * 0.04)
        return max(crop.box.left, x - margin), min(crop.box.right, x + margin)


def evidence_answer(kind, history, choices):
    sightings = []
    for index in range(1 if kind == "color" else 2):
        sightings.append([
            (crop, observations[index])
            for crop, observations in history
            if observations[index].status == "present"
        ])

    if kind == "color":
        valid = [(crop, obs) for crop, obs in sightings[0] if obs.value in choices]
        if len({obs.value for _, obs in valid}) == 1:
            crop, obs = valid[0]
            return obs.value, [crop.id]
        return None, []

    supported = {}
    for (first, first_obs), (second, second_obs) in product(*sightings):
        a_min, a_max = first_obs.x_interval(first)
        b_min, b_max = second_obs.x_interval(second)
        if a_max < b_min:
            supported.setdefault("left", [first.id, second.id])
        if b_max < a_min:
            supported.setdefault("right", [first.id, second.id])
    if len(supported) == 1:
        return next(iter(supported.items()))
    return None, []


def unresolved_evidence(kind, history, choices):
    if kind == "color":
        return [] if evidence_answer(kind, history, choices)[0] else [0]
    missing = [
        index for index in range(2)
        if not any(observations[index].status == "present" for _, observations in history)
    ]
    # Both objects can be reported while their relative order is still ambiguous.
    return missing or [0, 1]


def miss_multiplier(crop, evidence_index, history, strength):
    """An explicit miss only weakens spatially overlapping candidates."""
    factors = [
        1 - strength * crop.box.intersection(visited.box) / crop.box.area
        for visited, observations in history
        if observations[evidence_index].status == "absent"
    ]
    return max(0.35, prod(factors))


def crop_evidence_scores(priors, available, history, unresolved, bonus=0, miss_strength=0,
                         frame_size=None):
    """Freeze one score vector per available crop for the unresolved evidence."""
    if not available or not unresolved:
        return {}
    adjusted = {
        crop.id: [
            priors[crop.id][index] * miss_multiplier(crop, index, history, miss_strength)
            for index in unresolved
        ]
        for crop in available
    }
    totals = [sum(row[column] for row in adjusted.values()) for column in range(len(unresolved))]
    references = {
        index: [
            (crop, observations[1 - index]) for crop, observations in history
            if len(observations) == 2 and observations[1 - index].status == "present"
        ]
        for index in unresolved
    }
    vectors = {}
    for crop in available:
        scores = []
        for column, index in enumerate(unresolved):
            global_score = adjusted[crop.id][column] / totals[column] if totals[column] else 0
            if frame_size is None:
                nearby = any(crop.adjacent(reference) for reference, _ in references[index])
            else:
                nearby = max(
                    (proximity(crop.box, obs.point, frame_size) for _, obs in references[index] if obs.point),
                    default=0,
                )
            scores.append(min(1, global_score + bonus * nearby))
        vectors[crop.id] = tuple(scores)
    return vectors


def crop_utilities(priors, available, history, unresolved, bonus=0, miss_strength=0,
                   frame_size=None):
    """The PDF's one-crop potential with optional soft negative evidence."""
    vectors = crop_evidence_scores(priors, available, history, unresolved, bonus,
                                   miss_strength, frame_size)
    return {crop_id: sum(scores) / len(scores) for crop_id, scores in vectors.items()}


def proximity(box, point, frame_size):
    """Bounded decay from a localized reference to each candidate rectangle."""
    x, y = point
    width, height = frame_size
    dx = max(box.left - x, x - box.right, 0) / width
    dy = max(box.top - y, y - box.bottom, 0) / height
    return max(0, 1 - hypot(dx, dy) / 0.25)


def center_order(crops, width, height):
    def distance(crop):
        x, y = crop.box.center
        return round(hypot(x / width - 0.5, y / height - 0.5), 12), crop.id

    return sorted(crops, key=distance)


def oracle_crops(crops, targets):
    """Minimum crop cover, with framing margin used to break ties."""
    useful = [crop for crop in crops if any(crop.box.covers(box) for box in targets)]
    for count in range(1, len(targets) + 1):
        complete = [
            combo for combo in combinations(useful, count)
            if all(any(crop.box.covers(box) for crop in combo) for box in targets)
        ]
        if complete:
            def margin(combo):
                return sum(
                    max(
                        min(box.left - crop.box.left, box.top - crop.box.top,
                            crop.box.right - box.right, crop.box.bottom - box.bottom)
                        for crop in combo if crop.box.covers(box)
                    )
                    for box in targets
                )

            return list(max(complete, key=margin))
    return []


def observation_matches(crop, observation, target):
    if observation.status != "present" or not crop.box.covers(target):
        return False
    if observation.point is None:
        return False
    x, y = observation.point
    x_margin = max(8, 0.05 * crop.box.width)
    y_margin = max(8, 0.05 * crop.box.height)
    return (
        target.left - x_margin <= x <= target.right + x_margin
        and target.top - y_margin <= y <= target.bottom + y_margin
    )


def verify_sightings(history, priors, *, score_ratio=0.5):
    """Keep weak spatial detections provisional until another tile corroborates them."""
    if not history:
        return []
    count = len(history[0][1])
    reference_scores = [max(scores[index] for scores in priors.values()) for index in range(count)]
    supported = []
    for crop, observations in history:
        filtered = []
        for index, observation in enumerate(observations):
            weak = (
                observation.status == "present"
                and priors[crop.id][index] < score_ratio * reference_scores[index]
            )
            if weak and not any(
                other.id != crop.id and matching_sightings(crop, observation, other, other_obs[index])
                for other, other_obs in history
            ):
                observation = Observation("uncertain")
            filtered.append(observation)
        supported.append((crop, filtered))
    return supported


def matching_sightings(first_crop, first, second_crop, second):
    if not first.point or second.status != "present" or not second.point:
        return False
    first_x, first_y = first.point
    second_x, second_y = second.point
    x_margin = max(8, 0.10 * min(first_crop.box.width, second_crop.box.width))
    y_margin = max(8, 0.10 * min(first_crop.box.height, second_crop.box.height))
    return first_crop.box.intersection(second_crop.box) > 0 and (
        abs(first_x - second_x) <= x_margin and abs(first_y - second_y) <= y_margin
    )


def corroborate_locations(history):
    """Require a repeated location when inspections disagree about a referent."""
    if not history:
        return []
    accepted = [(crop, list(observations)) for crop, observations in history]
    for index in range(len(history[0][1])):
        sightings = [
            (i, crop, observations[index]) for i, (crop, observations) in enumerate(history)
            if observations[index].status == "present"
        ]
        if len(sightings) < 2:
            continue
        support = {
            i: sum(i == j or matching_sightings(crop, obs, other, other_obs)
                   for j, other, other_obs in sightings)
            for i, crop, obs in sightings
        }
        strongest = max(support.values())
        for i, count in support.items():
            if strongest < 2 or count < strongest:
                accepted[i][1][index] = Observation("uncertain")
    return accepted


def zoom_sightings(history, verdicts):
    """Rejected or unlocalizable claims cannot certify a spatial answer."""
    return [
        (crop, [
            Observation("uncertain")
            if observation.status == "present" and (
                observation.point is None or verdicts.get((crop.id, index)) is False
            )
            else observation
            for index, observation in enumerate(observations)
        ])
        for crop, observations in history
    ]


def unverified_support(support, verdicts):
    return [(crop_id, index) for index, crop_id in enumerate(support)
            if verdicts.get((crop_id, index)) is not True]


def distinct_sightings(history, priors=None):
    """A duplicate point cannot locate two distinct spatial referents."""
    maxima = [max(scores[index] for scores in priors.values()) for index in range(2)] if priors else None
    accepted = []
    for crop, observations in history:
        if len(observations) == 2:
            first, second = observations
            if first.point is not None and first.point == second.point:
                resolved = [Observation("uncertain"), Observation("uncertain")]
                if maxima and all(maxima):
                    strengths = [value / upper for value, upper in zip(priors[crop.id], maxima)]
                    stronger = max(range(2), key=strengths.__getitem__)
                    if strengths[stronger] > 2 * strengths[1 - stronger]:
                        resolved[stronger] = observations[stronger]
                observations = resolved
        accepted.append((crop, observations))
    return accepted
