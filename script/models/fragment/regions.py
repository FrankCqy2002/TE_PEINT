"""Coordinate-preserving observation regions, independent of training objective."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ObservedPairRegion:
    """A shared observed interval with internal insertions/deletions retained.

    The first/last jointly observed A/C/G/T columns anchor the interval. Any
    unobserved terminal flank lies outside the interval and is not counted as a
    biological deletion. This is a coordinate definition, not proof of homology.
    """

    alignment_start: int
    alignment_end: int
    source_start: int
    source_end: int
    target_start: int
    target_end: int
    source_sequence: str
    target_sequence: str
    shared_known_bases: int
    identity: float
    internal_gap_bases: int
    source_unknown_bases: int
    target_unknown_bases: int
    source_unscored_terminal_bases: int
    target_unscored_terminal_bases: int

    @classmethod
    def from_alignment(cls, source, target):
        if len(source) != len(target) or set(source + target) - set("ACGTN-"):
            raise ValueError("Expected equally sized DNA alignment rows")
        shared = [
            i
            for i, (a, b) in enumerate(zip(source, target))
            if a in "ACGT" and b in "ACGT"
        ]
        if not shared:
            return None
        left, right = shared[0], shared[-1] + 1
        sx, sy = source[left:right], target[left:right]
        x, y = sx.replace("-", ""), sy.replace("-", "")
        xstart = sum(c != "-" for c in source[:left])
        ystart = sum(c != "-" for c in target[:left])
        return cls(
            left,
            right,
            xstart,
            xstart + len(x),
            ystart,
            ystart + len(y),
            x,
            y,
            len(shared),
            sum(source[i] == target[i] for i in shared) / len(shared),
            sum((a == "-") != (b == "-") for a, b in zip(sx, sy)),
            x.count("N"),
            y.count("N"),
            len(source.replace("-", "")) - len(x),
            len(target.replace("-", "")) - len(y),
        )

    def metadata(self):
        result = asdict(self)
        result.pop("source_sequence")
        result.pop("target_sequence")
        return result


class SpeciesGroupWeighting:
    """Equal target species, groups within species, copies, then source partners.

    The last two levels prevent a copy gaining weight merely by having more
    candidate partners. Reverse directions have the target's appropriate weight.
    No subfamily label participates. Weights sum to one over the supplied rows.
    """

    @staticmethod
    def weights(rows):
        if not rows:
            raise ValueError("Cannot weight an empty evaluation population")
        hierarchy = {}
        for index, row in enumerate(rows):
            hierarchy.setdefault(row["target_species"], {}).setdefault(
                row["target_group"], {}
            ).setdefault(row["target_id"], []).append(index)
        weights = [0.0] * len(rows)
        for groups in hierarchy.values():
            for copies in groups.values():
                for indices in copies.values():
                    weight = 1 / (
                        len(hierarchy) * len(groups) * len(copies) * len(indices)
                    )
                    for index in indices:
                        weights[index] = weight
        return weights

    @classmethod
    def mean(cls, rows, field="bits_per_base"):
        return sum(w * float(r[field]) for w, r in zip(cls.weights(rows), rows))
