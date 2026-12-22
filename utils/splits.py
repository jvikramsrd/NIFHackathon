"""Train/validation split helpers (pure python; no heavy dependencies)."""
import random
from typing import Dict, Hashable, List, Optional, Sequence, Set, Tuple


def n_val_groups(n_groups: int, val_fraction: float) -> int:
    """Number of groups (rasters) to hold out; always leaves >= 1 for training.

    Returns 0 when there is only one group (a group-level split is impossible).
    """
    if n_groups <= 1:
        return 0
    return min(n_groups - 1, max(1, round(n_groups * float(val_fraction))))


def stratified_pick(names_sorted: Sequence[Hashable], n_pick: int, rng: random.Random) -> list:
    """Pick exactly ``n_pick`` distinct items spread evenly over a sorted sequence.

    The sorted order (e.g. by foreground ratio) is cut into ``n_pick`` contiguous,
    non-empty segments and one item is drawn at random from each, so the selection
    covers the whole range instead of one end of it.
    """
    n = len(names_sorted)
    n_pick = max(0, min(int(n_pick), n))
    if n_pick == 0:
        return []
    bounds = [(j * n) // n_pick for j in range(n_pick + 1)]  # strictly increasing
    return [names_sorted[rng.randrange(bounds[j], bounds[j + 1])] for j in range(n_pick)]


def choose_val_groups(
    group_names: Sequence[Hashable],
    n_val: int,
    group_classes: Dict[Hashable, Set[int]],
    seed: int,
    max_tries: int = 200,
) -> Tuple[List[Hashable], bool]:
    """Randomly choose ``n_val`` validation groups so that every class that exists
    anywhere appears in BOTH the training and the validation side.

    Tries up to ``max_tries`` deterministic shuffles (seed, seed+1, ...). Returns
    ``(val_groups, fully_covered)``; if no shuffle covers every class the one with
    the best coverage is returned and ``fully_covered`` is False.
    """
    names = sorted(group_names, key=str)
    all_classes: Set[int] = set()
    for g in names:
        all_classes |= set(group_classes.get(g, ()))
    if n_val <= 0 or n_val >= len(names):
        return list(names[:max(0, n_val)]), True

    best: Optional[List[Hashable]] = None
    best_score = -1
    for t in range(max_tries):
        order = list(names)
        random.Random(seed + t).shuffle(order)
        val, trn = order[:n_val], order[n_val:]
        vc: Set[int] = set()
        tc: Set[int] = set()
        for g in val:
            vc |= set(group_classes.get(g, ()))
        for g in trn:
            tc |= set(group_classes.get(g, ()))
        score = len(vc & all_classes) + len(tc & all_classes)
        if score > best_score:
            best, best_score = val, score
        if vc >= all_classes and tc >= all_classes:
            return val, True
    return list(best or []), False
