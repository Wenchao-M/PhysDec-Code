"""Which round the loop ships.

The scalar score is a negotiation between competing goods, and every term in it
can be outbid by another. That is the right behaviour while the model is still
editing -- a slightly worse joint for a much better silhouette is a trade worth
taking -- and the wrong behaviour at the end, where a decomposition that falls
apart is not a slightly worse product but a broken one. These cases are the
margins where the two rules disagree.
"""

import pytest

from physdec.agent import Round, select_best
from physdec.superquadric import PrimitiveSet, Superquadric


def ps():
    return PrimitiveSet([Superquadric(name="a", size=(0.2, 0.2, 0.2), shape=(0.2, 0.2),
                                      rotation_deg=(0, 0, 0), position=(0, 0, 0))])


def rnd(index, score, pieces=1, drop=None, check=None):
    metrics = {"connected_pieces": pieces}
    if drop is not None:
        metrics["physics"] = {"max_part_movement": drop}
    if check is not None:
        metrics["support_check"] = {"test": "wall", "ok": check[0], "reason": check[1]}
    return Round(index, ps(), metrics, score)


def test_highest_score_wins_when_every_round_holds_together():
    assert select_best([rnd(0, -1.0), rnd(1, -0.5), rnd(2, -0.9)]) == (1, None)


def test_a_split_loses_to_a_sound_round_it_outscores():
    # display_2: the split round won by 0.0007 because a Chamfer gain of 0.051
    # very nearly cancelled the 0.05 split penalty.
    best, vetoed = select_best([rnd(2, -0.8580), rnd(3, -0.8573, pieces=2)])
    assert (best, vetoed) == (0, 1)


def test_toppling_is_vetoed_too_even_by_a_wide_score_margin():
    # chair_0: the round that stayed upright was 0.15 worse on Chamfer, which no
    # penalty term would have overcome, and it is still the one to keep.
    best, vetoed = select_best([rnd(0, -1.3015, drop=0.48), rnd(2, -1.4526, drop=0.0002)])
    assert (best, vetoed) == (1, 0)


def test_the_veto_never_empties_the_field():
    # An object that does not stand on a floor at all, or a run without MuJoCo:
    # nothing is sound, so the score decides and no round is overruled.
    assert select_best([rnd(0, -1.0, drop=0.9), rnd(1, -0.7, drop=0.8)]) == (1, None)


@pytest.mark.parametrize("drop,expected", [(None, True), (0.0, True), (0.004, True),
                                           (0.006, False), (1.0, False)])
def test_missing_settling_numbers_are_not_read_as_failure(drop, expected):
    # A wall lamp is never stood up, so its report has no settling fields; that
    # absence must not veto every round of every non-standing object.
    assert rnd(0, 0.0, drop=drop).stands_up is expected


def test_a_failed_support_check_is_vetoed_like_a_fall():
    # A sconce is never dropped, but one that meets its wall at a point is no more
    # deliverable than a chair that tips over, however much better it scores.
    point = rnd(1, -0.5, check=(False, "only 0.4% of its outline reaches the wall"))
    plate = rnd(0, -0.9, check=(True, "its back meets the wall over 35% of its outline"))
    assert select_best([plate, point]) == (0, 1)


@pytest.mark.parametrize("ok,expected", [(True, True), (None, True), (False, False)])
def test_a_support_check_with_nothing_to_judge_is_not_a_failure(ok, expected):
    # ok None: an empty set, or a hang that went unstable -- nothing contradicts the round.
    assert rnd(0, 0.0, check=(ok, "")).stands_up is expected
