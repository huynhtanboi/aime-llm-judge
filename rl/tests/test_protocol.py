"""PLAN_N 5.2 unit tests for the reward / advantage / shuffle / loss-denominator logic of rl/train_onpolicy.py.
CPU only (run: .venv/bin/python -m pytest -q rl/tests/test_protocol.py). The module sets CUDA_VISIBLE_DEVICES on import,
which is harmless here."""
import os
import random
import sys
from collections import Counter

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.environ.setdefault("CUDA_VISIBLE_DEVICES_ALL", "0")
import train_onpolicy as P  # noqa: E402


def S(kind, idx=0):
    """A sample of the given label: GC / SC / IC (wrong answer) / NA (no final answer) / UNK (correct, no verdict)."""
    base = {"sample_idx": idx, "finish_reason": "stop", "pred": 7, "text": ""}
    if kind == "GC":
        return {**base, "answer_ok": True, "process_ok": True, "errors": []}
    if kind == "SC":
        return {**base, "answer_ok": True, "process_ok": False, "errors": [{"type": "E2", "start_step": 3}]}
    if kind == "IC":
        return {**base, "answer_ok": False, "process_ok": None}
    if kind == "NA":
        return {**base, "answer_ok": False, "pred": None, "finish_reason": "length", "process_ok": None}
    if kind == "UNK":
        return {**base, "answer_ok": True, "process_ok": None}
    raise ValueError(kind)


def group(*kinds):
    return [S(k, i) for i, k in enumerate(kinds)]


def rewards(rule, samples, **kw):
    return P.rewards_for(rule, samples, random.Random(0), **kw)


# ---- reward mapping -----------------------------------------------------------------------------------------------

def test_outcome_hard_and_c_mapping():
    g = group("GC", "SC", "IC", "NA")
    assert rewards("answer", g) == [1.0, 1.0, 0.0, 0.0]                       # Outcome (1,1,0); no answer 0
    assert rewards("clean_pen", g) == [1.0, 0.0, 0.0, 0.0]                    # Hard (1,0,0)
    assert rewards("gate", g, sc_reward=0.0) == [1.0, 0.0, 0.0, 0.0]          # gate c=0 == Hard
    assert rewards("gate", g, sc_reward=1.0) == [1.0, 1.0, 0.0, 0.0]          # gate c=1 == Outcome
    assert rewards("gate", g, sc_reward=0.5) == [1.0, 0.5, 0.0, 0.0]          # FAPO-style (1, 0.5, 0)


def test_unknown_verdict_is_none_not_sc():
    g = group("GC", "UNK", "IC")
    assert rewards("gate", g) == [1.0, None, 0.0]
    assert rewards("clean_pen", g) == [1.0, None, 0.0]
    assert P.label_of(S("UNK")) == "UNK"


# ---- deletion vs zeroing ------------------------------------------------------------------------------------------

def test_deletion_changes_eligible_set_zeroing_keeps_it():
    g = group("GC", "SC", "IC")
    deleted = rewards("clean", g)              # legacy "only GC": SC excluded from the loss AND the group mean
    zeroed = rewards("clean_pen", g)
    assert deleted == [1.0, None, 0.0]
    assert zeroed == [1.0, 0.0, 0.0]
    adv_d, _ = P.advantages(deleted, "none")
    adv_z, _ = P.advantages(zeroed, "none")
    assert adv_d[1] is None and adv_z[1] == pytest.approx(-1 / 3)
    assert adv_d[0] == pytest.approx(0.5) and adv_z[0] == pytest.approx(2 / 3)   # mean over 2 vs over 3 samples


# ---- centering ------------------------------------------------------------------------------------------------------

def test_group_centering():
    assert P.advantages([0.0, 0.0, 0.0], "none")[0] == [None, None, None]        # all equal: no PG signal
    assert P.advantages([1.0, 1.0, 1.0], "none")[0] == [None, None, None]
    adv, sd = P.advantages([1.0, 0.0, 0.0], "none")
    assert sum(adv) == pytest.approx(0.0) and adv == pytest.approx([2 / 3, -1 / 3, -1 / 3])
    adv_std, _ = P.advantages([1.0, 0.0, 0.0], "std")
    assert sum(adv_std) == pytest.approx(0.0, abs=1e-9) and adv_std[0] > adv[0]    # std-normalised is scaled up here


def test_plan_sanity_numbers():
    graded = [1, 1, 0.91, 0.91, 0, 0]
    adv, _ = P.advantages(graded, "none")
    assert sum(graded) / 6 == pytest.approx(0.6367, abs=1e-4)
    assert adv[2] == pytest.approx(0.2733, abs=1e-4)              # SC gets a POSITIVE advantage under the graded reward
    adv_h, _ = P.advantages([1, 1, 0, 0, 0, 0], "none")
    assert adv_h[2] == pytest.approx(-1 / 3)                        # and -0.3333 under Hard


# ---- shuffle --------------------------------------------------------------------------------------------------------

def test_shuffle_keeps_ic_and_the_multiset():
    for kinds in [("GC", "GC", "SC", "IC"), ("GC", "SC", "SC", "SC", "IC", "NA"), ("GC", "SC"), ("SC", "SC", "IC")]:
        for seed in range(20):
            g = group(*kinds)
            before = [P.label_of(s) for s in g]
            ok, changed = P.shuffle_gate(g, random.Random(seed))
            after = [P.label_of(s) for s in g]
            for b, a in zip(before, after):
                if b == "IC":
                    assert a == "IC"                                               # wrong rollouts never touched
            assert Counter(x for x in before if x != "IC") == Counter(x for x in after if x != "IC")   # multiset kept
            assert changed == sum(b != a for b, a in zip(before, after))
            for s, b in zip(g, before):
                if b != "IC":
                    assert P.label_of({**s, "process_ok": s["process_ok_true"]}) == b                # true label kept


def test_shuffle_is_a_uniform_permutation_not_a_flip():
    # GC, SC, IC: exactly two correct rollouts. Over many seeds the labels must stay as they were about half the time.
    kept = 0
    n = 400
    for seed in range(n):
        g = group("GC", "SC", "IC")
        ok, changed = P.shuffle_gate(g, random.Random(seed))
        assert ok
        kept += changed == 0
    assert 0.4 < kept / n < 0.6


def test_shuffle_reports_unshuffleable_groups():
    assert P.shuffle_gate(group("GC", "GC", "IC"), random.Random(1))[0] is False      # all GC
    assert P.shuffle_gate(group("SC", "SC"), random.Random(1))[0] is False            # all SC
    assert P.shuffle_gate(group("GC", "IC", "IC"), random.Random(1))[0] is False      # one correct rollout
    assert P.shuffle_gate(group("GC", "SC", "IC"), random.Random(1))[0] is True


def test_shuffle_then_gate_reward_keeps_reward_multiset():
    g = group("GC", "GC", "SC", "IC", "NA")
    r0 = rewards("gate", g)
    P.shuffle_gate(g, random.Random(3))
    r1 = rewards("gate", g)
    assert Counter(r0) == Counter(r1)
    assert r1[3] == 0.0 and r1[4] == 0.0


# ---- loss denominator ---------------------------------------------------------------------------------------------

def test_loss_denominators():
    # two rollouts with the same per-token loss but different lengths: the "tokens" rule is a per-token mean, the
    # "fixed" rule divides by the constant B*G*L_max regardless of the lengths
    tok_loss = 0.5
    lengths = [100, 300]
    total = sum(tok_loss * n for n in lengths)
    assert total / sum(lengths) == pytest.approx(0.5)
    B, G, Lmax = 8, 16, 16384
    fixed = total / (B * G * Lmax)
    assert fixed == pytest.approx(200 / (8 * 16 * 16384))
    lengths2 = [100, 3000]
    total2 = sum(tok_loss * n for n in lengths2)
    assert total2 / sum(lengths2) == pytest.approx(0.5)            # tokens rule: unchanged by length
    assert total2 / (B * G * Lmax) > fixed                           # fixed rule: longer rollouts weigh more


def test_first_error_and_no_answer():
    assert P.first_error(S("GC")) == "C0"
    assert P.first_error(S("SC")) == "E2"
    assert P.first_error(S("UNK")) is None
    assert P.has_answer(S("GC")) and not P.has_answer(S("NA"))
