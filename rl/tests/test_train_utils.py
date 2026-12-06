"""CPU tests for the model-independent parts of rl/ (run: python -m pytest -q rl/tests)."""
import gzip
import json
import os
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import train_grpo as T  # noqa: E402
from common import SETTINGS, answer_ok, extract_answer_strict, outcome_label  # noqa: E402


def _shard(path, groups):
    with gzip.open(path, "wt") as f:
        for gid, oks in groups.items():
            samples = [{"sample_idx": i, "response_ids": [1, 2, 3 + i], "answer_ok": ok, "finish_reason": "stop"}
                       for i, ok in enumerate(oks)]
            f.write(json.dumps({"id": gid, "gt": 1, "prompt_ids": [7, 8], "samples": samples}) + "\n")


def test_answer_parsing():
    assert extract_answer_strict("Step 1: x\n\nANSWER: 033") == 33
    assert extract_answer_strict("ANSWER: 12\nwait") is None
    assert not answer_ok("ANSWER: 5", 5, finish_reason="length")
    assert answer_ok("ANSWER: **5**", "005")


def test_buffer_setting_c(tmp_path):
    p = tmp_path / "s.jsonl.gz"
    _shard(p, {"p-mixed": [True, False, False, True], "p-allright": [True] * 4, "p-allwrong": [False] * 4})
    groups, stats = T.load_buffer([str(p)], "C")
    assert [g["id"] for g in groups] == ["p-mixed"]
    assert stats["groups_skipped"] == 2 and stats["seqs_used"] == 4
    adv = [s["adv"] for s in groups[0]["seqs"]]
    assert abs(sum(adv)) < 1e-6 and abs(sum(a * a for a in adv) / 4 - 1) < 1e-4
    assert adv[0] > 0 > adv[1]


def test_buffer_settings_a_b(tmp_path):
    p = tmp_path / "s.jsonl.gz"
    _shard(p, {"q": [True, True, False, False]})
    with pytest.raises(ValueError):
        T.load_buffer([str(p)], "A")
    labels = {("q", 0): True, ("q", 1): False}          # sample 0 = GC, sample 1 = SC
    ga, _ = T.load_buffer([str(p)], "A", labels)
    gb, _ = T.load_buffer([str(p)], "B", labels)
    assert [s["label"] for s in ga[0]["seqs"]] == ["GC", "IC", "IC"]
    assert [s["label"] for s in gb[0]["seqs"]] == ["SC", "IC", "IC"]
    assert outcome_label(True) == "AC" and SETTINGS["C"]["AC"] == 1.0


def test_schedule_and_ranks():
    steps = T.build_schedule(10, epochs=2, groups_per_step=4, seed=0)
    assert len(steps) == 6
    for ep in (0, 1):
        assert sorted(i for e, g in steps if e == ep for i in g) == list(range(10))
    items = list(range(13))
    ranks = T.assign_to_ranks(items, 4, length=lambda x: x)
    assert len({len(r) for r in ranks}) == 1
    assert sorted(x for r in ranks for x in r if x is not None) == items
    loads = [sum(x for x in r if x is not None) for r in ranks]
    assert max(loads) - min(loads) <= 12


class _TinyText(torch.nn.Module):
    def __init__(self, vocab=50, hidden=16):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(vocab, hidden)
        self.mix = torch.nn.Linear(hidden, hidden)

    def forward(self, input_ids, use_cache=False):
        h = torch.tanh(self.mix(self.embed_tokens(input_ids))).cumsum(1)   # causal
        return SimpleNamespace(last_hidden_state=h)


def test_policy_logp_matches_full_softmax():
    torch.manual_seed(0)
    text = _TinyText()
    head = torch.nn.Linear(16, 50, bias=False)
    ids = torch.randint(0, 50, (1, 23))
    n_prompt = 5
    pol = T.Policy(text, head, chunk=4)
    lp, ent = pol(ids, n_prompt)
    logits = head(text(ids).last_hidden_state[0])
    ref = torch.log_softmax(logits.float(), -1)[n_prompt - 1:-1].gather(-1, ids[0, n_prompt:, None]).squeeze(-1)
    assert lp.shape == (23 - n_prompt,)
    assert torch.allclose(lp, ref, atol=1e-5)
    p = torch.softmax(logits[n_prompt - 1:-1], -1)
    assert torch.allclose(ent, -(p * p.log()).sum(-1), atol=1e-4)
    # gradients through the checkpointed chunks equal the unchunked ones
    lp.sum().backward()
    g_chunk = head.weight.grad.clone()
    head.weight.grad = None
    ref2 = torch.log_softmax(head(text(ids).last_hidden_state[0]), -1)[n_prompt - 1:-1].gather(
        -1, ids[0, n_prompt:, None]).sum()
    ref2.backward()
    assert torch.allclose(g_chunk, head.weight.grad, atol=1e-5)


def test_write_hf_checkpoint(tmp_path):
    from safetensors.torch import load_file, save_file
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    s1 = {"model.language_model.layers.0.w": torch.ones(2, 2, dtype=torch.bfloat16),
          "model.visual.blocks.0.w": torch.full((3,), 2.0, dtype=torch.bfloat16)}
    s2 = {"mtp.fc.weight": torch.zeros(2), "lm_head.weight": torch.ones(4, 2, dtype=torch.bfloat16),
          "model.language_model.embed_tokens.weight": torch.ones(4, 2, dtype=torch.bfloat16)}
    save_file(s1, str(src / "model-1.safetensors"))
    save_file(s2, str(src / "model-2.safetensors"))
    wm = {k: "model-1.safetensors" for k in s1} | {k: "model-2.safetensors" for k in s2}
    (src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}))
    (src / "config.json").write_text("{}")
    trained = {"model.language_model.layers.0.w": torch.full((2, 2), 5.0),
               "model.language_model.embed_tokens.weight": torch.full((4, 2), 3.0),
               "lm_head.weight": torch.full((4, 2), 4.0), "model.language_model.rotary.inv_freq": torch.ones(1)}
    replaced, unknown = T.write_hf_checkpoint(trained, str(src), str(out))
    assert replaced == 3 and unknown == ["model.language_model.rotary.inv_freq"]
    o1, o2 = load_file(str(out / "model-1.safetensors")), load_file(str(out / "model-2.safetensors"))
    assert o1["model.language_model.layers.0.w"].dtype == torch.bfloat16
    assert float(o1["model.language_model.layers.0.w"][0, 0]) == 5.0
    assert float(o1["model.visual.blocks.0.w"][0]) == 2.0 and float(o2["lm_head.weight"][0, 0]) == 4.0
    assert (out / "config.json").exists() and (out / "model.safetensors.index.json").exists()
    with pytest.raises(KeyError):
        T.write_hf_checkpoint({"lm_head.weight": torch.ones(4, 2)}, str(src), str(tmp_path / "bad"))
    assert T.checkpoint_name("text_model.layers.3.mlp.up_proj.weight") == "model.language_model.layers.3.mlp.up_proj.weight"


def test_paired_buffer(tmp_path):
    p = tmp_path / "s.jsonl.gz"
    # q1: 3 GC, 1 SC, 4 IC -> k = 1;  q2: 2 GC, 2 SC, 2 IC -> k = 2;  q3: GC only + IC -> skipped;  q4: no IC -> skipped
    _shard(p, {"q1": [True] * 4 + [False] * 4, "q2": [True] * 4 + [False] * 2, "q3": [True, True, False],
               "q4": [True] * 3})
    labels = {("q1", 0): True, ("q1", 1): True, ("q1", 2): True, ("q1", 3): False,
              ("q2", 0): True, ("q2", 1): True, ("q2", 2): False, ("q2", 3): False,
              ("q3", 0): True, ("q3", 1): True, ("q4", 0): True, ("q4", 1): False, ("q4", 2): True}
    out = {s: T.load_buffer([str(p)], s, labels, paired=True, pair_seed=0) for s in "ABC"}
    for s, (groups, stats) in out.items():
        assert [g["id"] for g in groups] == ["q1", "q2"], s
        assert stats["groups_skipped"] == 2 and stats["positives_used"] == 3 and stats["pairs_k"] == 3
    a, b, c = (out[s][0] for s in "ABC")
    for ga, gb, gc_ in zip(a, b, c):
        pos = lambda g, lab: [x["sample_idx"] for x in g["seqs"] if x["label"] == lab]   # noqa: E731
        assert len(pos(ga, "GC")) == len(pos(gb, "SC")) and not pos(ga, "SC") and not pos(gb, "GC")
        assert pos(ga, "IC") == pos(gb, "IC") == pos(gc_, "IC")        # same negatives in every arm
        assert len([x for x in gc_["seqs"] if x["reward"] > 0]) == len(pos(ga, "GC"))
        assert set(pos(gb, "SC")) <= {i for i in range(8) if labels.get((gb["id"], i)) is False}
    # unpaired A on the same data uses q1, q2 and q3 (q3 has GC and IC) with all GC positives
    ga_all, st = T.load_buffer([str(p)], "A", labels)
    assert [g["id"] for g in ga_all] == ["q1", "q2", "q3"] and st["positives_used"] == 7
    with pytest.raises(ValueError):
        T.load_buffer([str(p)], "C", None, paired=True)


def _shard2(path, groups, offset=0, truncated=()):
    """Like _shard, with sample_idx offset and a set of (gid, local_idx) that are length-truncated."""
    with gzip.open(path, "wt") as f:
        for gid, oks in groups.items():
            samples = [{"sample_idx": i + offset, "response_ids": [1, 2, 3 + i], "answer_ok": ok,
                        "finish_reason": "length" if (gid, i) in truncated else "stop"} for i, ok in enumerate(oks)]
            f.write(json.dumps({"id": gid, "gt": 1, "prompt_ids": [7, 8], "samples": samples}) + "\n")


def test_merge_runs_and_exclude_truncated(tmp_path):
    p1, p2 = tmp_path / "a.jsonl.gz", tmp_path / "b.jsonl.gz"
    # run 1: q has 2 correct, 2 wrong (both wrong truncated); run 2 adds 2 correct + 1 finished-wrong + 1 truncated
    _shard2(p1, {"q": [True, True, False, False]}, truncated={("q", 2), ("q", 3)})
    _shard2(p2, {"q": [True, True, False, False]}, offset=4, truncated={("q", 3)})
    groups = T.read_groups([str(p1), str(p2)])
    assert len(groups) == 1 and [s["sample_idx"] for s in groups[0]["samples"]] == list(range(8))
    with pytest.raises(ValueError):          # same sample_idx twice -> refuse
        T.read_groups([str(p1), str(p1)])
    labels = {("q", 0): True, ("q", 1): False, ("q", 4): True, ("q", 5): False}
    # with truncated counted as IC: 5 negatives; excluding them: only sample 6 is a negative
    g_all, st_all = T.load_buffer([str(p1), str(p2)], "C", labels, paired=True)
    g_fin, st_fin = T.load_buffer([str(p1), str(p2)], "C", labels, paired=True, exclude_truncated=True)
    neg = lambda g: sorted(s["sample_idx"] for s in g[0]["seqs"] if s["reward"] == 0)   # noqa: E731
    assert neg(g_all) == [2, 3, 6, 7] and neg(g_fin) == [6]
    assert st_fin["truncated_excluded"] == 3 and st_fin["pairs_k"] == 2
    # a group whose only negatives are truncated disappears under exclude_truncated
    p3 = tmp_path / "c.jsonl.gz"
    _shard2(p3, {"r": [True, True, False]}, truncated={("r", 2)})
    _, st = T.load_buffer([str(p3)], "C", {("r", 0): True, ("r", 1): False}, paired=True, exclude_truncated=True)
    assert st.get("groups_used", 0) == 0 and st["groups_skipped"] == 1
