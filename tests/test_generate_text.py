"""Tests for RulZ Generate Text (generate_text.py): the batching planner, the per-row sampler, the merge of
decoder calls, the reasoning split, the status line and the node's input handling.

ComfyUI's language-model classes are not installed here, so a small fake stands in for them:

* a prompt is `[[(ident, 1.0)] * length]`; the fake model "writes" ident times the token 10 + ident and then
  the stop token 1 (so a row's answer says which prompt it came from, whatever batch it landed in);
* `FakeClip.generate` goes through `FakeCond.generate` and `FakeTransformer.generate` the way ComfyUI's
  CLIP -> text encoder -> BaseGenerate chain does, so the module can replace `generate`/`sample_token`.
"""
import logging
import sys
import types

import pytest
import torch

from conftest import load

gt = load("generate_text")

STOP = 1
V = 32


def script(ident, step):
    return 10 + ident if step < ident else STOP


def answer(ident):
    """What the fake model writes for prompt `ident`, stop token included."""
    return [10 + ident] * ident + [STOP]


def prompt(ident, length=2):
    return [[(ident, 1.0)] * length]


class OOM(Exception):
    pass


class FakeBase:
    """Stand-in for ComfyUI's BaseGenerate."""

    flat = False  # True: every token equally likely, so only the sampler decides

    def processed_probs(self, logits, temperature, top_k, top_p, min_p):
        return torch.softmax(logits / temperature, dim=-1), None

    def sample_token(self, logits, *a, **k):
        return torch.argmax(logits, dim=-1, keepdim=True)

    def generate(self, embeds=None, do_sample=True, max_length=256, temperature=1.0, top_k=50, top_p=1.0, min_p=0.0,
                 repetition_penalty=1.0, seed=42, stop_tokens=None, initial_tokens=None, execution_dtype=None,
                 min_tokens=0, presence_penalty=0.0, mtp=None, **unknown):
        self.model.forward(embeds)
        if embeds.shape[0] > self.max_rows:
            raise OOM()
        self.batches.append(embeds.shape[0])
        out = []
        for step in range(max_length):
            logits = torch.zeros(embeds.shape[0], V)
            for r in range(embeds.shape[0]):
                if not self.flat:
                    logits[r, script(int(embeds[r, -1, 0]), step)] = 50.0
            feed = self.sample_token(logits, temperature, top_k, top_p, min_p, repetition_penalty, out, None,
                                     do_sample=do_sample, presence_penalty=presence_penalty)
            out.append(int(feed[0, 0]))
            if out[-1] in stop_tokens:
                break
        return out


class FakeModel:
    fixed_kv = True
    graph_dynamic_vbar_blocks = False
    prefetch_dynamic_vbars = False
    layers = []

    def __init__(self):
        self.config = types.SimpleNamespace(stop_tokens=[STOP])
        self.masks = []

    def forward(self, x, attention_mask=None):
        self.masks.append(attention_mask)


class FakeTransformer(FakeBase):
    def __init__(self, max_rows=99):
        self.model = FakeModel()
        self.max_rows = max_rows
        self.batches = []


class FakeCond:
    clip = "qw"

    def __init__(self, transformer):
        self.qw = types.SimpleNamespace(transformer=transformer)
        self.extra = {}  # ident -> extra kwargs this prompt's decoder call carries

    def generate(self, tokens, **kw):
        row = tokens[-1]
        ident = row[0][0]
        embeds = torch.full((1, len(row), 2), float(ident))
        extra = dict(self.extra.get(ident, {}))
        return self.qw.transformer.generate(
            embeds, kw["do_sample"], kw["max_length"], kw["temperature"], kw["top_k"], kw["top_p"], kw["min_p"],
            kw["repetition_penalty"], kw["seed"], stop_tokens=[STOP], initial_tokens=[],
            presence_penalty=kw.get("presence_penalty", 0.0), mtp=kw.get("mtp"), **extra)


class FakeClip:
    def __init__(self, transformer=None):
        self.transformer = transformer or FakeTransformer()
        self.cond_stage_model = FakeCond(self.transformer)
        self.patcher = types.SimpleNamespace(load_device=torch.device("cpu"))
        self.calls = []

    def generate(self, tokens, **kw):
        self.calls.append((tokens, kw))
        return self.cond_stage_model.generate(tokens, **kw)

    def decode(self, ids):
        return " ".join(str(i) for i in ids)


OPTIONS = dict(do_sample=False, max_length=16, temperature=1.0, top_k=50, top_p=1.0, min_p=0.0,
               repetition_penalty=1.0, presence_penalty=0.0, mtp=False)


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    llama = types.SimpleNamespace(BaseGenerate=FakeBase, penalty_active=lambda r, p: False,
                                  apply_penalty=lambda logits, r, p: logits - 5.0)
    monkeypatch.setattr(gt, "_llama", llama, raising=False)
    monkeypatch.setattr(gt, "_flash_decode", lambda model, device: False)
    import comfy.model_management as mm
    monkeypatch.setattr(mm, "OOM_EXCEPTION", OOM, raising=False)


@pytest.fixture
def ragged(monkeypatch):
    monkeypatch.setattr(gt, "_flash_decode", lambda model, device: True)


# ---------------------------------------------------------------- small helpers

def test_at_repeats_last_and_defaults():
    assert gt._at([1, 2, 3], 1) == 2
    assert gt._at([1, 2], 5) == 2
    assert gt._at([], 0, "d") == "d"
    assert gt._at(None, 0) is None


def test_same_covers_tensors_and_lists():
    a = torch.tensor([1, 2])
    assert gt._same(a, torch.tensor([1, 2]))
    assert not gt._same(a, torch.tensor([1, 3]))
    assert not gt._same(a, torch.tensor([1, 2, 3]))
    assert not gt._same(a, [1, 2])
    assert gt._same([a, 3], (torch.tensor([1, 2]), 3))
    assert not gt._same([a], [a, a])
    assert gt._same(None, None) and not gt._same(None, 0)


def test_is_plain_positions():
    assert gt._is_plain_positions(None, 4)
    assert gt._is_plain_positions(torch.arange(4).expand(3, 1, 4), 4)
    assert not gt._is_plain_positions(torch.arange(5), 4)
    assert not gt._is_plain_positions(torch.tensor([0, 1, 3, 4]), 4)
    assert not gt._is_plain_positions([0, 1, 2, 3], 4)


def test_fresh_copies_item_dicts_but_shares_tensors():
    img = torch.zeros(2)
    item = {"data": img}
    tokens = {"qwen": [[(5, 1.0), ({"data": img}, 1.0), item, 7]]}
    new = gt._fresh(tokens)
    assert new == tokens and new is not tokens
    new_item = new["qwen"][0][2]
    assert new_item is not item and new_item["data"] is img
    new["qwen"][0][1][0]["gone"] = True
    assert "gone" not in tokens["qwen"][0][1][0]
    plain = gt._fresh([[(1, 1.0)], [(2, 1.0)]])
    assert plain == [[(1, 1.0)], [(2, 1.0)]]


def test_shadow_restores_instance_and_class_attributes():
    class A:
        x = 1

    a = A()
    with gt._shadow(a, "x", 2):
        assert a.x == 2
    assert a.x == 1 and "x" not in a.__dict__
    a.x = 5
    with pytest.raises(RuntimeError):
        with gt._shadow(a, "x", 9):
            raise RuntimeError
    assert a.x == 5


def test_smallest_window():
    layers = [types.SimpleNamespace(sliding_attention=w) for w in (None, 512, 128, 0, True)]
    assert gt._smallest_window(types.SimpleNamespace(layers=layers)) == 128
    assert gt._smallest_window(types.SimpleNamespace(layers=[types.SimpleNamespace()])) is None
    assert gt._smallest_window(object()) is None


def test_decoder_lookup():
    clip = FakeClip()
    assert gt._decoder_of(clip) == (clip.transformer, clip.transformer.model)
    assert gt._decoder_of(object()) == (None, None)
    assert gt._decoder_in(types.SimpleNamespace(clip="x", x=types.SimpleNamespace(transformer=types.SimpleNamespace()))) == (None, None)


# ---------------------------------------------------------------- reasoning split, status

@pytest.mark.parametrize("text, want", [
    ("<think>plan</think>\n answer ", ("answer", "plan")),
    ("plan</think>answer", ("answer", "plan")),
    ("<think>cut off", ("", "cut off")),
    ("  <think>cut off", ("", "cut off")),
    ("no thinking here ", ("no thinking here", "")),
])
def test_split_reasoning_text(text, want):
    assert gt.split_reasoning(FakeClip(), prompt(1), "q", text) == want


def test_split_reasoning_prompt_already_opened_thinking():
    assert gt.split_reasoning(FakeClip(), prompt(1), "Think now <think>  ", "still thinking") == ("", "still thinking")


def test_split_reasoning_decodes_end_of_prompt_tokens():
    clip = FakeClip()
    clip.decode = lambda ids: "<think>" if ids == [1, 2, 3, 4] else "x"
    tokens = [[(i, 1.0) for i in range(10)] + [(1, 1.0), (2, 1.0), (3, 1.0), (4, 1.0)]]
    assert gt.split_reasoning(clip, tokens, "", "cut") == ("", "cut")
    assert gt.split_reasoning(clip, {"qwen": prompt(1)}, "", "cut") == ("cut", "")


def test_split_reasoning_survives_a_failing_decode():
    clip = FakeClip()

    def boom(ids):
        raise RuntimeError

    clip.decode = boom
    assert gt.split_reasoning(clip, prompt(1), "", " hi ") == ("hi", "")


def _report(**kw):
    base = {"rows": 1, "batches": 1, "largest": 1, "tokens": 10, "prompt_seconds": 0.0, "decode_seconds": 0.0,
            "steps": 0, "seconds": 2.0, "notes": []}
    base.update(kw)
    return base


def test_status_lines():
    assert gt._status(_report()) == "1 answer, 10 tokens in 2.0s  |  5 tokens/s overall"
    one = gt._status(_report(decode_seconds=1.0, steps=9))
    assert one == "1 answer, 10 tokens in 2.0s  |  9 tokens/s"
    many = gt._status(_report(rows=4, largest=4, tokens=44, decode_seconds=2.0, steps=20, notes=["a note"]), "vnote")
    assert many == "4 answers, 44 tokens in 2.0s  |  20 tokens/s over batches of up to 4 (10 steps/s)  |  a note  |  vnote"
    assert gt._status(_report(tokens=0, seconds=0.0)) == "1 answer, 0 tokens in 0.0s"


# ---------------------------------------------------------------- planner

def test_row_key_text_and_media():
    assert gt._row_key(prompt(1, 3)) == ((), 3)
    assert gt._row_key({"qwen": prompt(1, 3)}) == ((), 3)
    assert gt._row_key([]) == ((), 0)
    img = torch.zeros(1, 4, 4, 3)
    key = gt._row_key([[(1, 1.0), ({"data": img}, 1.0), (2.5, 1.0), ({"data": "audio"}, 1.0), torch.zeros(2)]])
    assert key == (((1, 4, 4, 3), "str", (2,)), 5)
    # the media signature, not the token count, tells an image of another size apart
    assert gt._row_key([[({"data": torch.zeros(1, 8, 8, 3)},)]]) != gt._row_key([[({"data": img},)]])


def test_plan_ragged_sorts_text_by_length_and_chunks():
    keys = [((), 5), ((), 2), ((), 9), ((), 2), ((), 5)]
    assert gt._plan(keys, 2, True) == [[1, 3], [0, 4], [2]]
    assert gt._plan(keys, 8, True) == [[1, 3, 0, 4, 2]]


def test_plan_not_ragged_groups_only_equal_lengths():
    keys = [((), 5), ((), 2), ((), 9), ((), 2), ((), 5), ((), 5)]
    assert gt._plan(keys, 2, False) == [[0, 4], [5], [1, 3], [2]]


def test_plan_media_rows_group_by_signature_and_come_after_text():
    img = ((1, 2, 2, 3),)
    other = ((1, 4, 4, 3),)
    keys = [(img, 6), ((), 3), (other, 6), (img, 6), (img, 6)]
    assert gt._plan(keys, 2, True) == [[1], [0, 3], [4], [2]]
    assert gt._plan(keys, 2, False) == [[0, 3], [4], [1], [2]]


def test_plan_covers_every_row_exactly_once():
    keys = [((), n % 4) for n in range(23)] + [(((1,),), n % 3) for n in range(7)]
    for ragged in (True, False):
        flat = sorted(i for g in gt._plan(keys, 3, ragged) for i in g)
        assert flat == list(range(len(keys)))
        assert all(len(g) <= 3 for g in gt._plan(keys, 3, ragged))


def _gpu_clip(free, loaded=100, size=100, layers=1000):
    clip = FakeClip()
    clip.patcher = types.SimpleNamespace(load_device=types.SimpleNamespace(type="cuda"),
                                         model_size=lambda: size, loaded_size=lambda: loaded)
    cfg = types.SimpleNamespace(num_hidden_layers=layers, num_key_value_heads=8, head_dim=128)
    return clip, types.SimpleNamespace(config=cfg), free


def test_rows_that_fit_sizes_the_batch_from_free_vram(monkeypatch):
    import comfy.model_management as mm
    clip, model, free = _gpu_clip(10 << 30)
    monkeypatch.setattr(mm, "get_free_memory", lambda device: free, raising=False)
    # per row: 1000 layers * 2 * 8 * 128 * 2 bytes * (10 + 90) positions = 409.6 MB; budget 0.6 * 10 GiB
    assert gt._rows_that_fit(clip, model, [((), 10)], 90, 64) == 15
    assert gt._rows_that_fit(clip, model, [((), 10)], 90, 4) == 4
    # an image counts MEDIA_TOKENS_GUESS positions
    assert gt._rows_that_fit(clip, model, [(((1,),), 10)], 90, 64) < 15
    # weights still to be loaded come off the free memory, and the budget never drops below 1 GiB
    clip.patcher.loaded_size = lambda: 0
    clip.patcher.model_size = lambda: 10 << 30
    assert gt._rows_that_fit(clip, model, [((), 10)], 90, 64) == (1 << 30) // 409_600_000
    # even one row that does not fit is still tried
    assert gt._rows_that_fit(clip, model, [((), 10)], 100_000, 64) == 1


def test_rows_that_fit_falls_back_to_the_asked_size(monkeypatch):
    import comfy.model_management as mm
    clip, model, _ = _gpu_clip(0)

    def boom(device):
        raise RuntimeError("no cuda")

    monkeypatch.setattr(mm, "get_free_memory", boom, raising=False)
    assert gt._rows_that_fit(clip, model, [((), 1)], 8, 7) == 7
    cpu = FakeClip()
    assert gt._rows_that_fit(cpu, model, [((), 1)], 8, 7) == 7
    assert gt._rows_that_fit(clip, types.SimpleNamespace(), [((), 1)], 8, 7) == 7
    assert gt._rows_that_fit(clip, model, [], 8, 7) == 7


# ---------------------------------------------------------------- _Rows

def _rows(seeds=(0,), stops=(STOP,), max_length=4, initial=None, exact=False):
    transformer = FakeBase()
    return gt._Rows(transformer, list(seeds), list(stops), max_length, torch.device("cpu"),
                    initial if initial is not None else [[] for _ in seeds], exact=exact)


def _pick(*tokens):
    """Logits that make argmax pick the given token for every row."""
    logits = torch.zeros(len(tokens), V)
    for r, t in enumerate(tokens):
        logits[r, t] = 9.0
    return logits


def _step(rows, logits):
    return rows(logits, 1.0, 0, 1.0, 0.0, 1.0, [], None, do_sample=False)


def test_rows_per_row_stop_and_filler_feed():
    rows = _rows(seeds=(0, 0, 0), max_length=5)
    # row 1 stops at step 1; row 0 never stops; row 2 stops at step 3
    feeds = [_step(rows, _pick(10, 11, 12)), _step(rows, _pick(10, STOP, 12)), _step(rows, _pick(10, 13, 12)),
             _step(rows, _pick(10, 14, STOP))]
    assert feeds[0][:, 0].tolist() == [10, 11, 12]
    # the finished row 1 is fed the filler (first id that is not a stop: 0), row 0 is not finished
    assert feeds[2][:, 0].tolist() == [10, 0, 12]
    # row 2 finishing does not stop the loop while row 0 still writes
    assert feeds[3][:, 0].tolist() == [10, 0, STOP]
    assert rows.results() == [[10, 10, 10, 10], [11, STOP], [12, 12, 12, STOP]]


def test_rows_row_zero_finishing_hides_the_stop_until_all_are_done():
    rows = _rows(seeds=(0, 0), max_length=4)
    f0 = _step(rows, _pick(STOP, 12))
    assert f0[:, 0].tolist() == [0, 12]  # row 0 is finished but the loop must go on
    f1 = _step(rows, _pick(5, STOP))
    assert f1[0, 0].item() == STOP  # every row is done: now row 0 tells the loop to stop
    assert rows.results() == [[STOP], [12, STOP]]


def test_rows_max_length_cuts_without_stop_token():
    rows = _rows(seeds=(0, 0), max_length=3)
    for t in ((10, 11), (10, 11), (10, 11)):
        _step(rows, _pick(*t))
    assert rows.results() == [[10, 10, 10], [11, 11, 11]]
    assert rows.ends.tolist() == [3, 3]


def test_rows_stop_on_last_allowed_step_keeps_the_stop_token():
    rows = _rows(seeds=(0,), max_length=2)
    _step(rows, _pick(10))
    _step(rows, _pick(STOP))
    assert rows.results() == [[10, STOP]]


def test_rows_results_before_the_end_only_return_written_steps():
    rows = _rows(seeds=(0, 0), max_length=8)
    _step(rows, _pick(10, 11))
    assert rows.results() == [[10], [11]]


def test_rows_several_stop_tokens_and_filler_avoids_them():
    rows = _rows(seeds=(0, 0), stops=(0, 1, 3), max_length=3)
    assert rows.filler.item() == 2
    _step(rows, _pick(3, 10))
    assert rows.results() == [[3], [10]]
    assert rows.ends.tolist() == [1, 3]


def test_rows_without_stop_tokens_is_an_error():
    with pytest.raises(ValueError, match="no token that ends an answer"):
        _rows(stops=())


def test_rows_wrong_row_count_is_an_error():
    rows = _rows(seeds=(0, 0))
    with pytest.raises(RuntimeError, match="1 rows for a batch of 2"):
        _step(rows, _pick(5))


def test_rows_seed_is_masked_to_64_bits():
    rows = _rows(seeds=(-1, 1 << 70))
    assert rows.seeds == [gt.MAX_SEED, 0]


def _sampling_logits(n_rows):
    # two equally likely tokens (7 and 8)
    logits = torch.full((n_rows, V), -1e9)
    logits[:, 7] = 0.0
    logits[:, 8] = 0.0
    return logits


def _sample_run(seeds, steps=12):
    rows = _rows(seeds=seeds, max_length=steps)
    for _ in range(steps):
        rows(_sampling_logits(len(seeds)), 1.0, 0, 1.0, 0.0, 1.0, [], None)
    return rows.results()


def test_rows_each_row_draws_from_its_own_seed_whatever_the_batch():
    alone = _sample_run([7])[0]
    assert set(alone) <= {7, 8} and len(set(alone)) == 2  # the seed does give both tokens
    first = _sample_run([7, 3, 9])
    second = _sample_run([4, 9, 7, 3])
    assert first[0] == alone and second[2] == alone
    assert first[1] == second[3] and first[2] == second[1]
    assert first[0] != first[1]


def test_rows_inverse_cdf_follows_the_rows_uniform_numbers():
    seed, steps = 5, 12
    draws = torch.rand(steps, generator=torch.Generator().manual_seed(seed))
    want = [7 if u < 0.5 else 8 for u in draws.tolist()]
    got = _sample_run([seed, seed + 1], steps)[0]
    assert got == want


def test_rows_zero_probability_tail_is_never_drawn():
    rows = _rows(seeds=(1, 2), max_length=40)
    logits = torch.full((2, V), -1e9)
    logits[:, 3] = 0.0
    for _ in range(40):
        rows(logits, 1.0, 0, 1.0, 0.0, 1.0, [], None)
    assert set(rows.results()[0]) == {3} and set(rows.results()[1]) == {3}


def test_rows_single_answer_draws_like_core_generate():
    steps = 8
    rows = _rows(seeds=(11,), max_length=steps, exact=True)
    probs = torch.softmax(_sampling_logits(1), dim=-1)
    generator = torch.Generator().manual_seed(11)
    want = [int(torch.multinomial(probs, 1, generator=generator)) for _ in range(steps)]
    for _ in range(steps):
        rows(_sampling_logits(1), 1.0, 0, 1.0, 0.0, 1.0, [], None)
    assert rows.results() == [want]
    # exact only applies to one row
    assert _rows(seeds=(1, 2), exact=True).exact is False


def test_rows_top_candidates_are_mapped_back_to_token_ids():
    class Top(FakeBase):
        def processed_probs(self, logits, *a):
            return torch.tensor([[0.0, 1.0]]), torch.tensor([[20, 21]])

    rows = gt._Rows(Top(), [3], [STOP], 2, torch.device("cpu"), [[]])
    rows(torch.zeros(1, V), 1.0, 0, 1.0, 0.0, 1.0, [], None)
    assert rows.results() == [[21]]


def test_rows_penalty_mask_follows_prompt_and_written_tokens(monkeypatch):
    monkeypatch.setattr(gt._llama, "penalty_active", lambda r, p: True)
    rows = _rows(seeds=(0, 0), max_length=3, initial=[[10], []])
    logits = torch.zeros(2, V)
    logits[:, 10] = 2.0
    logits[:, 11] = 1.0
    got = rows(logits, 1.0, 0, 1.0, 0.0, 1.5, [], None, do_sample=False)
    # row 0 used token 10 in its prompt so it is pushed down; row 1 has used nothing
    assert got[:, 0].tolist() == [11, 10]
    assert rows.mask[0, 10] and rows.mask[0, 11] and not rows.mask[1, 11] and rows.mask[1, 10]


def test_rows_checks_cancel_every_step(monkeypatch):
    import comfy.model_management as mm
    calls = []
    monkeypatch.setattr(mm, "throw_exception_if_processing_interrupted", lambda: calls.append(1))
    rows = _rows()
    _step(rows, _pick(5))
    _step(rows, _pick(5))
    assert len(calls) == 2


# ---------------------------------------------------------------- _merge

def _call(embeds, **kw):
    args = (True, 16, 1.0, 50, 1.0, 0.0, 1.0, 42)
    kwargs = dict(stop_tokens=[STOP], initial_tokens=[], presence_penalty=0.0, mtp=None)
    kwargs.update(kw)
    return embeds, args, kwargs


def test_merge_equal_lengths_stacks_without_mask():
    rows = [_call(torch.full((3, 2), 1.0)), _call(torch.full((1, 3, 2), 2.0))]
    embeds, args, kwargs, mask, initial = gt._merge(rows)
    assert embeds.shape == (2, 3, 2) and mask is None
    assert embeds[:, 0, 0].tolist() == [1.0, 2.0]
    assert args == rows[0][1] and kwargs["stop_tokens"] == [STOP]
    assert initial == [[], []]


def test_merge_keeps_each_rows_initial_tokens():
    rows = [_call(torch.zeros(2, 2), initial_tokens=[1, 2]), _call(torch.zeros(2, 2), initial_tokens=None)]
    assert gt._merge(rows)[4] == [[1, 2], []]


def test_merge_ragged_pads_on_the_left_and_masks():
    rows = [_call(torch.full((2, 2), 1.0)), _call(torch.full((4, 2), 2.0)), _call(torch.full((3, 2), 3.0))]
    embeds, _, _, mask, _ = gt._merge(rows)
    assert embeds.shape == (3, 4, 2)
    assert mask.tolist() == [[0, 0, 1, 1], [1, 1, 1, 1], [0, 1, 1, 1]]
    assert embeds[0, :2].abs().sum() == 0 and embeds[0, 2:].eq(1.0).all()
    assert embeds[2, 0].abs().sum() == 0 and embeds[2, 1:].eq(3.0).all()


def test_merge_ragged_plain_positions_use_the_longest_rows_ids():
    short, long = torch.arange(2), torch.arange(4)
    rows = [_call(torch.zeros(2, 2), position_ids=short), _call(torch.zeros(4, 2), position_ids=long)]
    kwargs = gt._merge(rows)[2]
    assert kwargs["position_ids"] is long


def test_merge_ragged_with_media_is_ragged_error():
    visual = torch.tensor([[False, True]])
    rows = [_call(torch.zeros(2, 2), visual_pos_masks=visual), _call(torch.zeros(3, 2), visual_pos_masks=torch.zeros(1, 3, dtype=torch.bool))]
    with pytest.raises(gt._Ragged, match="images"):
        gt._merge(rows)
    rows = [_call(torch.zeros(2, 2), deepstack_embeds=[torch.zeros(1, 2)]), _call(torch.zeros(3, 2))]
    with pytest.raises(gt._Ragged):
        gt._merge(rows)
    rows = [_call(torch.zeros(2, 2), position_ids=torch.tensor([0, 2])), _call(torch.zeros(3, 2))]
    with pytest.raises(gt._Ragged):
        gt._merge(rows)


def test_merge_ragged_text_rows_with_empty_visual_masks_get_a_zero_mask():
    rows = [_call(torch.zeros(2, 2), visual_pos_masks=torch.zeros(1, 2, dtype=torch.bool)),
            _call(torch.zeros(3, 2), visual_pos_masks=torch.zeros(1, 3, dtype=torch.bool))]
    kwargs = gt._merge(rows)[2]
    assert kwargs["visual_pos_masks"].shape == (2, 3) and not kwargs["visual_pos_masks"].any()


def test_merge_same_length_media_stacks_masks_and_deepstack():
    vis = [torch.tensor([[False, True]]), torch.tensor([[False, True]])]
    deep = [[torch.zeros(1, 2), torch.ones(1, 2)], [torch.full((1, 2), 5.0), torch.full((1, 2), 6.0)]]
    rows = [_call(torch.zeros(2, 2), visual_pos_masks=vis[i], deepstack_embeds=deep[i], position_ids=torch.arange(2)) for i in range(2)]
    kwargs = gt._merge(rows)[2]
    assert kwargs["visual_pos_masks"].shape == (2, 2)
    assert [t.tolist() for t in kwargs["deepstack_embeds"]] == [[[0.0, 0.0], [5.0, 5.0]], [[1.0, 1.0], [6.0, 6.0]]]


@pytest.mark.parametrize("make, text", [
    (lambda: [_call(torch.zeros(2, 2)), _call(torch.zeros(2, 2), foo=1)], "foo"),
    (lambda: [_call(torch.zeros(2, 2)), _call(torch.zeros(2, 2), min_tokens=1)], "differ in min_tokens"),
    (lambda: [_call(torch.zeros(2, 2)), _call(torch.zeros(2, 2), stop_tokens=[1, 2])], "differ in stop_tokens"),
    (lambda: [_call(torch.zeros(2, 2)), _call(torch.zeros(2, 2), presence_penalty=0.5)], "presence_penalty"),
    (lambda: [_call(torch.zeros(2, 2)), (torch.zeros(2, 2), (False,) + _call(0)[1][1:], {"stop_tokens": [STOP]})], "sampling settings"),
    (lambda: [_call(torch.zeros(2, 2)), (torch.zeros(2, 2), _call(0)[1][:7] + (1.1, 1), _call(0)[2])], "sampling settings"),
    (lambda: [_call(torch.zeros(2, 2)), _call(torch.zeros(2, 2), position_ids=torch.tensor([0, 2]))], "images out differently"),
    (lambda: [_call(torch.zeros(2, 2), visual_pos_masks=torch.zeros(1, 2, dtype=torch.bool)), _call(torch.zeros(2, 2))], "only some"),
    (lambda: [_call(torch.zeros(2, 2), deepstack_embeds=[torch.zeros(1, 2)]), _call(torch.zeros(2, 2))], "only some"),
    (lambda: [_call(torch.zeros(2, 2), deepstack_embeds=[torch.zeros(1, 2)]),
              _call(torch.zeros(2, 2), deepstack_embeds=[torch.zeros(1, 2)] * 2)], "different image features"),
    (lambda: [_call(torch.zeros(2, 2, 2)), _call(torch.zeros(2, 2))], "more than one row"),
])
def test_merge_refuses_rows_that_cannot_share_a_batch(make, text):
    with pytest.raises(gt._Unbatchable, match=text) as info:
        gt._merge(make())
    assert not isinstance(info.value, gt._Ragged)


def test_merge_seed_may_differ_between_rows():
    a, b = _call(torch.zeros(2, 2)), _call(torch.zeros(2, 2))
    b = (b[0], b[1][:7] + (999,), b[2])
    assert gt._merge([a, b])[1] == a[1]


# ---------------------------------------------------------------- batch refusal, flash, graphs

def test_batch_refusal_reasons():
    clip = FakeClip()
    t, m = clip.transformer, clip.transformer.model
    assert gt._batch_refusal(t, m) == ""
    assert "no language model" in gt._batch_refusal(None, None)

    class Own(FakeTransformer):
        def generate(self, *a, **k):
            return []

    own = Own()
    assert gt._batch_refusal(own, own.model) == "Own writes through its own decoder"

    class NoSample(FakeTransformer):
        sample_token = None

    ns = NoSample()
    assert gt._batch_refusal(ns, ns.model) == "this ComfyUI's decoder has no sample_token"
    bare = types.SimpleNamespace(layers=[])
    assert "has no fixed key/value cache" in gt._batch_refusal(t, bare)


def test_batch_refusal_without_llama_module(monkeypatch):
    monkeypatch.setattr(gt, "_llama", None)
    clip = FakeClip()
    assert "no language model" in gt._batch_refusal(clip.transformer, clip.transformer.model)


def test_flash_decode_cpu_branches(monkeypatch):
    cpu = torch.device("cpu")
    monkeypatch.delitem(sys.modules, "comfy_kitchen", raising=False)
    real = _real_flash_decode()
    assert real(None, cpu) is False  # no kernel package here

    kitchen = types.ModuleType("comfy_kitchen")
    monkeypatch.setitem(sys.modules, "comfy_kitchen", kitchen)
    assert real(None, cpu) is False  # package without the probe
    kitchen.flash_attention_decode_is_available = lambda device: False
    assert real(None, cpu) is False
    kitchen.flash_attention_decode_is_available = lambda device: True
    calls = []
    kitchen.flash_attention_decode = lambda q, k, v, n: calls.append(q.shape)
    cfg = types.SimpleNamespace(num_attention_heads=2, head_dim=4, num_key_value_heads=1)
    assert real(types.SimpleNamespace(config=cfg), cpu) is True and calls == [(1, 1, 2, 4)]

    def broken(*a):
        raise RuntimeError("kernel refuses")

    kitchen.flash_attention_decode = broken
    assert real(types.SimpleNamespace(config=cfg), cpu) is False


def _real_flash_decode():
    import importlib.util
    spec = importlib.util.spec_from_file_location("rulznodes._gt_real", gt.__file__)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod._flash_decode


def test_graph_refusal_reasons(monkeypatch):
    import comfy.model_management as mm
    prefetch = types.ModuleType("comfy.model_prefetch")
    prefetch.malloc_graph_enabled = lambda device: True
    monkeypatch.setitem(sys.modules, "comfy.model_prefetch", prefetch)
    monkeypatch.setattr(sys.modules["comfy"], "model_prefetch", prefetch, raising=False)
    args = types.SimpleNamespace(disable_cuda_graphs=False)
    monkeypatch.setattr(mm, "args", args, raising=False)
    clip = types.SimpleNamespace(patcher=types.SimpleNamespace(is_dynamic=lambda: True))
    model = types.SimpleNamespace(config=types.SimpleNamespace(rope_theta=10000.0))
    cpu = torch.device("cpu")
    assert gt._graph_refusal(clip, model, cpu) == ""
    model.config.rope_theta = [1.0, 2.0]
    assert "two rotary tables" in gt._graph_refusal(clip, model, cpu)
    model.config.rope_theta = [1.0]
    args.disable_cuda_graphs = True
    assert "--disable-cuda-graphs" in gt._graph_refusal(clip, model, cpu)
    args.disable_cuda_graphs = False
    prefetch.malloc_graph_enabled = lambda device: False
    assert "graph allocation" in gt._graph_refusal(clip, model, cpu)
    prefetch.malloc_graph_enabled = lambda device: True
    clip.patcher.is_dynamic = lambda: False
    assert "dynamic VRAM" in gt._graph_refusal(clip, model, cpu)


def test_release_graphs_is_a_no_op_without_aimdo(monkeypatch):
    memory = types.ModuleType("comfy.memory_management")
    monkeypatch.setitem(sys.modules, "comfy.memory_management", memory)
    monkeypatch.setattr(sys.modules["comfy"], "memory_management", memory, raising=False)
    gt._release_graphs()  # nothing to import, nothing to call
    memory.aimdo_enabled = False
    gt._release_graphs()


def test_release_graphs_logs_instead_of_raising(monkeypatch, caplog):
    import comfy.model_management as mm
    memory = types.ModuleType("comfy.memory_management")
    memory.aimdo_enabled = True
    prefetch = types.ModuleType("comfy.model_prefetch")
    done = []
    prefetch.cleanup_prefetch_queues = lambda: done.append("queues")
    vbar = types.ModuleType("comfy_aimdo.model_vbar")
    vbar.vbars_reset_watermark_limits = lambda: done.append("vbars")
    aimdo = types.ModuleType("comfy_aimdo")
    aimdo.model_vbar = vbar
    monkeypatch.setitem(sys.modules, "comfy.memory_management", memory)
    monkeypatch.setattr(sys.modules["comfy"], "memory_management", memory, raising=False)
    monkeypatch.setitem(sys.modules, "comfy.model_prefetch", prefetch)
    monkeypatch.setitem(sys.modules, "comfy_aimdo", aimdo)
    monkeypatch.setitem(sys.modules, "comfy_aimdo.model_vbar", vbar)
    monkeypatch.setattr(sys.modules["comfy"], "model_prefetch", prefetch, raising=False)
    monkeypatch.setattr(mm, "reset_cast_buffers", lambda: done.append("casts"), raising=False)
    gt._release_graphs()
    assert done == ["queues", "casts", "vbars"]

    def boom():
        raise RuntimeError("gpu gone")

    prefetch.cleanup_prefetch_queues = boom
    with caplog.at_level(logging.WARNING, logger="RulZnodes.generate_text"):
        gt._release_graphs()
    assert "could not release the decode graphs" in caplog.text


def _layer(slots, combined=None):
    mods = []
    for s in slots:
        m = types.SimpleNamespace(_v=s)
        mods.append(m)
    if combined:
        group = types.SimpleNamespace(linears=mods)
        for m in mods:
            m._combined_linear = group
    return types.SimpleNamespace(modules=lambda: [types.SimpleNamespace()] + mods)


def test_layout_none_units_scattered():
    assert gt._layout(types.SimpleNamespace(layers=[_layer([])])) == "none"
    units = _layer([(0, 0, 10), (0, 10, 10)], combined=True)
    assert gt._layout(types.SimpleNamespace(layers=[units])) == "units"
    gap = _layer([(0, 0, 10), (0, 15, 10)], combined=True)
    assert gt._layout(types.SimpleNamespace(layers=[gap])) == "scattered"
    backwards = _layer([(0, 20, 10), (0, 0, 10)])
    assert gt._layout(types.SimpleNamespace(layers=[backwards])) == "scattered"
    assert gt._layout(types.SimpleNamespace(layers=[units, backwards])) == "scattered"


def test_prepare_fast_choices(monkeypatch):
    clip = FakeClip()
    model = clip.transformer.model
    assert gt._prepare_fast(clip) == (clip, {}, "")  # the model already decodes on its fixed cache

    model.fixed_kv = False
    got, flags, note = gt._prepare_fast(clip)
    assert got is clip and flags == {} and note.startswith("plain decode")

    monkeypatch.setattr(gt, "_flash_decode", lambda m, d: True)
    monkeypatch.setattr(gt, "_graph_refusal", lambda c, m, d: "no graphs here")
    got, flags, note = gt._prepare_fast(clip)
    assert flags == {"fixed_kv": True, "graph_dynamic_vbar_blocks": False, "prefetch_dynamic_vbars": False}
    assert note == "fixed-cache decode without graphs (a bit slower, same quality): no graphs here"

    monkeypatch.setattr(gt, "_graph_refusal", lambda c, m, d: "")
    monkeypatch.setattr(gt, "_layout", lambda m: "units")
    got, flags, note = gt._prepare_fast(clip)
    assert got is clip and flags == {name: True for name in gt.FLAGS} and note == ""

    monkeypatch.setattr(gt, "_layout", lambda m: "scattered")
    got, flags, note = gt._prepare_fast(clip)  # no way to rebuild a second copy
    assert got is clip and flags == {} and "cannot build a second copy" in note

    copy = object()
    monkeypatch.setattr(gt, "_fast_copy", lambda c: copy)
    got, flags, note = gt._prepare_fast(clip)
    assert got is copy and flags and "second copy of the model" in note


def test_fast_copy_without_loader_and_with_failing_loader(caplog):
    clip = FakeClip()
    clip.patcher.cached_patcher_init = None
    assert gt._fast_copy(clip) is None
    clip.cond_stage_model = FakeCond(clip.transformer)

    def fail(*a):
        raise RuntimeError("cannot rebuild")

    clip.patcher.cached_patcher_init = (fail, ())
    with caplog.at_level(logging.WARNING, logger="RulZnodes.generate_text"):
        assert gt._fast_copy(clip) is None
    assert "could not build a second copy" in caplog.text
    gt._FAST_COPIES[clip.cond_stage_model] = False
    assert gt._fast_copy(clip) is None


# ---------------------------------------------------------------- generate_rows

def _run(clip, idents, batch_size=8, lengths=None, seeds=None, options=None):
    lengths = lengths or [2] * len(idents)
    tokens = [prompt(i, n) for i, n in zip(idents, lengths)]
    return gt.generate_rows(clip, tokens, seeds or list(range(len(idents))), dict(options or OPTIONS), batch_size)


def test_generate_rows_batches_same_length_rows_in_order():
    clip = FakeClip()
    results, report = _run(clip, [3, 1, 2, 4])
    assert results == [answer(3), answer(1), answer(2), answer(4)]
    assert clip.transformer.batches == [4]
    assert report["rows"] == 4 and report["batches"] == 1 and report["largest"] == 4
    assert report["tokens"] == sum(len(a) for a in results) and report["notes"] == []
    assert report["steps"] == 4 and report["decode_seconds"] >= 0  # the longest answer has 5 tokens


def test_generate_rows_batch_size_splits_and_keeps_input_order():
    clip = FakeClip()
    idents = [5, 2, 4, 1, 3]
    results, report = _run(clip, idents, batch_size=2)
    assert results == [answer(i) for i in idents]
    assert clip.transformer.batches == [2, 2, 1] and report["batches"] == 3 and report["largest"] == 2


def test_generate_rows_each_row_stops_at_its_own_stop_but_max_length_applies():
    clip = FakeClip()
    results, _ = _run(clip, [1, 6, 2], options=dict(OPTIONS, max_length=4))
    assert results == [[11, STOP], [16, 16, 16, 16], [12, 12, STOP]]


def test_generate_rows_ragged_regroups_by_length_but_returns_input_order(ragged):
    clip = FakeClip()
    idents = [3, 1, 2, 4, 5]
    lengths = [7, 2, 5, 2, 7]
    results, report = _run(clip, idents, batch_size=2, lengths=lengths)
    assert results == [answer(i) for i in idents]
    # sorted by length: rows (1, 3) of length 2, then (2, 0) of lengths 5 and 7, then row 4: at most 2 per batch
    assert clip.transformer.batches == [2, 2, 1] and report["batches"] == 3
    masks = [m for m in clip.transformer.model.masks if m is not None]
    assert len(masks) == 1  # only the batch of unequal lengths needs a mask
    assert masks[0].tolist() == [[0, 0, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1]]


def test_generate_rows_without_the_kernel_batches_only_equal_lengths():
    clip = FakeClip()
    idents = [3, 1, 2, 4]
    results, report = _run(clip, idents, lengths=[4, 2, 4, 2])
    assert results == [answer(i) for i in idents]
    assert sorted(clip.transformer.batches) == [2, 2] and report["notes"] == []


def test_generate_rows_ragged_only_works_while_the_kernel_runs(monkeypatch):
    # the planner thinks the kernel runs, the decode finds it gone: one batch per length
    answers = iter([True, False, False, False, False])
    monkeypatch.setattr(gt, "_flash_decode", lambda m, d: next(answers))
    clip = FakeClip()
    results, report = _run(clip, [3, 1, 2], lengths=[5, 2, 5])
    assert results == [answer(3), answer(1), answer(2)]
    assert any(n.startswith("rows of one length per batch: prompts of different lengths need the fixed-cache decode") for n in report["notes"])
    assert sorted(clip.transformer.batches) == [1, 2]


def test_generate_rows_ragged_refusal_for_images_falls_back_to_one_length_per_batch(ragged):
    clip = FakeClip()
    mask = torch.tensor([[True, False]])
    clip.cond_stage_model.extra = {2: {"visual_pos_masks": mask}}  # only prompt 2 carries image positions
    results, report = _run(clip, [2, 1, 3], lengths=[2, 3, 3])
    assert results == [answer(2), answer(1), answer(3)]
    assert report["notes"] == ["rows of one length per batch: prompts with images must have the same length to share a batch"]
    assert report["batches"] == 2 and report["largest"] == 2


def test_generate_rows_unbatchable_rows_run_one_at_a_time():
    clip = FakeClip()
    clip.cond_stage_model.extra = {2: {"initial_input_ids": [1]}}
    results, report = _run(clip, [1, 2, 3])
    assert results == [answer(1), answer(2), answer(3)]
    assert report["notes"] == ["one row at a time: the model passes initial_input_ids to its decoder"]
    assert report["batches"] == 3 and report["largest"] == 1
    assert clip.transformer.batches == [1, 1, 1]


def test_generate_rows_one_row_with_foreign_inputs_runs_the_models_own_way():
    clip = FakeClip()
    clip.cond_stage_model.extra = {4: {"initial_input_ids": [1]}}
    results, report = _run(clip, [4])
    assert results == [answer(4)] and report["notes"] == [] and report["batches"] == 1


def test_generate_rows_unbatchable_single_row_uses_clip_generate_directly(monkeypatch):
    clip = FakeClip()

    def refuse(self):
        raise gt._Unbatchable("model says no")

    monkeypatch.setattr(gt._Group, "run", refuse)
    results, report = _run(clip, [2, 3], seeds=[40, 41])
    assert results == [answer(2), answer(3)]
    assert "one row at a time: model says no" in report["notes"]
    assert "ComfyUI's own decode for a row: model says no" in report["notes"]
    # the seed of each row reaches ComfyUI's own generate
    assert [kw["seed"] for _, kw in clip.calls] == [40, 41]


def test_generate_rows_refused_model_writes_one_row_at_a_time():
    class Own(FakeTransformer):
        def generate(self, embeds=None, *a, **k):
            return FakeBase.generate(self, embeds, *a, **k)

    clip = FakeClip(Own())
    results, report = _run(clip, [2, 1], seeds=[7, 8])
    assert results == [answer(2), answer(1)]
    assert report["notes"] == ["one row at a time: Own writes through its own decoder"]
    assert report["batches"] == 2 and report["largest"] == 1 and report["tokens"] == 5
    assert [kw["seed"] for _, kw in clip.calls] == [7, 8]
    # a single row needs no note
    _, one = _run(FakeClip(Own()), [2])
    assert one["notes"] == []


def test_generate_rows_out_of_vram_halves_the_batches():
    clip = FakeClip(FakeTransformer(max_rows=2))
    idents = [1, 2, 3, 4, 5]
    results, report = _run(clip, idents, batch_size=8)
    assert results == [answer(i) for i in idents]
    assert clip.transformer.batches == [2, 1, 2]
    assert report["notes"] == ["out of VRAM at 5 rows, batches of 3 from there",
                               "out of VRAM at 3 rows, batches of 2 from there"]


def test_generate_rows_frees_the_failed_attempt_before_emptying_the_cache(monkeypatch):
    """2026-12-21 audit: the cache was emptied inside the except block, while the exception's traceback
    still held the failed attempt's frames and their tensors, so its VRAM could not be given back."""
    import weakref

    import comfy.model_management as mm
    real_group = gt._Group
    attempt, freed = [], []

    class Group:
        def __init__(self, clip, tokens, *args):
            self.inner = real_group(clip, tokens, *args)
            self.size = len(tokens)
            self.held = torch.zeros(64)  # what an attempt keeps on itself (its key/value cache)
            attempt[:] = [weakref.ref(self.held)]

        def run(self):
            work = torch.zeros(64)  # what only the failing frame holds (activations)
            attempt.append(weakref.ref(work))
            if self.size > 2:
                raise OOM("out of memory")
            return self.inner.run()

        def __getattr__(self, name):
            return getattr(self.inner, name)

    monkeypatch.setattr(gt, "_Group", Group)
    monkeypatch.setattr(mm, "soft_empty_cache", lambda *a, **k: freed.append([r() is None for r in attempt]))
    results, _ = _run(FakeClip(), [1, 2, 3, 4, 5])
    assert results == [answer(i) for i in [1, 2, 3, 4, 5]]
    assert freed == [[True, True], [True, True]]  # 5 rows, then 3 rows: both attempts gone each time


def test_generate_rows_a_single_row_out_of_vram_is_an_error():
    clip = FakeClip(FakeTransformer(max_rows=0))
    with pytest.raises(OOM):
        _run(clip, [1])


def test_generate_rows_note_when_vram_cuts_the_batch(monkeypatch):
    monkeypatch.setattr(gt, "_rows_that_fit", lambda *a: 2)
    clip = FakeClip()
    results, report = _run(clip, [1, 2, 3, 4], batch_size=8)
    assert clip.transformer.batches == [2, 2]
    assert report["notes"] == ["batches of 2: the key/value cache for 4 rows of max_length would not fit in free VRAM"]


def test_generate_rows_restores_the_model_after_a_run(ragged):
    clip = FakeClip()
    t, m = clip.transformer, clip.transformer.model
    _run(clip, [1, 2], lengths=[2, 3])
    for obj, name in ((t, "generate"), (t, "sample_token"), (m, "forward")):
        assert name not in obj.__dict__
    with pytest.raises(OOM):
        _run(FakeClip(FakeTransformer(max_rows=0)), [1])
    clip2 = FakeClip(FakeTransformer(max_rows=0))
    with pytest.raises(OOM):
        _run(clip2, [1])
    assert "generate" not in clip2.transformer.__dict__ and "sample_token" not in clip2.transformer.__dict__


def test_generate_rows_flags_are_set_for_the_run_and_restored(monkeypatch):
    clip = FakeClip()
    seen = []
    model = clip.transformer.model
    real = FakeBase.generate

    def spy(self, *a, **k):
        seen.append((model.graph_dynamic_vbar_blocks, model.fixed_kv))
        return real(self, *a, **k)

    monkeypatch.setattr(FakeBase, "generate", spy)
    monkeypatch.setattr(gt._llama.BaseGenerate, "generate", spy)
    monkeypatch.setattr(gt, "_prepare_fast", lambda c: (c, {"graph_dynamic_vbar_blocks": True, "fixed_kv": True}, "a note"))
    released = []
    monkeypatch.setattr(gt, "_release_graphs", lambda: released.append(1))
    results, report = _run(clip, [1, 2])
    assert results == [answer(1), answer(2)] and seen == [(True, True)]
    assert model.graph_dynamic_vbar_blocks is False and "graph_dynamic_vbar_blocks" not in model.__dict__
    assert released == [1] and report["notes"] == ["a note"]


def test_generate_rows_sliding_window_turns_the_fixed_cache_off(monkeypatch):
    clip = FakeClip()
    model = clip.transformer.model
    model.layers = [types.SimpleNamespace(sliding_attention=8)]
    monkeypatch.setattr(gt, "_prepare_fast", lambda c: (c, {"fixed_kv": True}, ""))
    seen = []
    real = FakeBase.generate

    def spy(self, *a, **k):
        seen.append(model.fixed_kv)
        return real(self, *a, **k)

    monkeypatch.setattr(gt._llama.BaseGenerate, "generate", spy)
    _, report = _run(clip, [1, 2], options=dict(OPTIONS, max_length=16))
    assert seen == [False]
    assert report["notes"] == ["plain decode: prompt plus max_length passes the model's 8 token sliding window"]


def test_generate_rows_a_stop_free_model_is_an_error(monkeypatch):
    clip = FakeClip()
    clip.transformer.model.config.stop_tokens = None
    original = FakeCond.generate

    def no_stops(self, tokens, **kw):
        row = tokens[-1]
        embeds = torch.full((1, len(row), 2), float(row[0][0]))
        return self.qw.transformer.generate(embeds, kw["do_sample"], kw["max_length"], kw["temperature"], kw["top_k"],
                                            kw["top_p"], kw["min_p"], kw["repetition_penalty"], kw["seed"])

    monkeypatch.setattr(FakeCond, "generate", no_stops)
    with pytest.raises(ValueError, match="names no token that ends an answer"):
        _run(clip, [1, 2])
    monkeypatch.setattr(FakeCond, "generate", original)


def test_generate_rows_one_batch_carries_every_rows_prompt_and_the_group_seed():
    clip = FakeClip()
    _run(clip, [1, 2, 3], seeds=[100, 101, 102])
    assert len(clip.calls) == 1 and clip.calls[0][1]["seed"] == 100


def test_generate_rows_checks_for_cancel_after_every_batch(monkeypatch):
    import comfy.model_management as mm

    class Cancelled(Exception):
        pass

    count = []

    def check():
        # the check the planner makes between batches (the sampler checks too, on every step)
        if sys._getframe(1).f_code.co_name == "_write_rows":
            count.append(1)
            if len(count) == 2:
                raise Cancelled()

    monkeypatch.setattr(mm, "throw_exception_if_processing_interrupted", check)
    clip = FakeClip()
    with pytest.raises(Cancelled):
        _run(clip, [1, 2, 3, 4], batch_size=1)
    assert clip.transformer.batches == [1, 1]


def test_generate_rows_sampling_rows_use_their_own_seeds_in_any_batch():
    def write(idents_seeds):
        transformer = FakeTransformer()
        transformer.flat = True
        clip = FakeClip(transformer)
        tokens = [prompt(i) for i, _ in idents_seeds]
        seeds = [s for _, s in idents_seeds]
        options = dict(OPTIONS, do_sample=True, max_length=24, top_k=0)
        return gt.generate_rows(clip, tokens, seeds, options, 8)[0]

    together = write([(1, 5), (2, 6), (3, 7)])
    split = write([(3, 7), (1, 5)])
    assert together[0] == split[1] and together[2] == split[0]
    assert together[0] != together[1] != together[2]
    assert len(together[0]) > 3


# ---------------------------------------------------------------- the node

class NodeClip:
    def __init__(self, text_for=None):
        self.tokenized = []
        self.text_for = text_for or {}

    def tokenize(self, text, **kw):
        self.tokenized.append((text, kw))
        # each picture is an item of the row, as ComfyUI's tokenizers put it there
        pictures = [] if kw.get("image") is None else [({"type": "image", "data": kw["image"]}, 1.0)]
        return [pictures + [(len(self.tokenized), 1.0)]]

    def decode(self, ids):
        return self.text_for.get(tuple(ids), " ".join(map(str, ids)))


def _inputs(**over):
    base = dict(clip=[None], prompt=["hi"], max_length=[8], sampling=["on"], temperature=[0.5], top_k=[10],
                top_p=[0.9], min_p=[0.1], repetition_penalty=[1.1], presence_penalty=[0.2], seed=[10],
                variations=[1], batch_size=[4])
    base.update(over)
    return base


@pytest.fixture
def captured(monkeypatch):
    log = {}

    def fake_generate_rows(clip, tokens, seeds, options, batch_size=8):
        log.update(clip=clip, tokens=tokens, seeds=seeds, options=options, batch_size=batch_size)
        ids = [[100 + i, 101 + i] for i in range(len(tokens))]
        return ids, _report(rows=len(tokens), tokens=2 * len(tokens), notes=["generated"])

    monkeypatch.setattr(gt, "generate_rows", fake_generate_rows)
    return log


def run_node(**over):
    return gt.RulZGenerateText().generate(**_inputs(**over))


def test_node_needs_a_clip():
    with pytest.raises(ValueError, match="needs a CLIP"):
        run_node(clip=[None])
    with pytest.raises(ValueError, match="needs a CLIP"):
        run_node(clip=[])


@pytest.mark.parametrize("value", [0.0, -1.0])
def test_node_rejects_non_positive_repetition_penalty(value):
    with pytest.raises(ValueError, match="repetition_penalty"):
        run_node(clip=[NodeClip()], repetition_penalty=[value])


def test_node_output_shape_and_ui(captured):
    clip = NodeClip()
    out = run_node(clip=[clip], prompt=["a", "b"])
    answers, thoughts = out["result"]
    assert answers == ["100 101", "101 102"] and thoughts == ["", ""]
    assert out["ui"]["generated"] == answers
    assert out["ui"]["text"][0].startswith("2 answers, 4 tokens") and out["ui"]["text"][0].endswith("generated")
    assert gt.RulZGenerateText.OUTPUT_IS_LIST == (True, True) and gt.RulZGenerateText.INPUT_IS_LIST


def test_node_options_and_batch_size_reach_generate_rows(captured):
    run_node(clip=[NodeClip()], prompt=["a"], max_length=[33], batch_size=[3], mtp=["off"])
    assert captured["batch_size"] == 3
    assert captured["options"] == dict(do_sample=True, max_length=33, temperature=0.5, top_k=10, top_p=0.9, min_p=0.1,
                                       repetition_penalty=1.1, presence_penalty=0.2, mtp=False)


@pytest.mark.parametrize("choice, want", [("off", False), ("auto", True), ("3", "3"), ("tree2s1", "tree2s1"), (None, True)])
def test_node_mtp_choice(captured, choice, want):
    run_node(clip=[NodeClip()], mtp=[choice] if choice else None)
    assert captured["options"]["mtp"] == want


def test_node_sampling_off_uses_greedy_settings(captured):
    run_node(clip=[NodeClip()], sampling=["off"])
    o = captured["options"]
    assert (o["do_sample"], o["temperature"], o["top_k"], o["top_p"], o["min_p"]) == (False, 1.0, 50, 1.0, 0.0)


def test_node_seeds_follow_prompt_and_variation(captured):
    clip = NodeClip()
    run_node(clip=[clip], prompt=["a", "b"], seed=[100, 200], variations=[3])
    assert captured["seeds"] == [100, 101, 102, 200, 201, 202]
    assert [t for t, _ in clip.tokenized] == ["a", "b"]  # a prompt is tokenized once for all its variations
    assert captured["tokens"][0] is captured["tokens"][1] is captured["tokens"][2]
    assert captured["tokens"][2] is not captured["tokens"][3]


def test_node_shorter_seed_list_repeats_its_last_value(captured):
    run_node(clip=[NodeClip()], prompt=["a", "b", "c"], seed=[5, 6])
    assert captured["seeds"] == [5, 6, 6]
    run_node(clip=[NodeClip()], prompt=["a"], seed=[5, 6, 7])  # the longest list sets the number of jobs
    assert captured["seeds"] == [5, 6, 7]


def test_node_seed_wraps_at_64_bits(captured):
    run_node(clip=[NodeClip()], seed=[gt.MAX_SEED], variations=[3])
    assert captured["seeds"] == [gt.MAX_SEED, 0, 1]


def test_node_variations_need_sampling(captured):
    out = run_node(clip=[NodeClip()], sampling=["off"], variations=[4], prompt=["a", "b"])
    assert len(captured["tokens"]) == 2
    assert out["ui"]["text"][0].endswith("variations need sampling on")


def test_node_empty_prompt_still_writes(captured):
    clip = NodeClip()
    run_node(clip=[clip], prompt=[])
    assert clip.tokenized[0][0] == "" and len(captured["tokens"]) == 1


def test_node_tokenize_arguments(captured):
    clip = NodeClip()
    run_node(clip=[clip], prompt=["a"], system_prompt=["be brief"], thinking=[True], use_default_template=[True])
    text, kw = clip.tokenized[0]
    assert text == "a" and kw == dict(image=None, skip_template=False, min_length=1, thinking=True, video=None,
                                      audio=None, system_prompt="be brief")
    clip = NodeClip()
    run_node(clip=[clip], system_prompt=["be brief"], use_default_template=[False])
    kw = clip.tokenized[0][1]
    assert kw["skip_template"] is True and kw["system_prompt"] == "" and kw["thinking"] is False


def test_node_images_in_one_prompt_or_one_answer_per_image(captured):
    images = torch.arange(3 * 2 * 2 * 3, dtype=torch.float32).reshape(3, 2, 2, 3)
    clip = NodeClip()
    run_node(clip=[clip], image=[images], variations=[2], seed=[7])
    assert len(clip.tokenized) == 1 and clip.tokenized[0][1]["image"].shape[0] == 3
    assert len(captured["tokens"]) == 2

    clip = NodeClip()
    out = run_node(clip=[clip], image=[images], image_mode=["one answer per image"], variations=[2], seed=[7])
    assert [kw["image"].shape[0] for _, kw in clip.tokenized] == [1, 1, 1]
    assert all(torch.equal(kw["image"], images[j:j + 1]) for j, (_, kw) in enumerate(clip.tokenized))
    assert captured["seeds"] == [7, 8] * 3 and len(out["result"][0]) == 6

    clip = NodeClip()
    run_node(clip=[clip], image=[images[:1]], image_mode=["one answer per image"])
    assert len(clip.tokenized) == 1


def test_node_video_and_audio_pair_with_prompts(captured):
    clip = NodeClip()
    run_node(clip=[clip], prompt=["a", "b"], video=["v"], audio=["x", "y"])
    assert [(kw["video"], kw["audio"]) for _, kw in clip.tokenized] == [("v", "x"), ("v", "y")]


def test_node_splits_thinking_from_answer_per_row(monkeypatch):
    texts = {(100, 101): "<think>why</think> because", (101, 102): "just an answer"}

    def fake_rows(clip, tokens, seeds, options, batch_size=8):
        return [[100, 101], [101, 102]], _report(rows=2, tokens=4)

    monkeypatch.setattr(gt, "generate_rows", fake_rows)
    out = run_node(clip=[NodeClip(texts)], prompt=["a", "b"])
    assert out["result"] == (["because", "just an answer"], ["why", ""])


def test_node_thinking_cut_by_max_length_is_all_thinking(monkeypatch):
    monkeypatch.setattr(gt, "generate_rows", lambda *a, **k: ([[100, 101]], _report()))
    out = run_node(clip=[NodeClip({(100, 101): "still thinking"})], prompt=["Question <think>"])
    assert out["result"] == ([""], ["still thinking"])


def test_node_runs_end_to_end_through_the_batcher(ragged):
    class Tok(NodeClip):
        def tokenize(self, text, **kw):
            return prompt(int(text), 2 + int(text))

    transformer = FakeTransformer()
    clip = FakeClip(transformer)
    clip.tokenize = Tok().tokenize
    out = run_node(clip=[clip], prompt=["3", "1", "2"], sampling=["off"], max_length=[16], seed=[0],
                   repetition_penalty=[1.0], presence_penalty=[0.0])
    assert out["result"][0] == [" ".join(map(str, answer(i))) for i in (3, 1, 2)]
    assert sorted(transformer.batches) == [3]
    assert out["ui"]["text"][0].startswith("3 answers, 9 tokens")


def test_input_types_and_mappings():
    types_ = gt.RulZGenerateText.INPUT_TYPES()
    assert set(types_["required"]) >= {"clip", "prompt", "max_length", "seed", "variations", "batch_size"}
    assert types_["required"]["variations"][1]["max"] == 64 and types_["optional"]["image_mode"][0] == gt.IMAGE_MODES
    assert gt.NODE_CLASS_MAPPINGS["RulZGenerateText"] is gt.RulZGenerateText
