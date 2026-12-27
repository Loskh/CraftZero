from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from craftzero.model.encoder import O1LookupMetrics
from craftzero.sim.constants import Action
from craftzero.sim.rules import legal_action_mask
from craftzero.sim.state import SimState
from craftzero.v4 import teacher
from craftzero.v4.dataset import RowBuffer, terminal_choices, validate
from craftzero.v4.encoding import ACTIONS, encode
from craftzero.v4.losses import allowed_mass_loss
from craftzero.v4.panels import panel
from craftzero.v4.train import read


def test_rollout_and_replay_allow_repeated_zero_step_actions(monkeypatch):
    c, _ = panel("history")[0].contexts()
    # Final Appraisal can be renewed every five steps without advancing the step counter.
    cycle = [Action.FINAL_APPRAISAL] + [Action.OBSERVE] * 5
    actions = [Action.BASIC_SYNTHESIS] + cycle * 13 + [Action.BASIC_SYNTHESIS]
    c = replace(c, max_steps=67)
    route = iter(actions)
    monkeypatch.setattr(teacher, "fixed_advice", lambda *_: (next(route), "test"))
    ev = SimpleNamespace(query_metrics=lambda *_: O1LookupMetrics(True, 0, 0))
    proof = dict(white=False, guarantee=False)
    episode = teacher.rollout(c, None, ev, 2107, "off", proof, 1)
    assert episode["final"]["step"] == c.max_steps
    assert len(list(validate(c, episode))) == len(actions)

    # Even a self-consistent prefix must be rejected if the craft can still continue.
    decisions = episode["decisions"]
    truncated = dict(episode, decisions=decisions[:-1], final=decisions[-1]["state"])
    with pytest.raises(AssertionError, match="Truncated craft.*seed=2107"):
        list(validate(c, truncated))
    with pytest.raises(AssertionError, match="past step limit"):
        list(validate(replace(c, max_steps=c.max_steps - 1), episode))


def test_search_draws_do_not_change_replayed_conditions(monkeypatch):
    c, _ = panel("history")[0].contexts()
    c = replace(c, max_steps=8)
    ev = SimpleNamespace(query_metrics=lambda *_: O1LookupMetrics(True, 0, 0))
    proof = dict(white=False, guarantee=False)

    def search(s, ctx, oracle, evaluator, budget, rng, **kwargs):
        rng.random(budget)
        a = Action.DARING_TOUCH if s.expedience_active else Action.HASTY_TOUCH
        policy = np.zeros(len(ACTIONS))
        policy[a] = 1.0
        return SimpleNamespace(action=a, policy=policy, sims_executed=budget, root_value=0)

    monkeypatch.setattr(teacher, "fixed_advice", lambda *_: (None, None))
    monkeypatch.setattr(teacher.StrictHandoffController, "advise", lambda *_: None)
    monkeypatch.setattr(teacher, "search_advice", search)
    traces = []
    for budget in (1, 96):
        episode = teacher.rollout(c, None, ev, 2107, "off", proof, budget)
        traces.append([(d["success"], d["condition"]) for *_, d in validate(c, episode)])
    assert len(traces[0]) == c.max_steps and traces[0] == traces[1]


def test_row_buffer_rem_steps_averages_hits_only():
    c, _ = panel("history")[0].contexts()
    s_mix = SimState.initial(c)
    s_fail = replace(s_mix, step=1, progress=1)
    s_even = replace(s_mix, step=2, progress=2)
    fx = encode(s_mix, c, None)
    pi = np.eye(len(ACTIONS), dtype=np.float32)
    buf = RowBuffer(block_size=2)

    buf.add(c, s_mix, 1, fx, pi[0] > 0, pi[0], np.array([1.0, 10.0, 1.0]), 1)
    buf.add(c, s_mix, 1, fx, pi[0] > 0, pi[0], np.array([1.0, 10.0, 1.0]), 1)
    buf.add(c, s_mix, 1, fx, pi[0] > 0, pi[0], np.array([0.0, 40.0, 0.2]), 0)
    buf.add(c, s_fail, 1, fx, pi[1] > 0, pi[1], np.array([0.0, 40.0, 0.1]), 0)
    buf.add(c, s_even, 1, fx, pi[2] > 0, pi[2], np.array([1.0, 8.0, 1.0]), 1)
    buf.add(c, s_even, 1, fx, pi[2] > 0, pi[2], np.array([1.0, 12.0, 1.0]), 1)
    buf.add(c, s_even, 1, fx, pi[2] > 0, pi[2], np.array([0.0, 50.0, 0.1]), 0)
    buf.add(c, s_even, 1, fx, pi[2] > 0, pi[2], np.array([0.0, 60.0, 0.1]), 0)

    arr = buf.sample(3)
    by_rid = {int(np.argmax(row)): float(y[1]) for row, y in zip(arr["pi"], arr["y"], strict=True)}
    assert by_rid[0] == pytest.approx(10.0)
    assert by_rid[1] == pytest.approx(0.0)
    assert by_rid[2] == pytest.approx(10.0)


def test_one_step_win_and_terminal_loss():
    c, _ = panel("history")[0].contexts()
    init = replace(SimState.initial(c), durability=5, step=3)
    legal = legal_action_mask(init, c)
    choices = terminal_choices(c, init, legal)
    assert choices[Action.MASTERS_MEND] and not choices[Action.BASIC_TOUCH]

    scores = torch.zeros((3, 4), requires_grad=True)
    lmask = torch.tensor([[True, True, True, False]] * 3)
    preferred = lmask.clone()
    preferred[0, 0] = False
    preferred[1] = False
    loss = allowed_mass_loss(scores, lmask, preferred)
    assert loss.item() == pytest.approx(np.log(1.5))
    loss.backward()
    assert scores.grad[0, 0] > 0 and scores.grad[0, 1] < 0


def test_read_requires_annotated_train_file(tmp_path):
    file = tmp_path / "data.npz"
    common = dict(
        rid=[10],
        C=[[0.0]],
        mask=[[True, False]],
        demo_weight=[1.0],
        demo_pi=[[1.0, 0.0]],
        y=[[1.0, 1.0, 1.0]],
    )
    np.savez(file, **common)
    with pytest.raises(ValueError):
        read(file, "cpu", filter_demos=True, terminal=True)
    np.savez(file, terminal=[[True, True]], **common)
    with pytest.raises(ValueError):
        read(file, "cpu", filter_demos=True, terminal=True)
    np.savez(file, terminal=[[True, False]], **common)
    arrays, _ = read(file, "cpu", filter_demos=True, terminal=True)
    assert arrays[-1].tolist() == [[True, False]]
