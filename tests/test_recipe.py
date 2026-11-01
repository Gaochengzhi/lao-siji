"""python -m tests.test_recipe from the repo root. Checks that need no store: the adapter's gate, plan geometry, the schedule."""
import math
from types import SimpleNamespace

import torch

from laosiji.model.adapter import Adapter
from laosiji.train.geometry import agent_hinge, densify, densify_valid, sample_sdf, shape_only
from laosiji.train.loop import learning_rate


def test_untrained_adapter_adds_zero():
    assert Adapter()(torch.randn(3, 220)).abs().max() == 0


def test_present_gates_the_bias():
    adapter = Adapter()
    torch.nn.init.normal_(adapter.out.weight)
    torch.nn.init.normal_(adapter.route.out.weight)
    row = torch.randn(3, 220)
    assert adapter(row).abs().max() > 0
    row[:, 0] = 0
    assert adapter(row).abs().max() == 0


def test_shape_only_moves_poses_across_their_heading():
    x, y = torch.ones(1, 8, requires_grad=True), torch.ones(1, 8, requires_grad=True)
    xs, ys = shape_only(x, y, torch.zeros(1, 8))
    (xs.sum() + ys.sum()).backward()
    assert x.grad.abs().max() == 0 and (y.grad == 1).all()


def test_canvas_reads_outside_as_clear():
    raster, geom = -torch.ones(1, 128, 96), torch.tensor([[-8.0, -24.0, 0.5, 0.5]])
    v = sample_sdf(raster, torch.tensor([[[10.0, 0.0], [60.0, 0.0]]]), geom)
    assert v[0, 0] == -1 and v[0, 1] == 20


def test_interpolation_ends_on_the_poses():
    poses = torch.arange(9.0)[None, :, None]
    dense = densify(poses)
    assert dense.shape == (1, 41, 1) and dense[0, 0, 0] == 0 and dense[0, 5, 0] == 1 and dense[0, 40, 0] == 8
    valid = torch.ones(1, 9, 1, dtype=torch.bool)
    valid[0, 2] = False
    assert not densify_valid(valid)[0, 6:15].any() and densify_valid(valid)[0, 5:16].sum() == 2


def test_agent_hinge_needs_an_object_ahead():
    stand = torch.zeros(1, 41, 3)
    ahead = torch.tensor([[[[5.0, 0.0, 0.0, 4.0, 2.0]]]]).expand(1, 41, 1, 5)
    valid = torch.ones(1, 41, 1, dtype=torch.bool)
    assert agent_hinge(stand, ahead, valid, 0.3) > 0
    behind = ahead * torch.tensor([-2.0, 0, 0, 1, 1])
    assert agent_hinge(stand, behind, valid, 0.3) == 0


def test_second_cosine():
    r = SimpleNamespace(total=19500, at=10000, floor=0.1)
    group = dict(base=3e-5, warmup=300, second=3e-6, second_warmup=500)
    assert math.isclose(learning_rate(group, 0, r.total, r.at, r.floor), 3e-5 / 300, rel_tol=1e-6)
    assert math.isclose(learning_rate(group, r.at, r.total, r.at, r.floor), 3e-6 / 500, rel_tol=1e-6)
    assert math.isclose(learning_rate(group, r.total, r.total, r.at, r.floor), 3e-6 * 0.1, rel_tol=1e-6)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
