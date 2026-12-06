import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from planner import K, NH, Planner, drive_id, split, wta_loss


def test_split_never_shares_a_drive():
    segs = [f"/d/Chunk_{c}_dongle_2018-0{m}-01--10-00-00_{s}" for c in range(1, 4) for m in range(1, 9) for s in range(5)]
    tr, va = split(segs)
    assert va and tr and not ({drive_id(d) for d in tr} & {drive_id(d) for d in va})


def test_wta_only_trains_the_closest_candidate():
    target = torch.randn(4, NH, 2)
    paths = torch.randn(4, K, NH, 2) * 5
    paths[:, 2] = target                                           # candidate 2 is exactly right
    logits = torch.zeros(4, K, requires_grad=True)
    paths.requires_grad_(True)
    loss = wta_loss(paths, logits, target)
    loss.backward()
    assert paths.grad[:, [0, 1, 3, 4]].abs().sum() == 0            # the wrong candidates are left alone
    assert logits.grad[:, 2].sum() < 0                             # confidence moves toward candidate 2


def test_planner_shapes():
    m = Planner(pretrained=False).eval()
    p, l = m(torch.randn(2, 6, 120, 160), torch.tensor([20.0, 30.0]))
    assert p.shape == (2, K, NH, 2) and l.shape == (2, K)
