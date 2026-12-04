"""Response-level identities with the epsilon and zero-variance branches used in training."""
import pytest
import torch
from permstudy.advantages import compute_controlled_advantage


@pytest.mark.parametrize("ab,ba", [
    ([1.3]*8, [1.3]*8),
    ([1.3]*8, [-0.7]*8),
    ([1.3]*8, [1.3,-0.7]*4),
    ([1.3,-0.7]*4, [-0.7,1.3]*4),
    ([1.3,-1.3,-0.7,1.3]*2, [1.3]*6+[-0.7]*2),
])
def test_within_between_formula(ab,ba):
    r = torch.tensor(ab+ba, dtype=torch.float64)
    eps = 1e-6
    local_mean = torch.tensor([sum(ab)/8]*8 + [sum(ba)/8]*8, dtype=r.dtype)
    global_std = r.std(correction=0)
    within = (r-local_mean)/(global_std+eps)
    between = (local_mean-r.mean())/(global_std+eps)
    local_std = r.view(2,8).std(dim=1,correction=0).repeat_interleave(8)
    for mode in ("global_only","eis","alc"):
        v = compute_controlled_advantage(r,[0]*16,[0]*8+[1]*8,list(range(8))*2,mode=mode,eps=eps)
        w = {"global_only":0., "eis":1., "alc":min(1.,abs(sum(ab)-sum(ba))/8/(global_std.item()+eps))}[mode]
        final = between+(1+w*(global_std+eps)/(local_std+eps))*within
        torch.testing.assert_close(v.advantage,final,atol=1e-8,rtol=1e-8)
        torch.testing.assert_close(v.global_advantage,within+between,atol=1e-8,rtol=1e-8)
        torch.testing.assert_close((within*between).mean(),r.new_tensor(0.),atol=1e-8,rtol=0.)
        assert (v.local_advantage[v.local_std==0] == 0).all()
