import torch
from experiments.vae.frozen_correction import blend, paired
from latentmol.models.bond_attention_correction import BondCorrection,correction_loss
from latentmol.representation import DecoderOutput,GraphSpec


def test_correction():
    torch.manual_seed(5)
    spec = GraphSpec(max_nodes=5)
    head = BondCorrection(spec)
    a = torch.zeros(2,5,len(spec.atomic_numbers))
    a[:,:,1] = 3
    c = torch.randn(2,5,len(spec.formal_charges))
    b = torch.randn(2,5,5,len(spec.bond_names),requires_grad=True)
    raw = DecoderOutput(a,c,b)
    pred = head(raw)
    assert torch.equal(pred.bonds,raw.symmetric_bond_logits)
    t = raw.harden(spec).bonds
    assert correction_loss(raw,pred,t) == 0
    t[0,0,1] = t[0,1,0] = (t[0,0,1]+1)%5
    loss = correction_loss(raw,pred,t)
    loss.backward()
    assert head.readout[-1].weight.grad.norm() > 0
    torch.optim.SGD(head.parameters(),lr=.001).step()
    result = head(raw)
    assert correction_loss(raw,result,t) < loss
    assert result.atoms is a and result.charges is c
    torch.testing.assert_close(result.bonds,result.bonds.transpose(1,2))
    p = [2,1,4,3,0]
    shuffled = head(DecoderOutput(a[:,p],c[:,p],b[:,p][:,:,p]))
    torch.testing.assert_close(shuffled.bonds,result.bonds[:,p][:,:,p])
    grad, = torch.autograd.grad(result.bonds.sum(),b)
    assert grad.isfinite().all() and grad.norm() > 0


def test_blend_and_pair():
    a,b = torch.nn.Linear(3,2),torch.nn.Linear(3,2)
    torch.testing.assert_close(blend(a,b,.25)["weight"],.75*a.weight+.25*b.weight)
    first = dict(seed=5,validation_rows=[],targets=[],argmax=[None,"CC","CC"],
                 argmax_failure_detail=["disconnected",None,None])
    second = dict(first,argmax=["CC",None,"CN"],argmax_failure_detail=[None,"valence",None])
    result = paired(first,second)
    assert result["fixes"] == result["regressions"] == 1 and result["difference"] == 0
