import numpy as np
import torch
import pytest
from remoteplay.data import window_indices, save_session, Windows, split_sessions
from remoteplay.synthetic import generate
from remoteplay.model import Predictor, loss_fn
from remoteplay.gate import proposal


def test_history_and_targets():
    t=np.arange(100)*25_000_000
    hi,yi=window_indices(t,20)
    assert hi.tolist()==list(range(5,21))
    assert yi.tolist()==[22,24,26]
    assert window_indices(t,0) is None
    assert window_indices(t,99) is None


def test_gate():
    a=np.array([.4,-.5,0,.9,.3,.7]); pred=np.array([.45,.5,.1,.4,.8,.1])
    chosen,allowed=proposal(a,pred,np.zeros(6),.1)
    assert allowed.tolist()==[True,False,False,False,False,False]
    assert np.allclose(chosen,[.45,-.5,0,.9,.3,.7])
    assert not proposal(a,pred,np.zeros(6),-1)[1].any()

@pytest.mark.parametrize('kind',['history','cnn','vit'])
def test_model(kind):
    torch.set_num_threads(2)
    model=Predictor(kind)
    m,s=model(torch.rand(2,4,3,64,96),torch.rand(2,16,6))
    assert m.shape==s.shape==(2,3,6)
    loss=loss_fn(m,s,torch.zeros_like(m)); loss.backward()
    assert torch.isfinite(loss)


def test_session_split(tmp_path):
    generate(tmp_path,3,1)
    tr,va,te=split_sessions(tmp_path)
    assert not set(tr)&set(va+te)
    assert len(Windows(tr))>0


def test_reject_future_frame(tmp_path):
    with pytest.raises(ValueError):
        save_session(tmp_path/'bad.npz',[0,1],np.zeros((2,64,96,3),np.uint8),np.zeros((2,6)),source='test',frame_times=[1,2])


def test_shadow_deadline(tmp_path):
    import json
    from remoteplay.replay import score
    generate(tmp_path,1,2)
    p=tmp_path/'pred.jsonl'
    p.write_text(json.dumps({'observation_ns':500_000_000,'total_ms':75,'mean':[[0]*6]*3})+'\n')
    r=score(tmp_path/'toy_00.npz',p,100)['horizons']
    assert r['50']['late']==1
    assert r['100']['mean_ideal_lead_ms']==25
    assert r['150']['mean_ideal_lead_ms']==75
