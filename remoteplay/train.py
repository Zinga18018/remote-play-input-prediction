"""Train with a held-out validation session; report on untouched test sessions."""
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from .data import Windows, split_sessions, HORIZONS
from .model import Predictor, loss_fn
from .gate import proposal


def device_for(name):
    return torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if name == 'auto' else name)

@torch.inference_mode()
def collect(model, loader, device):
    model.eval()
    rows = []
    for f,h,y in loader:
        m,s = model(f.to(device), h.to(device))
        last = h[:,-1:,:].expand_as(y)
        trend = (h[:,-1,:]-h[:,-3,:])/2
        ticks = torch.tensor(HORIZONS).reshape(1,-1,1)/25
        linear = last + trend[:,None,:]*ticks
        linear[...,:4].clamp_(-1,1); linear[...,4:].clamp_(0,1)
        rows.append([z.cpu().numpy() for z in (m,s.exp(),y,last,linear)])
    return [np.concatenate(z) for z in zip(*rows)]


def train(folder, output, kind='vit', epochs=5, batch=32, device='auto', seed=42):
    if epochs < 1: raise ValueError('epochs must be positive')
    torch.manual_seed(seed)
    dev = device_for(device)
    if dev.type == 'cpu': torch.set_num_threads(min(4,torch.get_num_threads()))
    tr,va,te = split_sessions(folder,seed)
    loaders = [DataLoader(Windows(p),batch_size=batch,shuffle=i==0) for i,p in enumerate((tr,va,te))]
    model = Predictor(kind).to(dev)
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=3e-4)
    output = Path(output); output.mkdir(parents=True,exist_ok=True)
    best = float('inf')
    for epoch in range(epochs):
        model.train(); losses=[]
        for f,h,y in loaders[0]:
            f,h,y = [z.to(dev) for z in (f,h,y)]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(*model(f,h),y)
            loss.backward(); opt.step(); losses.append(loss.item())
        m,s,y,last,linear = collect(model,loaders[1],dev)
        val = float(np.abs(m-y).mean())
        print(f'Epoch {epoch+1}: train NLL={np.mean(losses):.4f}, validation MAE={val:.4f}',flush=True)
        if val < best:
            best=val
            torch.save({'kind':kind,'weights':model.state_dict()},output/'model.pt')
    model.load_state_dict(torch.load(output/'model.pt',map_location=dev,weights_only=True)['weights'])
    m,s,y,last,_ = collect(model,loaders[1],dev)
    # Pick a gate on validation only, requiring improved stick MAE and low harmful-intervention rate.
    threshold = -1.
    best_gain=0.
    for candidate in np.quantile(s[...,:4],np.linspace(.1,1,10)):
        chosen,mask=proposal(last,m,s,candidate)
        changed = mask & (np.abs(chosen-last)>1e-4)
        error=np.abs(chosen-y); base=np.abs(last-y)
        harm=float(np.mean(error[changed]>base[changed]+.02)) if changed.any() else 0.
        gain=float((base-error).mean())
        if harm<=.1 and gain>best_gain:
            threshold,best_gain=float(candidate),gain
    report=evaluate(model,loaders[2],dev,threshold)
    report.update({'kind':kind,'gate_threshold':threshold,'validation_mae':best,'train_sessions':[p.name for p in tr],'validation_sessions':[p.name for p in va],'test_sessions':[p.name for p in te], 'note':'Offline forecasting, not measured latency improvement.'})
    (output/'metrics.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    return report


def evaluate(model, loader, device, threshold):
    m,s,y,last,linear = collect(model,loader,device)
    chosen,mask=proposal(last,m,s,threshold)
    result={}
    for i,ms in enumerate(HORIZONS):
        base=np.abs(last[:,i]-y[:,i]); error=np.abs(chosen[:,i]-y[:,i]); changed=mask[:,i,:4] & (np.abs(chosen[:,i,:4]-last[:,i,:4])>1e-4)
        result[str(ms)]={'persistence_mae':float(base.mean()),'linear_mae':float(np.abs(linear[:,i]-y[:,i]).mean()),'model_mae':float(np.abs(m[:,i]-y[:,i]).mean()),'gated_mae':float(error.mean()),'stick_intervention_fraction':float(changed.mean()),'harm_fraction_given_intervention':float(np.mean((error[:,:4]>base[:,:4]+.02)[changed])) if changed.any() else None}
    return {'samples':len(y),'horizons_ms':result}
