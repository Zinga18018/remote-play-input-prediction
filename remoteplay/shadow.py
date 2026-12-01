"""Latest-only inference worker; predictions are logged, never sent to a controller."""
import time
import json
from collections import deque
from queue import Queue, Full, Empty
from threading import Thread
import numpy as np
import torch
from .data import HISTORY, VISUAL_HISTORY, STEP_MS, tensors
from .model import Predictor

class Shadow:
    def __init__(self, checkpoint, output):
        self.device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if self.device.type=='cpu': torch.set_num_threads(min(4,torch.get_num_threads()))
        ck=torch.load(checkpoint,map_location=self.device,weights_only=True)
        self.model=Predictor(ck['kind']).to(self.device).eval(); self.model.load_state_dict(ck['weights'])
        self.file=open(output,'x',encoding='utf-8'); self.buffer=deque(maxlen=HISTORY*3); self.queue=Queue(maxsize=1); self.error=None
        self.thread=Thread(target=self.run,daemon=True); self.thread.start()
    def offer(self,t,frame,a):
        self.buffer.append((t,frame.copy(),a.copy()))
        ts=np.array([row[0] for row in self.buffer]); wanted=t-np.arange(HISTORY-1,-1,-1)*STEP_MS*1_000_000
        idx=np.searchsorted(ts,wanted,side='right')-1
        if idx[0]<0 or np.any(wanted-ts[idx]>20_000_000): return
        frames=np.stack([self.buffer[i][1] for i in idx[-VISUAL_HISTORY:]])
        history=np.stack([self.buffer[i][2] for i in idx])
        task=(t,time.monotonic_ns(),frames,history)
        try: self.queue.put_nowait(task)
        except Full:
            try: self.queue.get_nowait()
            except Empty: pass
            try: self.queue.put_nowait(task)
            except Full: pass
    def run(self):
        try:
            with torch.inference_mode():
                while True:
                    task=self.queue.get()
                    if task is None: break
                    t,enqueued,frames,history=task; start=time.monotonic_ns()
                    f,h=tensors(frames,history)
                    m,s=self.model(f[None].to(self.device),h[None].to(self.device))
                    mean,scale=m[0].cpu().tolist(),s[0].exp().cpu().tolist()
                    end=time.monotonic_ns()
                    self.file.write(json.dumps(dict(observation_ns=int(t),queue_ms=(start-enqueued)/1e6,inference_ms=(end-start)/1e6,total_ms=(end-enqueued)/1e6,mean=mean,scale=scale))+'\n')
                    self.file.flush()
        except Exception as e: self.error=e
    def close(self):
        if self.thread.is_alive():
            try: self.queue.get_nowait()
            except Empty: pass
            self.queue.put(None); self.thread.join()
        self.file.close()
        if self.error: print(f'Shadow inference failed: {self.error}')
