"""Capture locally visible frames and gamepad states without controlling the console."""
import time
from pathlib import Path
import json
import numpy as np
from .data import save_session


def setup_gamepad(index, mapping):
    import pygame
    pygame.init(); pygame.joystick.init()
    if pygame.joystick.get_count() <= index:
        raise RuntimeError('No gamepad at that index. Connect it and run remoteplay gamepads.')
    pad = pygame.joystick.Joystick(index); pad.init()
    axes = mapping['axes']; invert = mapping.get('invert', [False]*6)
    if len(axes)!=6 or len(invert)!=6 or min(axes)<0 or max(axes)>=pad.get_numaxes():
        raise ValueError('Mapping requires six valid axis indices and six invert flags.')
    def read():
        pygame.event.pump()
        a = np.array([pad.get_axis(i) for i in axes], dtype=np.float32)
        a[np.asarray(invert,dtype=bool)] *= -1
        a[4:] = (a[4:]+1)/2 if mapping.get('signed_triggers',True) else a[4:]
        a[:4] = np.clip(a[:4],-1,1); a[4:] = np.clip(a[4:],0,1)
        b = [pad.get_button(i) for i in range(pad.get_numbuttons())]
        return a,b
    return pygame, read


def gamepads():
    import pygame
    pygame.init(); pygame.joystick.init()
    try:
        for i in range(pygame.joystick.get_count()):
            p = pygame.joystick.Joystick(i); p.init()
            print(i,p.get_name(),f'axes={p.get_numaxes()} buttons={p.get_numbuttons()}')
        if not pygame.joystick.get_count(): print('No controllers found.')
    finally: pygame.quit()


def inspect_pad(index):
    import pygame
    pygame.init(); pygame.joystick.init(); p=pygame.joystick.Joystick(index); p.init()
    try:
        while True:
            pygame.event.pump()
            print(' '.join(f'{i}:{p.get_axis(i):+.2f}' for i in range(p.get_numaxes())),end='\r',flush=True)
            time.sleep(.1)
    except KeyboardInterrupt: pass
    finally: pygame.quit()


def record(output, seconds, mapping_path, index=0, region=None, registration=None, checkpoint=None):
    import cv2
    if not 1 <= seconds <= 300: raise ValueError('Record 1–300 seconds per file; repeat for longer data collection.')
    if Path(output).exists(): raise FileExistsError(output)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    mapping=json.loads(Path(mapping_path).read_text())
    pygame, read = setup_gamepad(index,mapping)
    ts=[]; ft=[]; frames=[]; actions=[]; buttons=[]
    worker=None
    if checkpoint:
        from .shadow import Shadow
        worker=Shadow(checkpoint, str(output)+'.predictions.jsonl')
    start=time.monotonic_ns(); deadline=start+int(seconds*1e9)
    def append(rgb, captured):
        small=cv2.resize(rgb,(96,64),interpolation=cv2.INTER_AREA)
        a,b=read(); now=time.monotonic_ns()
        ts.append(now-start); ft.append(captured-start); frames.append(small); actions.append(a); buttons.append(b)
        if worker: worker.offer(now-start, small, a)
    try:
        if registration:
            # Public API from chiaki-py 0.3.4. Viewer is experimental; no automated controller forwarding here.
            from chiaki_py import Session, Serializer, HostRegistration
            reg=Serializer.load(HostRegistration, Path(registration))
            with Session(reg) as session:
                for rgb in session.frames(max_fps=40):
                    captured=time.monotonic_ns(); append(rgb,captured)
                    cv2.imshow('Remote Play frame preview',cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
                    if cv2.waitKey(1)&255==ord('q') or time.monotonic_ns()>=deadline: break
        else:
            import mss
            if region is None: raise ValueError('A game-only capture rectangle is required.')
            left,top,width,height=region
            if width<=0 or height<=0: raise ValueError('Invalid capture rectangle.')
            with mss.mss() as sct:
                next_tick=time.monotonic_ns()
                while time.monotonic_ns()<deadline:
                    shot=np.asarray(sct.grab(dict(left=left,top=top,width=width,height=height)))
                    captured=time.monotonic_ns()
                    append(cv2.cvtColor(shot,cv2.COLOR_BGRA2RGB),captured)
                    next_tick+=25_000_000
                    now=time.monotonic_ns()
                    if next_tick<now: next_tick=now
                    time.sleep(max(0,(next_tick-now)/1e9))
    except KeyboardInterrupt: pass
    finally:
        pygame.quit(); cv2.destroyAllWindows()
        if worker: worker.close()
        if len(ts)>1:
            save_session(output,ts,frames,actions,source='chiaki_decode_preview' if registration else 'screen_observer',buttons=buttons,frame_times=ft)
            print(f'Saved {len(ts)} observations to {output}; median interval {np.median(np.diff(ts))/1e6:.1f} ms')


def pair(output, host_ip, pin):
    from chiaki_py import discover_hosts, register_host, Serializer
    from chiaki_py.psn import PSNLoginQt
    if Path(output).exists(): raise FileExistsError(output)
    hosts=discover_hosts(timeout=5.0)
    host=next((h for h in hosts if h.host_addr==host_ip),None)
    if host is None: raise RuntimeError('Console not discovered. Use same LAN and wake PS5 first.')
    account=PSNLoginQt.login()
    reg=register_host(host=host.host_addr,psn_id=account.user_rpid,pin=pin,target=host.target)
    Path(output).parent.mkdir(parents=True,exist_ok=True)
    Serializer.save(reg,Path(output))
    print('Pairing saved locally. Never commit this file.')
