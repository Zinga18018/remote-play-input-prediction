import argparse
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description='Remote Play input forecasting experiments')
    sub=p.add_subparsers(dest='cmd',required=True)
    s=sub.add_parser('simulate'); s.add_argument('folder'); s.add_argument('--sessions',type=int,default=6); s.add_argument('--seconds',type=int,default=10)
    t=sub.add_parser('train'); t.add_argument('folder'); t.add_argument('output'); t.add_argument('--model',choices=['history','cnn','vit','pretrained'],default='vit'); t.add_argument('--epochs',type=int,default=5); t.add_argument('--batch',type=int,default=32); t.add_argument('--device',default='auto')
    e=sub.add_parser('score-shadow'); e.add_argument('recording'); e.add_argument('predictions'); e.add_argument('--upstream-ms',type=float,default=100)
    sub.add_parser('gamepads')
    i=sub.add_parser('inspect-pad'); i.add_argument('--index',type=int,default=0)
    a=sub.add_parser('pair'); a.add_argument('host'); a.add_argument('pin'); a.add_argument('--output',default='cache/registration.json')
    for cmd in ('record','native-preview'):
        r=sub.add_parser(cmd); r.add_argument('output'); r.add_argument('--seconds',type=int,default=30); r.add_argument('--mapping',default='controller.example.json'); r.add_argument('--index',type=int,default=0); r.add_argument('--checkpoint')
        if cmd=='record': r.add_argument('--region',type=int,nargs=4,required=True,metavar=('LEFT','TOP','WIDTH','HEIGHT'))
        else: r.add_argument('--registration',default='cache/registration.json')
    args=p.parse_args()
    if args.cmd=='simulate':
        from .synthetic import generate
        generate(args.folder,args.sessions,args.seconds)
    elif args.cmd=='train':
        from .train import train
        train(args.folder,args.output,args.model,args.epochs,args.batch,args.device)
    elif args.cmd=='score-shadow':
        import json
        from .replay import score
        print(json.dumps(score(args.recording,args.predictions,args.upstream_ms),indent=2))
    elif args.cmd in ('gamepads','inspect-pad','pair','record','native-preview'):
        from . import capture
        if args.cmd=='gamepads': capture.gamepads()
        elif args.cmd=='inspect-pad': capture.inspect_pad(args.index)
        elif args.cmd=='pair': capture.pair(args.output,args.host,args.pin)
        else: capture.record(args.output,args.seconds,args.mapping,args.index,region=getattr(args,'region',None),registration=getattr(args,'registration',None),checkpoint=args.checkpoint)

if __name__=='__main__': main()
