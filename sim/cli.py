import argparse
import hashlib
import json
from pathlib import Path
import platform
import secrets
import sys
import time
import traceback

import mujoco as mj
import numpy as np
from PIL import Image
import bridge
from bridge import ROOT, require
import engine as E

def digest(b):
    return hashlib.sha256(b).hexdigest()


def sha(path):
    return digest(path.read_bytes())


def write(path,data):
    with path.open('x') as f:
        json.dump(data,f,sort_keys=True,indent=2,allow_nan=False)
        f.write('\n')


def load(path):
    return json.loads(path.read_bytes(),object_pairs_hook=bridge.unique)


def version():
    paths=['bridge.py','isolated.py','calibration.py','engine.py','original.py',
           'sandbox.sb','assets.json','requirements.lock','policy.lock','cli.py']
    paths += sorted(str(p.relative_to(ROOT)) for p in (ROOT/'canonical').glob('*.py'))
    return dict(hashes={p:sha(ROOT/p) for p in paths},python=platform.python_version(),
                platform=platform.platform(),mujoco=mj.__version__,numpy=np.__version__)


def command(world,a,delay):
    decoded=E.action(a,world.task,world.m)
    if decoded is None:
        return None
    if a.get('monitor'):
        world.schedule(delay)
    ctrl,f,views=decoded
    world.advance(ctrl,f)
    return views


def observation(w,sensor,views,out,index,record):
    rgb=sensor.rgb(w.d,views)
    for name,im in rgb.items():
        path=out/'rgb'/f'{index:06d}_{name}.png'
        if record:
            Image.fromarray(im).save(path,compress_level=1)
        else:
            with Image.open(path) as prev:
                require(np.array_equal(np.asarray(prev),im),'RGB mismatch '+path.name)
    return bridge.encode(*w.encoders(),rgb,w.task)


def files(out):
    return {str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*'))
            if p.is_file() and p!=out/'receipts.json'}


def run(args):
    out=args.out.absolute()
    require(out.resolve()==out,'no links in output')
    source=bridge.sources(args.policy)
    snapshot=version()
    meta=dict(version=1,task=args.task,distribution=args.distribution,seed=args.seed,dt=E.DT,
              runtime=snapshot,policy={k:digest(v) for k,v in source.items()},
              created_ns=time.time_ns(),run_id=secrets.token_hex(16))
    out.mkdir(parents=True,exist_ok=False)
    (out/'rgb').mkdir()
    (out/'policy').mkdir()
    for name,b in source.items():
        (out/'policy'/name).write_bytes(b)
    write(out/'start.json',meta)
    w=E.World(meta)
    views=['top']
    actor=sensor=None
    error=None
    index=0
    try:
        sensor=E.Sensor(w.m)
        actor=bridge.Process(w.task,source)
        with (out/'actions.jsonl').open('x') as log:
            while True:
                message=observation(w,sensor,views,out,index,True)
                a=actor.act(message)
                item=dict(step=w.i,time=w.d.time,views=views,observation_sha256=digest(message),action=a)
                log.write(json.dumps(item,separators=(',',':'),allow_nan=False)+'\n')
                log.flush()
                index+=1
                if type(a) is dict and a.get('monitor'):
                    meta['delay']=300+secrets.randbelow(401)
                views=command(w,a,meta.get('delay'))
                if views is None:
                    break
    except Exception:
        error=traceback.format_exc()
    finally:
        if actor:
            actor.close()
        if sensor:
            sensor.close()
    meta.update(steps=w.i,decisions=index,force_start=w.scheduled,finished_ns=time.time_ns())
    score=w.score()
    if error or snapshot!=version():
        score.update(success=False,error=error or 'engine changed while running')
    write(out/'meta.json',meta)
    np.savez(out/'trace.npz',**w.traces)
    write(out/'score.json',score)
    write(out/'receipts.json',files(out))
    print(out, json.dumps(score,ensure_ascii=False),flush=True)
    return 2 if 'error' in score else int(not score['success'])


def verify(args):
    out=args.out.absolute()
    require(out.resolve()==out and all(not p.is_symlink() and (p.is_dir() or p.stat().st_nlink==1)
                                      for p in out.rglob('*')),'linked evidence')
    receipts=load(out/'receipts.json')
    require(receipts==files(out),'receipt mismatch')
    meta=load(out/'meta.json')
    start=load(out/'start.json')
    require(meta['version']==1 and meta['runtime']==version() and meta['dt']==E.DT,'version mismatch')
    require(all(meta[k]==v for k,v in start.items()),'run identity drift')
    source=bridge.sources(out/'policy')
    require(meta['policy']=={k:digest(b) for k,b in source.items()},'policy drift')
    w=E.World(meta)
    sensor=E.Sensor(w.m)
    actor=None
    views=['top']
    try:
        actor=bridge.Process(w.task,source)
        with (out/'actions.jsonl').open() as log:
            count=0
            for line in log:
                item=json.loads(line,object_pairs_hook=bridge.unique)
                require(views is not None and item['step']==w.i and item['time']==w.d.time
                        and item['views']==views,'decision order')
                message=observation(w,sensor,views,out,count,False)
                require(digest(message)==item['observation_sha256'],'sensor mismatch')
                a=actor.act(message)
                require(json.dumps(a,sort_keys=True,allow_nan=False)==json.dumps(item['action'],sort_keys=True),
                        'action differs for same observed input')
                views=command(w,a,meta.get('delay'))
                count+=1
    finally:
        if actor:
            actor.close()
        sensor.close()
    require(views is None and meta['decisions']==count and w.i==meta['steps']
            and meta['force_start']==w.scheduled,'truncated run')
    with np.load(out/'trace.npz',allow_pickle=False) as trace:
        require(set(trace.files)==set(w.traces),'trace inventory')
        for key,data in w.traces.items():
            require(np.array_equal(trace[key],np.asarray(data)),'trajectory drift '+key)
    score=w.score()
    require(json.dumps(score,sort_keys=True)==json.dumps(load(out/'score.json'),sort_keys=True),'score mismatch')
    require(receipts==files(out)==load(out/'receipts.json') and meta['runtime']==version(),'changed evidence')
    print('Verified',count,'decisions',w.i,'steps',json.dumps(score))
    return int(not score['success'])


def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest='command',required=True)
    r=sub.add_parser('run')
    r.add_argument('--task',choices=E.TASKS,required=True)
    r.add_argument('--seed',type=int,required=True)
    r.add_argument('--policy',type=Path,required=True)
    r.add_argument('--distribution',choices=['iid','broad'],default='iid')
    for cmd in (r,sub.add_parser('verify')):
        cmd.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    return run(a) if a.command=='run' else verify(a)


if __name__=='__main__':
    try:
        sys.exit(main())
    except Exception as exc:
        traceback.print_exc()
        sys.exit(2)
