"""Tiny untrusted-side adapter. Install OS sandbox BEFORE importing any policy."""
import ctypes
import json
from pathlib import Path
import sys
import numpy as np

root = Path(__file__).resolve().parent
policy_dir = Path.cwd()
sb = ctypes.CDLL('/usr/lib/libsandbox.dylib')
profile = (root/'sandbox.sb').read_text()
profile = profile.replace('(param "VENV")',json.dumps(str(root/'.policy')))
profile = profile.replace('(param "CODE")',json.dumps(str(policy_dir)))
err = ctypes.c_char_p()
if sb.sandbox_init(profile.encode(),0,ctypes.byref(err)) != 0:
    raise RuntimeError(err.value)
sys.argv = ['policy.py']
sys.path.insert(0,str(policy_dir))
from policy import Policy


def convert(x):
    if isinstance(x,np.ndarray):
        return x.tolist()
    if isinstance(x,np.generic):
        return x.item()
    raise TypeError(type(x))


def main():
    channel = sys.stdin.buffer
    task = json.loads(channel.readline())
    policy = Policy(task)
    while True:
        line = channel.readline()
        if not line:
            return
        obs = json.loads(line)
        for key in ('q','dq'):
            obs[key] = np.asarray(obs[key],dtype=np.float64)
        obs['cameras'] = {n:{k:np.array(v) for k,v in c.items()} for n,c in obs['cameras'].items()}
        obs['rgb'] = {name:np.frombuffer(channel.read(768*1024*3),np.uint8).reshape(768,1024,3).copy()
                      for name in obs['rgb']}
        action = policy.act(obs)
        print(json.dumps(action,default=convert,allow_nan=False,separators=(',',':')),flush=True)


main()
