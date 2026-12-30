"""Clean policy staging and narrow JSON/uint8 transport. No pickle or shared memory."""
import ast
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import numpy as np
from calibration import cameras, H, W

ROOT = Path(__file__).resolve().parent
ALLOWED = {'numpy','scipy','PIL','math','itertools','collections','functools','dataclasses',
           'typing','enum','statistics','operator','bisect','copy','heapq','numbers','abc'}
BANNED = {'open','eval','exec','globals','locals','vars','compile','getattr','setattr','__import__',
          'breakpoint','input','load','save','memmap','fromfile','tofile','ctypes','ctypeslib','system',
          'spawn','subprocess','os','sys','socket','pickle','popen','mujoco','random','seed'}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sources(folder):
    require(folder.is_dir() and not folder.is_symlink(),'expected a directory of clean policy modules')
    files = {}
    for f in folder.iterdir():
        if f.name in ('__pycache__','.DS_Store'):
            continue
        require(f.is_file() and not f.is_symlink() and f.suffix=='.py' and f.stem.isidentifier(),
                'only standalone Python source modules allowed: '+f.name)
        files[f.name] = f.read_bytes()
    require('policy.py' in files,'policy.py required')
    allowed = ALLOWED | {p[:-3] for p in files}
    for name,source in files.items():
        for node in ast.walk(ast.parse(source,name)):
            if isinstance(node,ast.Import):
                for item in node.names:
                    require(item.name.split('.')[0] in allowed,'import not allowed: '+item.name)
            if isinstance(node,ast.ImportFrom):
                require(not node.level and node.module.split('.')[0] in allowed,'invalid import')
                require(all(a.name not in BANNED and a.name!='*' for a in node.names),'invalid import member')
            if isinstance(node,(ast.Name,ast.Attribute)):
                k = node.id if isinstance(node,ast.Name) else node.attr
                require((k not in BANNED or (isinstance(node,ast.Name) and k=='socket')) and not k.startswith('__'),'restricted policy symbol '+k)
    return files


def encode(q,dq,rgb,task):
    n = 2 if task=='cube' else 1
    for value in (q,dq):
        require(type(value) is np.ndarray and value.shape==(n,9) and np.isfinite(value).all(),'encoder shape')
    cal = cameras()
    header = dict(q=q.tolist(),dq=dq.tolist(),rgb=list(rgb),
                  cameras={k:{a:b.tolist() for a,b in v.items()} for k,v in cal.items()})
    msg = [json.dumps(header,allow_nan=False,separators=(',',':')).encode()+b'\n']
    for key,im in rgb.items():
        require(key in cal and im.shape==(H,W,3) and im.dtype==np.uint8,'invalid optical channel')
        msg.append(im.tobytes())
    return b''.join(msg)


def unique(pairs):
    d = dict(pairs)
    require(len(d)==len(pairs),'duplicate JSON key')
    return d


class Process:
    def __init__(self,task,files):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT/'.cache')
        folder = Path(self.temp.name)
        for name,b in files.items():
            (folder/name).write_bytes(b)
        env = {x:'1' for x in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
                                'VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS')}
        env['LC_ALL']='C'
        self.child = subprocess.Popen([str(ROOT/'.policy/bin/python'),'-IB',str(ROOT/'isolated.py')],
                                      cwd=folder,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                      close_fds=True,start_new_session=True)
        self.child.stdin.write(json.dumps(task).encode()+b'\n')

    def act(self,message):
        def expired(*_):
            raise TimeoutError('policy exceeded 90 seconds per response')
        old = signal.signal(signal.SIGALRM,expired)
        signal.alarm(90)
        try:
            self.child.stdin.write(message)
            self.child.stdin.flush()
            line = self.child.stdout.readline(512*1024)
            require(line.endswith(b'\n'),'policy closed or malformed response')
            return json.loads(line,object_pairs_hook=unique)
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM,old)

    def close(self):
        if self.child.poll() is None:
            self.child.kill()
        self.child.wait()
        self.child.stdout.close()
        try:
            self.child.stdin.close()
        except BrokenPipeError:
            pass
        self.temp.cleanup()
