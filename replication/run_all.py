"""Execute all replay and reproduction checks in a private temporary directory."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

if not __debug__:
    raise SystemExit('Run with assertions enabled')
src = Path(__file__).resolve().parent
def run(stage, *args, cwd=src):
    print('>>>',stage,*args,flush=True)
    subprocess.run([sys.executable,'-B',str(src/stage),*args],check=True,cwd=cwd,
                   env={**os.environ,'OPENBLAS_NUM_THREADS':'1'})

if __name__=='__main__':
    run('replay.py')
    run('negative_tests.py')
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        run('rational.py',cwd=root)
        run('direct.py','--export',cwd=root)
        files = sorted(list(src.glob('*.json'))+list(src.glob('*.hex')))
        if len(files)!=6 or any((root/f.name).read_bytes()!=f.read_bytes() for f in files):
            raise RuntimeError('saved certificates differ')
        print('PASS: reproduced all six certificate data files byte for byte',flush=True)
    run('rectangle.py')
    run('discovery.py')
    run('verify.py')
    run('interval_lists.py','--demo')
    run('rotating.py')
    print('All checks passed.')
