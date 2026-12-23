"""Controls for accidental acceptance. Original certificates are never edited."""
from fractions import Fraction as Q
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from replay import replay


def reject(record, eta, label):
    with TemporaryDirectory() as tmp:
        target=Path(tmp)/'mutant.json'
        target.write_text(json.dumps(record))
        try:
            replay(target,16,80,eta,{3})
        except ValueError:
            print('PASS: rejected',label)
            return
        raise ArithmeticError('incorrectly accepted '+label)


if __name__=='__main__':
    damped=json.loads(Path('rational_damped.json').read_text())
    damped['eta']=[1,1]
    reject(damped,Q(1),'damped economy with step rounded to one')
    full=json.loads(Path('rational_full.json').read_text())
    full['agents'][0][-1][0]+=1
    reject(full,Q(1),'one altered integer taste weight')
    full=json.loads(Path('rational_full.json').read_text())
    full['prices'][1],full['prices'][2]=full['prices'][2],full['prices'][1]
    reject(full,Q(1),'permuted dates')
