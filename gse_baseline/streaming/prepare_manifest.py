"""Freeze ten duration-stratified URGENT files and synthetic streaming edge cases."""
import argparse
import json
from pathlib import Path
import numpy as np
import soundfile as sf


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    rows=[]
    for path in sorted(args.input.glob('fileid_*.flac')):
        info=sf.info(path);rows.append(dict(path=str(path.resolve()),duration=info.duration,sample_rate=info.samplerate))
    rows.sort(key=lambda x:(x['duration'],x['path']))
    selected=[rows[int(i)] for i in np.linspace(0,len(rows)-1,10).round()]
    (args.output/'urgent10.json').write_text(json.dumps(dict(dataset='URGENT2026 track1 nonblind',files=selected),indent=2)+'\n')
    rng=np.random.default_rng(137)
    samples={'silence':np.zeros(16137),'impulse':np.r_[np.zeros(1600),.5,np.zeros(16137)],
             'short_tail':rng.normal(0,.02,737),'short1':np.zeros(1)}
    edges=[]
    for key,audio in samples.items():
        path=args.output/(key+'.wav');sf.write(path,audio.astype(np.float32),16000,subtype='FLOAT')
        edges.append(dict(path=str(path.resolve()),duration=len(audio)/16000,sample_rate=16000))
    (args.output/'edges.json').write_text(json.dumps(dict(files=edges),indent=2)+'\n')


if __name__=='__main__':main()
