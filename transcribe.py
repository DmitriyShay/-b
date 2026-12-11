from pathlib import Path
import pandas as pd,soundfile as sf,numpy as np
from pocketsphinx import Decoder
from jiwer import wer
from sklearn.metrics import accuracy_score
from preprocessing import norm
ROOT=Path(__file__).resolve().parent
m=pd.read_csv(ROOT/'data/manifest.csv');path=ROOT/'data/asr.csv';done={}
if path.exists(): done=dict(zip(pd.read_csv(path).id,pd.read_csv(path).asr.fillna('')))
decoder=Decoder(samprate=16000,loglevel='ERROR')
for row in m.itertuples():
 if row.id in done: continue
 x,sr=sf.read(ROOT/row.audio,dtype='int16');assert sr==16000
 decoder.start_utt();decoder.process_raw(x.tobytes(),False,True);decoder.end_utt();hyp=decoder.hyp();done[row.id]=hyp.hypstr if hyp else ''
 pd.DataFrame([{'id':k,'asr':v} for k,v in done.items()]).to_csv(path,index=False)
 print(row.id,'progress',len(done),'/',len(m),flush=True)
merged=m.merge(pd.read_csv(path).fillna(''),on='id');print('WER all:',wer([norm(x) for x in merged.text],[norm(x) for x in merged.asr]),flush=True)
