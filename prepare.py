from pathlib import Path
import argparse, urllib.request,zipfile,hashlib,shutil,re,json
import numpy as np,pandas as pd,soundfile as sf
from scipy.signal import resample_poly
from sklearn.model_selection import train_test_split

ROOT=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--source',default='');a=p.parse_args()
if a.source: source=Path(a.source)
else:
 z=ROOT/'dataset.zip'; print('Downloading Zenodo archive ...',flush=True)
 urllib.request.urlretrieve('https://zenodo.org/records/17502378/files/dataset.zip?download=1',z)
 assert hashlib.md5(z.read_bytes()).hexdigest()=='427b71b8019b0f7eebcccb162dc594e0'
 with zipfile.ZipFile(z) as f:f.extractall(ROOT/'raw')
 source=ROOT/'raw/dataset/data/english';z.unlink()
rows=[];out=ROOT/'data/audio';out.mkdir(parents=True,exist_ok=True)
for label in ['urgent','not_urgent']:
 txt=(source/label/'transcription_english.txt').read_text(encoding='utf8')
 for line in txt.splitlines():
  if '|' not in line:continue
  name,text=map(str.strip,line.split('|',1)); x,sr=sf.read(source/label/name,always_2d=True)
  mono=x.mean(axis=1); y=resample_poly(mono,1,3); target=out/f'{label}_{name[:-4]}.flac';sf.write(target,y,16000,subtype='PCM_16')
  # frame RMS proxy, not a true SNR: clips with low within-recording dynamic range may be silent/noisy
  n=320; frames=np.pad(y,(0,(-len(y))%n)).reshape(-1,n);rms=np.sqrt(np.mean(frames**2,axis=1)); p10,p90=np.percentile(rms,[10,90]); proxy=20*np.log10((p90+1e-8)/(p10+1e-8))
  rows.append({'id':name[:-4], 'label':label,'text':text,'audio':str(target.relative_to(ROOT)),'duration':len(x)/sr,'sample_rate_original':sr,'channels_original':x.shape[1],'amplitude_peak':float(np.max(np.abs(x))),'rms_p90_p10_db':float(proxy)})
df=pd.DataFrame(rows); tr,rest=train_test_split(df.index,test_size=.4,random_state=42,stratify=df.label);va,te=train_test_split(rest,test_size=.5,random_state=43,stratify=df.loc[rest,'label']);df['split']='';df.loc[tr,'split']='train';df.loc[va,'split']='validation';df.loc[te,'split']='test';df.to_csv(ROOT/'data/manifest.csv',index=False)
print('Prepared',len(df),'duration seconds',df.duration.sum(), 'splits',df.split.value_counts().to_dict(),flush=True)
