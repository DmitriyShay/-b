from pathlib import Path
import pandas as pd,numpy as np,soundfile as sf,json
R=Path(__file__).resolve().parent;m=pd.read_csv(R/'data/manifest.csv'); samples=zero=clip=quiet=blocks=0
for r in m.itertuples():
 x,sr=sf.read(R/r.audio,dtype='int16');samples+=len(x);zero+=int((x==0).sum());clip+=int((np.abs(x.astype('int32'))>=32767).sum());y=x[:len(x)//320*320].astype('float64').reshape(-1,320)/32768;db=20*np.log10(np.sqrt(np.mean(y*y,axis=1))+1e-12);quiet+=int((db < -50).sum());blocks+=len(db)
d={'count':len(m),'duration_seconds':m.duration.sum(),'duration_min':m.duration.min(),'duration_max':m.duration.max(),'duration_mean':m.duration.mean(),'zero_sample_fraction':zero/samples,'clipped_samples_normalized':clip,'quiet_frames_under_minus_50_dbfs':quiet,'total_full_20ms_frames':blocks,'quiet_frame_fraction':quiet/blocks,'warning':'Low-energy frames include silence; these figures do not estimate noise or SNR.'}
(R/'results/audio_quality.json').write_text(json.dumps(d,indent=2));print(json.dumps(d,indent=2))
