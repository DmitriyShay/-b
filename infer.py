from pathlib import Path
import tempfile,subprocess,sys
import numpy as np,soundfile as sf,joblib,imageio_ffmpeg
from pocketsphinx import Decoder
from preprocessing import norm
R=Path(__file__).resolve().parent
LABELS={'urgent':'срочно / высокий приоритет','not_urgent':'не срочно / обычный приоритет'}
def classify_audio(path):
 with tempfile.TemporaryDirectory() as d:
  wav=Path(d)/'audio.wav';subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-nostdin','-y','-i',str(path),'-ac','1','-ar','16000','-c:a','pcm_s16le',str(wav)],check=True,timeout=60)
  info=sf.info(wav)
  if info.duration>120: raise ValueError('Максимальная длительность — 120 секунд.')
  x,sr=sf.read(wav,dtype='int16');dec=Decoder(samprate=16000,loglevel='ERROR');dec.start_utt();dec.process_raw(x.tobytes(),False,True);dec.end_utt();hyp=dec.hyp();text=hyp.hypstr if hyp else ''
 if not text: raise ValueError('Речь не распознана. Проверьте аудиозапись.')
 data=joblib.load(R/'results/model.joblib');m,n=data['models'];w=data['weight'];p=w*m.predict_proba([text])[0]+(1-w)*n.predict_proba([text])[0]; idx=int(np.argmax(p));return text,str(data['classes'][idx]),float(p[idx])
if __name__=='__main__':
 if len(sys.argv)!=2:raise SystemExit('Usage: python infer.py message.ogg')
 text,label,confidence=classify_audio(sys.argv[1]);print('Текст:',text,'\nПриоритет:',LABELS[label], '\nОценка модели:',round(confidence,3))
