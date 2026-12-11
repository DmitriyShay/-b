from pathlib import Path
import re,unicodedata,json
import numpy as np,pandas as pd,joblib
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix
from jiwer import wer
R=Path(__file__).resolve().parent

from preprocessing import norm
def main():
 df=pd.read_csv(R/'data/manifest.csv');a=pd.read_csv(R/'data/asr.csv').fillna('');df=df.merge(a,on='id');tr=df[df.split=='train'];va=df[df.split=='validation'];te=df[df.split=='test']
 models=[make_pipeline(TfidfVectorizer(preprocessor=norm,ngram_range=(1,2),sublinear_tf=True),LogisticRegression(C=2,max_iter=1000,random_state=42)),make_pipeline(TfidfVectorizer(preprocessor=norm,ngram_range=(1,2),sublinear_tf=True),MultinomialNB(alpha=.5))]
 aug=pd.read_csv(R/'data/tts_asr.csv').fillna('')
 assert set(aug.id).issubset(set(tr.id)) and not (set(aug.id)&set(va.id)) and not (set(aug.id)&set(te.id))
 xtrain=pd.concat([tr.text,aug.asr],ignore_index=True);ytrain=pd.concat([tr.label,aug.label],ignore_index=True)
 for m in models:m.fit(xtrain,ytrain)
 c=models[0].classes_;assert np.array_equal(c,models[1].classes_)
 def pred(part,w,col='text'):
  ps=[m.predict_proba(part[col]) for m in models];prob=w*ps[0]+(1-w)*ps[1];return c[prob.argmax(axis=1)],prob
 # deterministic tie preference 0.5, then closest to 0.5; model selection only on val.
 weights=[.5,.4,.6,.3,.7,.2,.8,.1,.9,0.,1.];scores=[accuracy_score(va.label,pred(va,w)[0]) for w in weights];w=weights[int(np.argmax(scores))]
 outs={}
 for col in ['text','asr']:
  pr,prob=pred(te,w,col);rep=classification_report(te.label,pr,output_dict=True,zero_division=0);outs[col]={'accuracy':accuracy_score(te.label,pr),'macro_f1':rep['macro avg']['f1-score'],'report':rep,'matrix_labels':c.tolist(),'confusion_matrix':confusion_matrix(te.label,pr,labels=c).tolist()}
  q=te[['id','label','text','asr']].copy();q['prediction']=pr;q['confidence']=prob.max(axis=1);q.to_csv(R/f'results/predictions_{col}.csv',index=False)
 m={'weights':{'lr':w,'nb':1-w},'validation_scores':[{'weight_lr':i,'accuracy':s} for i,s in zip(weights,scores)],'test':outs,'wer_all':wer([norm(x) for x in df.text],[norm(x) for x in df.asr]),'wer_test':wer([norm(x) for x in te.text],[norm(x) for x in te.asr])}
 (R/'results/metrics.json').write_text(json.dumps(m,indent=2));joblib.dump({'models':models,'weight':w,'classes':c},R/'results/model.joblib');print(json.dumps(m,indent=2))
if __name__=='__main__':main()
