import pandas as pd, re, unicodedata as u, hashlib, json
from pathlib import Path
from collections import Counter
from sklearn.metrics import classification_report, confusion_matrix
p=Path(__file__).resolve().parent
files=['AFINN-en-165 (1).txt','Shona_English_AFINN_Extenstion (1).txt']
def load(f):
 rows=[(u.normalize('NFKC',a.strip()).lower(),int(b)) for a,b in (l.rsplit('\t',1) for l in f.read_text(encoding='utf-8-sig').splitlines() if l.strip())]; return dict(rows)
def tokens(t):
 t=u.normalize('NFKC',str(t)); t=re.sub(r'^\s*RT\s+','',t,flags=re.I); t=re.sub(r'https?://\S+|www\.\S+',' ',t,flags=re.I); t=re.sub(r'@\w+',' ',t).replace('#',''); return re.sub(r"[^\w\s'\-]",' ',t.lower()).split()
d=pd.read_excel(p/'Shona_SA_Corpus.xlsx'); d.columns=d.columns.str.strip(); ts=[tokens(t) for t in d.Tweet]; gold=d.FinalLabel.map({'Negative':-1,'Neutral':0,'Positive':1}); assert gold.notna().all(); out={}; lexes=[]
for name in files:
 f=p/name; lex=load(f); lexes.append(lex); rows=[]; seen=set()
 for t in ts:
  h=[x for x in t if x in lex]; seen.update(h); s=[lex[x] for x in h]; pos=sum(x>0 for x in s); neg=sum(x<0 for x in s); rows.append((len(h),pos+neg,(pos>neg)-(pos<neg)))
 r=pd.DataFrame(rows,columns=['hits','polar','pred']); r['domain']=d.Domain; r['covered']=r.hits>0
 out[name]={'entries':len(lex),'polarity':dict(Counter((v>0)-(v<0) for v in lex.values())),'sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'posts':len(r),'covered':int(r.covered.sum()),'polar':int((r.polar>0).sum()),'tokens':sum(map(len,ts)),'hits':int(r.hits.sum()),'distinct':len(seen),'domains':r.groupby('domain').covered.agg(['sum','count']).to_dict('index'),'metrics':classification_report(gold,r.pred,labels=[-1,0,1],output_dict=True,zero_division=0),'confusion':confusion_matrix(gold,r.pred,labels=[-1,0,1]).tolist()}
a,b=lexes; common=a.keys()&b.keys(); out['overlap']={'shared':len(common),'original_only':len(a.keys()-b.keys()),'extension_only':len(b.keys()-a.keys()),'same_sign':sum((a[k]>0)-(a[k]<0)==(b[k]>0)-(b[k]<0) for k in common)}
(p/'SHONA_AFINN_Comparative_Results.json').write_text(json.dumps(out,indent=2)); print(json.dumps(out,indent=2))
