"""표본을 실제 단어 속에 넣어 외부 판독기(PaddleOCR)로 읽힌다"""
import os
import sys,json,re,random,time,numpy as np; S=os.environ.get("SON_WORK","work"); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from collections import Counter,defaultdict; from multiprocessing import Pool; from PIL import Image
import pyarrow.parquet as pq
def read(t,font,force=None):
    import ocr; from sonhangul.render import render_text,HandStyle; from sonhangul.ink import get_pen; from sonhangul import realhand as R
    if force is not None:
        ch,i=force; orig=R.RealHand.pick; R.RealHand.pick=lambda self,c,swap=0: self.glyphs[ch][i] if c==ch else (self.glyphs[c][0] if self.glyphs.get(c) else orig(self,c,swap))
    try: al=render_text(t,HandStyle(font=font,size=56,seed=1,messiness=.3 if font=="real" else 1,wobble=0),get_pen("gel"),width=700).alpha
    finally:
        if force is not None: R.RealHand.pick=orig
    ys,xs=np.nonzero(al>.2); im=Image.fromarray(np.uint8(255-255*al[ys.min()-6:ys.max()+7,xs.min()-10:xs.max()+11])); return ocr.decode(ocr.logits([im])[0])[0].replace(" ","")
def base(w): return w,read(w,"gaegu")==w
def one(a): c,i,w=a; s=read(w,"real",(c,i)); return c,i,(len(s)==len(w) and all(s[k]==c for k,x in enumerate(w) if x==c)) or (len(s)!=len(w) and s.count(c)>=w.count(c))
if __name__=="__main__":
    t0=time.time(); random.seed(0); from sonhangul.penbank import load_bank,CHOICES; g=load_bank()["glyphs"]
    tx=pq.read_table(S+"/hf/recordings.parquet",columns=["text"]).column(0).to_pylist(); W=Counter(w for t in tx for w in re.sub("[^가-힣 ]"," ",t).split() if 2<=len(w)<=5); by=defaultdict(list)
    for w,_ in W.most_common():
        for c in set(w): by[c].append(w)
    F=json.load(open(S+"/extra_from.json")) if len(sys.argv)>1 else None; pick={c:v[:7 if not F else 14] for c,v in by.items() if c in g and (not F or c in F)}; need=sorted({w for v in pick.values() for w in v}); print("글자",len(pick),"단어",len(need),flush=True)
    with Pool(4) as p:
        ok={w for w,o in p.imap_unordered(base,need,chunksize=20) if o}; print("기준 글씨체로 읽히는 단어",f"{len(ok)/len(need):.0%}",round(time.time()-t0),"s",flush=True)
        J=[(c,i,w) for c,v in pick.items() for w in [x for x in v if x in ok][:3 if not F else 5] for i in (range(min(len(g[c]),12)) if not F else range(F[c],len(g[c])))]; print("검사",len(J),flush=True); R=defaultdict(list)
        for c,i,o in p.imap_unordered(one,J,chunksize=40): R[(c,i)].append(o)
    json.dump({f"{c}{i}":[sum(v),len(v)] for (c,i),v in R.items()},open(S+("/words.json" if not F else "/words_x.json"),"w")); a=np.array([sum(v)/len(v) for v in R.values()]); print("모든 단어에서 읽힘",f"{np.mean(a==1):.1%}","전혀 안 읽힘",f"{np.mean(a==0):.1%}",round(time.time()-t0),"s")
    n=defaultdict(int); 
    for (c,i),v in R.items(): n[c]+=all(v)
    print("완벽한 표본 수별 글자",{k:sum(x>=k for x in n.values()) for k in (1,2,3,4,6)},"/",len(n)); print("하나도 없음",''.join(c for c in n if n[c]==0)[:200])
