"""문장을 써서 읽히고, 틀린 글자를 그때 쓴 표본까지 추적"""
import os
import sys,json,re,random,time,numpy as np; S=os.environ.get("SON_WORK","work"); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from collections import defaultdict,Counter; from multiprocessing import Pool; from PIL import Image; import pyarrow.parquet as pq
def ops(a,b):
    """a 의 글자마다 맞게 읽혔는지, 무엇으로 읽혔는지"""
    n,m=len(a),len(b); D=np.zeros((n+1,m+1),int); D[:,0]=range(n+1); D[0]=range(m+1)
    for i in range(1,n+1):
        for j in range(1,m+1): D[i,j]=min(D[i-1,j]+1,D[i,j-1]+1,D[i-1,j-1]+(a[i-1]!=b[j-1]))
    out=[None]*n; i,j=n,m
    while i:
        if j and D[i,j]==D[i-1,j-1]+(a[i-1]!=b[j-1]): out[i-1]=b[j-1]; i-=1;j-=1
        elif D[i,j]==D[i-1,j]+1: out[i-1]=""; i-=1
        else: j-=1
    return out
def crop(al):
    ys,xs=np.nonzero(al>.2); return Image.fromarray(np.uint8(255-255*al[max(0,ys.min()-6):ys.max()+7,max(0,xs.min()-10):xs.max()+11]))
def job(a):
    import ocr; from sonhangul.render import render_text,HandStyle; from sonhangul.ink import get_pen; from sonhangul import realhand as R; from sonhangul.penbank import load_bank
    t,sd,mess=a; g=load_bank()["glyphs"]; log=[]; orig=R.RealHand.pick
    def pick(self,c,swap=0):
        s=orig(self,c,swap); log.append((c,next((i for i,x in enumerate(g.get(c,[])) if x is s),-1))); return s
    R.RealHand.pick=pick
    try: al=render_text(t,HandStyle(size=56,seed=sd,messiness=mess,wobble=0),get_pen("gel"),width=2200).alpha
    finally: R.RealHand.pick=orig
    s=ocr.decode(ocr.logits([crop(al)])[0])[0].replace(" ",""); T=t.replace(" ",""); return [(c,i,r) for (c,i),r in zip(log,ops(T,s))]
def ref(t):
    import ocr; from sonhangul.render import render_text,HandStyle; from sonhangul.ink import get_pen
    s=ocr.decode(ocr.logits([crop(render_text(t,HandStyle(font="gaegu",size=56,seed=1,messiness=.5,wobble=0),get_pen("gel"),width=2200).alpha)])[0])[0].replace(" ",""); T=t.replace(" ",""); return "".join("1" if r==c else "0" for c,r in zip(T,ops(T,s)))
if __name__=="__main__":
    t0=time.time(); random.seed(0); from sonhangul.penbank import load_bank; load_bank(); rows=pq.read_table(S+"/hf/recordings.parquet",columns=["text"]).column(0).to_pylist()
    L=sorted({re.sub(r"\s+"," ",re.sub("[^가-힣 ]","",x)).strip() for x in rows}); L=[x for x in L if 5<=len(x)<=22]; random.shuffle(L); L=L[:int(sys.argv[1])]; print("문장",len(L),flush=True)
    with Pool(4) as p:
        good=dict(zip(L,p.map(ref,L,chunksize=20))); print("기준 글씨에서 맞게 읽힌 글자",f"{np.mean([c=='1' for v in good.values() for c in v]):.2%}",round(time.time()-t0),"s",flush=True)
        J=[(t,k,m) for t in L for k,m in ((1,1.0),(2,.3))]; R=p.map(job,J,chunksize=20)
    st=defaultdict(lambda:[0,0]); conf=Counter()
    for (t,k,m),r in zip(J,R):
        for q,(c,i,w) in zip(good[t],r):
            if q=="1": st[(c,i)][0]+=1; st[(c,i)][1]+=(w!=c); conf[(c,w)]+=(w!=c)
    json.dump([[c,i,n,b] for (c,i),(n,b) in st.items()],open(S+"/trace.json","w")); n=sum(v[0] for v in st.values()); b=sum(v[1] for v in st.values()); print(f"기준이 맞힌 글자 중 우리 글씨가 틀리게 읽힌 것 {b}/{n} = {b/n:.2%}",round(time.time()-t0),"s"); print("많이 틀리는 글자",[(c,w,k) for (c,w),k in conf.most_common(40)])
    v=sorted(st.items(),key=lambda x:-x[1][1]); print("많이 틀리는 표본",[(c,i,n,b) for (c,i),(n,b) in v[:30]]); bad=sum(b for (_,(n,b)) in v if b/n>.25); print("4번에 1번 넘게 틀리는 표본이 차지하는 오류",f"{bad/max(1,sum(b for _,(n,b) in v)):.0%}")
