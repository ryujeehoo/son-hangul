"""원본 표본 전부를 판독기로 채점 → scored.pkl"""
import os
import sys,pickle,time,numpy as np
S=os.environ.get("SON_WORK", "work"); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from multiprocessing import Pool
from PIL import Image,ImageDraw
from sonhangul import penbank as B
from gen import fit
def img(strokes,nib=.075,k=100):
    p=np.concatenate([s[:,:2] for s in strokes]); lo=p.min(0)-.1; hi=p.max(0)+.1; h=max(np.ptp(p[:,1]),.55); k=k/h
    im=Image.new("L",tuple(int(v) for v in (hi-lo)*k+1),0); d=ImageDraw.Draw(im); r=nib*k*h/2
    for s in strokes:
        q=[((x-lo[0])*k,(y-lo[1])*k) for x,y in s[:,:2]]; d.line(q,fill=255,width=max(1,round(2*r)),joint="curve")
        for x,y in q: d.ellipse([x-r,y-r,x+r,y+r],fill=255)
    return fit(im)
def many(L): return np.array([img(s) for s in L],np.uint8)
class Reader:
    def __init__(s,f="reader.pkl"):
        import jax,jax.numpy as jnp,train; s.p=jax.tree.map(jnp.asarray,pickle.load(open(S+"/"+f,"rb"))); s.pred=train.pred
    def read(s,X):
        o=[[],[],[]]
        for i in range(0,len(X),512):
            x=X[i:i+512]; n=len(x); x=np.concatenate([x,np.zeros((512-n,48,48),np.uint8)]) if n<512 else x
            for a,b in zip(o,s.pred(s.p,x)): a.append(np.exp(np.asarray(b)[:n]))
        return [np.concatenate(a) for a in o]
def code(c): k=ord(c)-0xAC00; return k//588,k%588//28,k%28
def score(o,Y):
    """정답 자모의 확률(셋 중 가장 낮은 것), 읽은 글자"""
    pr=np.min([o[j][np.arange(len(Y)),Y[:,j]] for j in range(3)],0); t=[a.argmax(1) for a in o]; return pr,[chr(0xAC00+a*588+b*28+c) for a,b,c in zip(*t)]
def raw():
    b=pickle.load(open(S+"/built.pkl","rb")); cand={}
    for li,(st,seg,ds) in enumerate(zip(b["strokes"],b["segs"],b["descs"])):
        n=B._normalize(st,seg)
        if n is None: continue
        for (c,a,e),d in zip(seg,ds):
            if d is None or not B._index(c): continue
            sim=float(d@b["templates"][c])
            if sim<.72: continue
            u,f=n; parts=B._drop_period(st[a:e],u); P=np.concatenate(parts); x0=float(P[:,0].min()); mid=float(np.polyval(f,(x0+P[:,0].max())/2))
            cand.setdefault(c,[]).append(dict(sim=sim,li=li,a=a,e=a+len(parts),u=float(u),x0=x0,mid=mid,strokes=[np.c_[(s[:,0]-x0)/u,(s[:,1]-mid)/u,s[:,2]] for s in parts]))
    for c in cand: cand[c]=sorted(cand[c],key=lambda s:-s["sim"])[:120]
    return b,cand
if __name__=="__main__":
    t=time.time(); b,cand=raw(); L=[(c,s) for c,v in cand.items() for s in v]; print(len(L),"표본",round(time.time()-t),"s",flush=True)
    with Pool(4) as p: X=np.concatenate(p.map(many,[[s["strokes"] for _,s in L[i:i+500]] for i in range(0,len(L),500)]))
    np.save(S+"/cx.npy",X); R=Reader(); Y=np.array([code(c) for c,_ in L]); pr,rd=score(R.read(X),Y); print("채점",round(time.time()-t),"s")
    for (c,s),q,w in zip(L,pr,rd): s["p"]=float(q); s["read"]=w
    pickle.dump(cand,open(S+"/scored.pkl","wb")); ok=pr>.5; print(f"제대로 읽힘 {np.mean([a==c for a,(c,_) in zip(rd,L)]):.1%}, 확신 90% 이상 {np.mean(pr>.9):.1%}")
    n={c:sum(s["p"]>.9 for s in v) for c,v in cand.items()}; print("확실한 표본이 n개 이상인 글자",{k:sum(x>=k for x in n.values()) for k in (1,2,3,4,6)},"/",len(n)); print("하나도 없음",''.join(c for c in n if n[c]==0)[:150])
    from collections import Counter
    for c in "다님김팀림맙묵몫영업하늘고최윤": v=cand[c]; print(c,len(v),"확실",n[c],Counter(s["read"] for s in v if s["read"]!=c).most_common(4))
