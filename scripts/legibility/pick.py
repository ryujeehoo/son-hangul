"""펜 굵기·기울기를 바꿔도 읽히는 표본만 고르고, 모자란 글자는 읽히는 자모로 조합 → final.pkl"""
import os
import sys,pickle,time,json,random,numpy as np
S=os.environ.get("SON_WORK", "work"); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from multiprocessing import Pool
from verify import Reader,many,code,score
from sonhangul import penbank as B
from sonhangul.jamo import decompose,layout_of
KS=[bytes([a,c]).decode("euc-kr") for a in range(0xB0,0xC9) for c in range(0xA1,0xFF)]
TH,KEEP,LEAST=.80,16,6
def variant(st,sh,sx): return [np.c_[s[:,0]*sx-sh*s[:,1],s[:,1:]] for s in st]
def many_n(a): L,n=a; from verify import img; return np.array([img(s,n) for s in L],np.uint8)
def robust(pool,rd,items):
    """펜 굵기 3가지와 기울임·폭 2가지를 바꿔도 모두 맞게 읽히는지. 가장 낮은 확률과 전부 맞았는지."""
    Y=np.array([code(c) for c,_ in items]); lo=np.ones(len(items)); ok=np.ones(len(items),bool)
    for n,sh,sx in ((.05,0,1),(.075,0,1),(.105,0,1),(.075,.13,1),(.075,-.05,.86)):
        L=[variant(s["strokes"],sh,sx) for _,s in items]; X=np.concatenate(pool.map(many_n,[(L[i:i+400],n) for i in range(0,len(L),400)])); q,w=score(rd.read(X),Y); lo=np.minimum(lo,q); ok&=np.array([a==c for a,(c,_) in zip(w,items)])
    return lo,ok
def bb(st): p=np.concatenate(st)[:,:2]; return p.min(0),p.max(0)
def kind(c): q=decompose(c); return layout_of(q[1]),bool(q[2])
def apply(p,strokes): return [np.c_[s[:,:2]*p[:2]+p[2:],s[:,2]] for s in strokes]
if __name__=="__main__":
    t=time.time(); random.seed(0); pool=Pool(4); rdr=Reader(); cand=pickle.load(open(S+"/scored.pkl","rb")); counts=pickle.load(open(S+"/built.pkl","rb"))["counts"]
    good={}; first=[(c,s) for c,v in cand.items() for s in v if s["p"]>=.75 and s["read"]==c]; lo,ok=robust(pool,rdr,first)
    for (c,s),a,o in zip(first,lo,ok): s["p"]=float(a) if o else 0.
    print("1차",len(first),"→ 모든 조건 통과",int(ok.sum()),flush=True)
    for c,v in cand.items():
        for s in v:
            h=np.ptp(np.concatenate(s["strokes"])[:,1])
            if s["p"]>=TH and s["read"]==c and .6<h<1.45 and B._complete(c,s["strokes"]):
                s["split"]=B.split_jamo(c,s["strokes"],counts); s["pieces"]=[[s["li"],s["a"],s["e"],1/s["u"],1/s["u"],-s["x0"]/s["u"],-s["mid"]/s["u"]]]; good.setdefault(c,[]).append(s)
    print("확실한 글자",len(good),round(time.time()-t),"s",flush=True)
    # 자모 재료: (짜임, 받침유무, 역할, 자모) → 읽히는 표본의 그 부분
    parts={}; bases={}
    for c,v in good.items():
        q=decompose(c)
        for s in v[:12]:
            if not s["split"]: continue
            i,j=s["split"]; cut=[(0,i),(i,j),(j,len(s["strokes"]))]
            bases.setdefault((kind(c),q[1]),[]).append((c,s)); bases.setdefault((kind(c),None),[]).append((c,s))
            for r in range(3 if q[2] else 2): parts.setdefault((kind(c),r,q[r]),[]).append((s,cut[r]))
    todo=[c for c in dict.fromkeys(KS+list(cand)) if len(good.get(c,[]))<LEAST]; print("조합이 필요한 글자",len(todo),flush=True); made=[]
    new={}
    for th,tries in ((.90,70),(.70,260)):   # 뒤 단계는 앞에서 모자란 글자만 더 많이 시도
        made=[]; want=[c for c in todo if len(good.get(c,[]))+len(new.get(c,[]))<(LEAST if th==.90 else 3)]
        for c in want:
            q=decompose(c); k=kind(c); R=3 if q[2] else 2; bs=bases.get((k,q[1])) or bases.get((k,None)) or []
            if not bs or any(not parts.get((k,r,q[r])) for r in range(R)): continue
            for _ in range(tries):
                bc,b=random.choice(bs); bq=decompose(bc); i,j=b["split"]; cut=[(0,i),(i,j),(j,len(b["strokes"]))]; st=[];pc=[];sp=[]
                for r in range(R):
                    old=b["strokes"][cut[r][0]:cut[r][1]]
                    if bq[r]==q[r]: src,(x,y),m=b,cut[r],np.array([1,1,0,0.])
                    else:
                        src,(x,y)=random.choice(parts[(k,r,q[r])]); nw=src["strokes"][x:y]; (l,h),(nl,nh)=bb(old),bb(nw); g=np.clip((h-l)/np.maximum(nh-nl,.08),.78,1.25); m=np.r_[g,(l+h)/2-(nl+nh)/2*g]
                    st+=apply(m,src["strokes"][x:y]); u=src["u"]; pc.append([src["li"],src["a"]+x,src["a"]+y,m[0]/u,m[1]/u,m[2]-src["x0"]/u*m[0],m[3]-src["mid"]/u*m[1]]); sp.append(len(st))
                made.append((c,dict(strokes=st,pieces=pc,split=(sp[0],sp[1]),sim=0.)))

        X=np.concatenate(pool.map(many,[[s["strokes"] for _,s in made[i:i+500]] for i in range(0,len(made),500)])); pr,rd=score(rdr.read(X),np.array([code(c) for c,_ in made]))
        made=[m for m,a,w in zip(made,pr,rd) if w==m[0] and a>=th]; lo,ok=robust(pool,rdr,made); n0=0
        for (c,s),a,o in zip(made,lo,ok):
            h,w=np.ptp(np.concatenate(s["strokes"])[:,1]),np.ptp(np.concatenate(s["strokes"])[:,0])
            if o and a>=th-.15 and .7<h<1.3 and w<1.15 and B._complete(c,s["strokes"]): s["p"]=float(a); new.setdefault(c,[]).append(s); n0+=1
        print("조합 단계",th,"대상",len(want),"통과",n0,round(time.time()-t),"s",flush=True)
    final={}
    for c in dict.fromkeys(KS+list(cand)):
        v=sorted(good.get(c,[]),key=lambda s:-(s["sim"]+.6*s["p"]))[:KEEP]
        if len(v)<LEAST: v=v+sorted(new.get(c,[]),key=lambda s:-s["p"])[:LEAST-len(v)]
        if v: final[c]=v
    pickle.dump(final,open(S+"/final.pkl","wb")); miss=[c for c in KS if c not in final]
    print(round(time.time()-t),"s 최종 글자",len(final),"KS2350 중",2350-len(miss),"| 표본",sum(map(len,final.values())),"| 전부 조합",sum(c not in good for c in final),"| 3개 미만",sum(len(v)<3 for v in final.values())); print("못 만든 글자",''.join(miss)[:200])
