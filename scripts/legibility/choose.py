"""읽히는 표본 고르기(2판): 판독기 + 모음 규칙 + 같은 부류끼리만 자모 조합"""
import os
import sys,pickle,json,time,random,numpy as np,pyarrow.parquet as pq; S=os.environ.get("SON_WORK","work"); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from collections import defaultdict,Counter; from multiprocessing import Pool
from verify import Reader,many,code,score; from pick import robust,bb,kind,apply,KS; from vowel import check
from sonhangul import strokesplit as SP; from sonhangul.jamo import decompose
CLS={**{v:"없음" for v in "ㅣㅏㅑㅐㅒ"},**{v:"왼곁" for v in "ㅓㅕㅔㅖ"},**{v:"위" for v in "ㅗㅛㅘㅙㅚ"},**{v:"아래" for v in "ㅜㅠㅝㅞㅟ"},"ㅡ":"평","ㅢ":"평"}
KEEP,WANT=16,10
def chk(L): return [check(c,s)=="" and SP._complete(c,s) for c,s in L]
def geo(pool,items): return np.array(sum(pool.map(chk,[[(c,s["strokes"]) for c,s in items[i:i+300]] for i in range(0,len(items),300)]),[]),bool)
def wall(st):
    """ㅁ 의 왼쪽·오른쪽 벽이 서 있는지"""
    p=np.concatenate([SP.densify(x,.02) for x in st]); lo=p.min(0); u=(p-lo)/np.maximum(np.ptp(p,0),1e-6); b=np.minimum((u[:,1]*10).astype(int),9); return len(set(b[u[:,0]<.33]))>=7 and len(set(b[u[:,0]>.5]))>=6
def size(s): p=np.concatenate(s["strokes"]); return np.ptp(p[:,1]),np.ptp(p[:,0])
if __name__=="__main__":
    t=time.time(); random.seed(0); pool=Pool(4); rdr=Reader(); cand=pickle.load(open(S+"/scored.pkl","rb")); counts=pickle.load(open(S+"/built.pkl","rb"))["counts"]
    A=[(c,s) for c,v in cand.items() for s in v if s["p"]>=.6 and s["read"]==c and .6<size(s)[0]<1.45]; g=geo(pool,A); A=[a for a,k in zip(A,g) if k]; lo,ok=robust(pool,rdr,A); good=defaultdict(list)
    for (c,s),a,o in zip(A,lo,ok):
        if o and a>=.6: s["p"]=float(a); s["split"]=SP.split_jamo(c,s["strokes"],counts); s["pieces"]=[[s["li"],s["a"],s["e"],1/s["u"],1/s["u"],-s["x0"]/s["u"],-s["mid"]/s["u"]]]; good[c].append(s)
    print("원본 통과",sum(map(len,good.values())),"글자",len(good),round(time.time()-t),"s",flush=True)
    mode={};cn=defaultdict(Counter)
    for c,v in good.items():
        q=decompose(c)
        for s in v:
            if s["split"]: i,j=s["split"]; cn[(0,q[0],CLS[q[1]])][i]+=1; cn[(1,q[1])][j-i]+=1; cn[(2,q[2])][len(s["strokes"])-j]+=1
    mode={k:v.most_common(1)[0][0] for k,v in cn.items()}
    parts=defaultdict(list);bases=defaultdict(list)
    for c,v in good.items():
        q=decompose(c);k=(kind(c),CLS[q[1]])
        for s in sorted(v,key=lambda s:-s["p"])[:20]:
            if not s["split"]: continue
            i,j=s["split"]; cut=[(0,i),(i,j),(j,len(s["strokes"]))]; oks=[i==mode[(0,q[0],CLS[q[1]])],j-i==mode[(1,q[1])],len(s["strokes"])-j==mode[(2,q[2])]]
            if oks[0] and oks[1]: bases[(kind(c),q[1])].append((c,s)); bases[k].append((c,s))
            for r in range(3 if q[2] else 2):
                if q[r]=="ㅁ" and r!=1 and not wall(s["strokes"][cut[r][0]:cut[r][1]]): continue
                if oks[r]: parts[(k,r,q[r])].append((s,cut[r])); parts[(CLS[q[1]],r,q[r])].append((s,cut[r])); parts[(r,q[r])].append((s,cut[r]))
    # 첫소리와 모음을 이어 쓴 글자: 받침만 떼어 몸통을 재료로 쓴다
    bodies=defaultdict(list)
    for c,v in good.items():
        q=decompose(c)
        if not q[2]: continue
        for s in sorted(v,key=lambda s:-s["p"])[:25]:
            j=len(s["strokes"])-mode.get((2,q[2]),1)
            if j<1: continue
            (a,b0),(e,f0)=bb(s["strokes"][:j]),bb(s["strokes"][j:])
            if e[1]>b0[1]-.18 and s["split"] is None or (s["split"] and s["split"][1]==j): bodies[(q[0],q[1])].append((s,j))
    only=set(sys.argv[1]) if len(sys.argv)>1 else None; allc=[c for c in dict.fromkeys(KS+list(cand)) if not only or c in only]; new=defaultdict(list)
    for th,tries,want in ((.85,90,WANT),(.6,300,4)) if not only else ((.8,260,99),(.6,300,12)):
        W=[c for c in allc if len(good.get(c,[]))+len(new[c])<want]; made=[]
        for c in W:
            q=decompose(c);k=(kind(c),CLS[q[1]]);R=3 if q[2] else 2; bs=bases.get((kind(c),q[1])) or bases.get(k); P=[parts.get((k,r,q[r])) or parts.get((CLS[q[1]],r,q[r])) or parts.get((r,q[r])) for r in range(R)]
            if len(P[0] or [])<6: P[0]=(P[0] or [])+parts.get((0,q[0]),[])
            J3=parts.get((k,2,q[2])) or parts.get((2,q[2])) if q[2] else None; BD=bodies.get((q[0],q[1]))
            if BD and J3:
                for _ in range(tries//2):
                    b,j=random.choice(BD); src,(x,y)=random.choice(J3); (l,h),(nl,nh)=bb(b["strokes"][j:]),bb(src["strokes"][x:y]); f=np.clip((h-l)/np.maximum(nh-nl,.08),.85,1.2); 
                    if q[2] in "ㅁㅂㅇㄹㅍ": f=np.maximum(f,.95)
                    m=np.r_[f,(l[0]+h[0])/2-(nl[0]+nh[0])/2*f[0],l[1]-nl[1]*f[1]]; o,o2=b["pieces"][0],src["pieces"][0]
                    made.append((c,dict(strokes=list(b["strokes"][:j])+apply(m,src["strokes"][x:y]),split=None,pieces=[[o[0],o[1],o[1]+j,*o[3:]],[o2[0],o2[1]+x,o2[1]+y,o2[3]*m[0],o2[4]*m[1],o2[5]*m[0]+m[2],o2[6]*m[1]+m[3]]])))
            if not bs or not all(P): continue
            for _ in range(tries):
                bc,b=random.choice(bs); bq=decompose(bc); i,j=b["split"]; cut=[(0,i),(i,j),(j,len(b["strokes"]))]; st=[];pc=[];sp=[]
                for r in range(R):
                    old=b["strokes"][cut[r][0]:cut[r][1]]
                    if bq[r]==q[r]: src,(x,y),m=b,cut[r],np.array([1,1,0,0.])
                    else: src,(x,y)=random.choice(P[r]); (l,h),(nl,nh)=bb(old),bb(src["strokes"][x:y]); f=np.clip((h-l)/np.maximum(nh-nl,.08),.75,1.28); m=np.r_[f,(l+h)/2-(nl+nh)/2*f]
                    st+=apply(m,src["strokes"][x:y]); o=src["pieces"][0]; pc.append([o[0],o[1]+x,o[1]+y,o[3]*m[0],o[4]*m[1],o[5]*m[0]+m[2],o[6]*m[1]+m[3]]); sp.append(len(st))
                made.append((c,dict(strokes=st,pieces=pc,split=(sp[0],sp[1]))))
        X=np.concatenate(pool.map(many,[[s["strokes"] for _,s in made[i:i+500]] for i in range(0,len(made),500)])); pr,rd=score(rdr.read(X),np.array([code(c) for c,_ in made])); B=[m for m,a,w in zip(made,pr,rd) if w==m[0] and a>=th]; g=geo(pool,B); B=[b for b,k in zip(B,g) if k]; lo,ok=robust(pool,rdr,B); n=0
        seen=set()
        for (c,s),a,o in zip(B,lo,ok):
            h,w=size(s); key=(c,str(s["pieces"]))
            if key in seen: continue
            seen.add(key)
            if o and a>=th-.15 and .7<h<1.3 and w<1.15: s["p"]=float(a); new[c].append(s); n+=1
        print("조합",th,"대상",len(W),"통과",n,round(time.time()-t),"s",flush=True)
    rid=pq.read_table(S+"/hf/recordings.parquet",columns=["recording_id"]).column(0).to_pylist()
    def pack(s): return [list(s["split"]) if s["split"] else None]+[[rid[p[0]],p[1],p[2]]+[round(float(x),4) for x in p[3:]] for p in s["pieces"]]
    if only: json.dump({c:[pack(s) for s in sorted(good.get(c,[]),key=lambda s:-(s["sim"]+.5*s["p"]))[KEEP:KEEP+12]+sorted(new[c],key=lambda s:-s["p"])[:36]] for c in allc},open(S+"/extra.json","w"))
    if only: pickle.dump({c:sorted(good.get(c,[]),key=lambda s:-(s["sim"]+.5*s["p"]))[:10]+sorted(new[c],key=lambda s:-s["p"])[:8] for c in allc},open(S+"/sub.pkl","wb")); print({c:(len(good.get(c,[])),len(new[c])) for c in allc},round(time.time()-t),"s"); sys.exit()
    old=json.load(open("sonhangul/data/readable.json",encoding="utf-8")); G={}
    for c in allc:
        v=sorted(good.get(c,[]),key=lambda s:-(s["sim"]+.5*s["p"]))[:KEEP]; v+=sorted(new[c],key=lambda s:-s["p"])[:max(0,WANT-len(v))]
        if v: G[c]=[pack(s) for s in v]
    K={c:(old["glyphs"].get(c) or old["weak"].get(c))[:4] for c in KS if c not in G and (c in old["glyphs"] or c in old["weak"])}
    old["glyphs"]=dict(sorted(G.items())); old["weak"]=dict(sorted(K.items())); json.dump(old,open(S+"/stage1.json","w",encoding="utf-8"),ensure_ascii=False,separators=(",",":")); print(round(time.time()-t),"s 글자",len(G),"표시",len(K),''.join(K)[:150]); print({c:(len(good.get(c,[])),len(G.get(c,[]))) for c in "피림님김팀미리비이다하고그졌였있세쐐촐었습"})
