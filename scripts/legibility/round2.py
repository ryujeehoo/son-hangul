"""단어 시험에 떨어진 표본을 빼고 새 후보로 채우기 → readable2.json"""
import os
import sys,json,pickle,random,time,re,numpy as np; S=os.environ.get("SON_WORK", "work"); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from collections import Counter,defaultdict; from multiprocessing import Pool
import words; from words import read,base; import pyarrow.parquet as pq
from sonhangul.jamo import decompose; from sonhangul import strokesplit as SP; from sonhangul.penbank import CHOICES,load_bank
def tryit(a):
    c,k,st,w=a; from sonhangul.penbank import load_bank as lb; g=lb()["glyphs"]; old=g.get(c); g[c]=[{"strokes":st,"split":None}]
    try: s=read(w,"real",(c,0))
    finally:
        if old is None: del g[c]
        else: g[c]=old
    return c,k,(len(s)==len(w) and all(s[i]==c for i,x in enumerate(w) if x==c)) or (len(s)!=len(w) and s.count(c)>=w.count(c))
if __name__=="__main__":
    from pick import kind,bb,apply,Reader,many,score,code
    t0=time.time(); random.seed(2); L=json.load(open(CHOICES,encoding="utf-8")); g=load_bank()["glyphs"]; W1=json.load(open(S+"/words.json")); ok=defaultdict(list); bad=defaultdict(list)
    for k,(a,b) in W1.items(): (ok if a==b else bad)[k[0]].append((int(k[1:]),a/b))
    tested=set(ok)|set(bad); allc={**L["glyphs"],**L["weak"]}; need=[c for c in tested if len(ok[c])<4]; print("더 찾을 글자",len(need),flush=True)
    final=pickle.load(open(S+"/final2.pkl","rb")); cand=pickle.load(open(S+"/scored.pkl","rb")); counts=pickle.load(open(S+"/built.pkl","rb"))["counts"]; parts={};bases={}
    for c,v in final.items():
        q=decompose(c); good={i for i,_ in ok[c]} if c in tested else set(range(16))
        for i0,s in enumerate(v):
            if not s["split"] or len(s["pieces"])!=1 or i0 not in good: continue
            i,j=s["split"]; cut=[(0,i),(i,j),(j,len(s["strokes"]))]; bases.setdefault((kind(c),q[1]),[]).append((c,s)); bases.setdefault(kind(c),[]).append((c,s))
            for r in range(3 if q[2] else 2): parts.setdefault((kind(c),r,q[r]),[]).append((s,cut[r])); parts.setdefault((r,q[r]),[]).append((s,cut[r]))
    made=[]
    for c in need:
        for s in cand.get(c,[])[:120]:
            h=np.ptp(np.concatenate(s["strokes"])[:,1])
            if s["read"]==c and s["p"]>.3 and .55<h<1.45 and SP._complete(c,s["strokes"]): s["split"]=SP.split_jamo(c,s["strokes"],counts); s["pieces"]=[[s["li"],s["a"],s["e"],1/s["u"],1/s["u"],-s["x0"]/s["u"],-s["mid"]/s["u"]]]; made.append((c,s))
        q=decompose(c);k=kind(c);R=3 if q[2] else 2; bs=bases.get((k,q[1])) or bases.get(k); P=[parts.get((k,r,q[r])) or parts.get((r,q[r])) for r in range(R)]
        if not bs or not all(P): continue
        for _ in range(420):
            bc,b=random.choice(bs); bq=decompose(bc); i,j=b["split"]; cut=[(0,i),(i,j),(j,len(b["strokes"]))]; st=[];pc=[];sp=[]
            for r in range(R):
                old=b["strokes"][cut[r][0]:cut[r][1]]
                if bq[r]==q[r]: src,(x,y),m=b,cut[r],np.array([1,1,0,0.])
                else: src,(x,y)=random.choice(P[r]); (l,h),(nl,nh)=bb(old),bb(src["strokes"][x:y]); gg=np.clip((h-l)/np.maximum(nh-nl,.08),.7,1.3); m=np.r_[gg,(l+h)/2-(nl+nh)/2*gg]
                st+=apply(m,src["strokes"][x:y]); o=src["pieces"][0]; pc.append([o[0],o[1]+x,o[1]+y,o[3]*m[0],o[4]*m[1],o[5]*m[0]+m[2],o[6]*m[1]+m[3]]); sp.append(len(st))
            made.append((c,dict(strokes=st,pieces=pc,split=(sp[0],sp[1]))))
    pool=Pool(4); X=np.concatenate(pool.map(many,[[s["strokes"] for _,s in made[i:i+500]] for i in range(0,len(made),500)])); pr,rd=score(Reader().read(X),np.array([code(c) for c,_ in made])); by=defaultdict(list)
    for (c,s),a,w in zip(made,pr,rd):
        if w==c and a>.5: by[c].append((a+.15*(len(s["pieces"])==1),s))
    for c in by: by[c]=[s for _,s in sorted(by[c],key=lambda t:-t[0])[:44]]
    print("후보",sum(map(len,by.values())),round(time.time()-t0),"s",flush=True)
    tx=pq.read_table(S+"/hf/recordings.parquet",columns=["text"]).column(0).to_pylist(); W=Counter(w for t in tx for w in re.sub("[^가-힣 ]"," ",t).split() if 2<=len(w)<=5); ws=defaultdict(list)
    for w,_ in W.most_common():
        for c in set(w):
            if c in by and len(ws[c])<7: ws[c].append(w)
    good={w for w,o in pool.imap_unordered(base,sorted({w for v in ws.values() for w in v}),chunksize=10) if o}
    J=[(c,k,[np.asarray(q,np.float32) for q in s["strokes"]],w) for c,v in by.items() for k,s in enumerate(v) for w in [x for x in ws[c] if x in good][:3]]; print("검사",len(J),flush=True); R=defaultdict(list)
    for c,k,o in pool.imap_unordered(tryit,J,chunksize=20): R[(c,k)].append(o)
    rid=pq.read_table(S+"/hf/recordings.parquet",columns=["recording_id"]).column(0).to_pylist()
    def pack(s): return [list(s["split"]) if s["split"] else None]+[[rid[p[0]],p[1],p[2]]+[round(float(x),4) for x in p[3:]] for p in s["pieces"]]
    G={};K={}
    for c,v in allc.items():
        if c not in tested: (K if c in L["weak"] else G)[c]=v; continue     # 단어로 시험하지 못한 글자는 그대로
        keep=[v[i] for i,_ in sorted(ok[c])]+[v[i] for i in range(12,len(v))]*(len(ok[c])>=6)
        extra=[pack(by[c][k]) for k in range(len(by.get(c,[]))) if R.get((c,k)) and all(R[(c,k)])]
        keep+=[e for e in extra if e not in keep][:max(0,6-len(keep))]
        if keep: G[c]=keep
        else:  # 완벽한 것이 없으면 가장 잘 읽히는 것을 쓰고 표시한다
            pool2=[(r,v[i]) for i,r in bad[c]]+[(np.mean(R[(c,k)]),pack(by[c][k])) for k in range(len(by.get(c,[]))) if R.get((c,k))]; K[c]=[s for _,s in sorted(pool2,key=lambda t:-t[0])[:3]]
    L["glyphs"]=dict(sorted(G.items())); L["weak"]=dict(sorted(K.items())); json.dump(L,open(S+"/readable2.json","w",encoding="utf-8"),ensure_ascii=False,separators=(",",":"))
    print(round(time.time()-t0),"s 확인된 글자",len(G),"표시할 글자",len(K),''.join(K)); print("3개 미만",''.join(c for c,v in G.items() if len(v)<3)[:120]); print({c:len(G.get(c,[])) for c in "그챙저졸껏김팀님림맙몫죄"})
