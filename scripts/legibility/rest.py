"""끝까지 통과하지 못한 글자를 채우고 목록으로 내보내기 → readable.json"""
import os
import sys,pickle,json,random,numpy as np,pyarrow.parquet as pq
S=os.environ.get("SON_WORK", "work"); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from multiprocessing import Pool
from pick import *
if __name__=="__main__":
    random.seed(1); pool=Pool(4); rdr=Reader(); f=pickle.load(open(S+"/final.pkl","rb")); cand=pickle.load(open(S+"/scored.pkl","rb")); counts=pickle.load(open(S+"/built.pkl","rb"))["counts"]
    parts={};bases={}
    for c,v in f.items():
        q=decompose(c)
        for s in v:
            if not s["split"] or len(s["pieces"])!=1: continue
            i,j=s["split"]; cut=[(0,i),(i,j),(j,len(s["strokes"]))]; bases.setdefault((kind(c),q[1]),[]).append((c,s)); bases.setdefault(kind(c),[]).append((c,s))
            for r in range(3 if q[2] else 2): parts.setdefault((kind(c),r,q[r]),[]).append((s,cut[r])); parts.setdefault((r,q[r]),[]).append((s,cut[r]))
    miss=[c for c in dict.fromkeys(KS+list(cand)) if c not in f]; made=[]
    for c in miss:
        for s in cand.get(c,[]):
            s["split"]=B.split_jamo(c,s["strokes"],counts); s["pieces"]=[[s["li"],s["a"],s["e"],1/s["u"],1/s["u"],-s["x0"]/s["u"],-s["mid"]/s["u"]]]; made.append((c,s))
        q=decompose(c);k=kind(c);R=3 if q[2] else 2; bs=bases.get((k,q[1])) or bases.get(k); P=[parts.get((k,r,q[r])) or parts.get((r,q[r])) for r in range(R)]
        if not bs or not all(P): continue
        for _ in range(400):
            bc,b=random.choice(bs); bq=decompose(bc); i,j=b["split"]; cut=[(0,i),(i,j),(j,len(b["strokes"]))]; st=[];pc=[];sp=[]
            for r in range(R):
                old=b["strokes"][cut[r][0]:cut[r][1]]
                if bq[r]==q[r]: src,(x,y),m=b,cut[r],np.array([1,1,0,0.])
                else: src,(x,y)=random.choice(P[r]); (l,h),(nl,nh)=bb(old),bb(src["strokes"][x:y]); g=np.clip((h-l)/np.maximum(nh-nl,.08),.6,1.4); m=np.r_[g,(l+h)/2-(nl+nh)/2*g]
                st+=apply(m,src["strokes"][x:y]); o=src["pieces"][0]; pc.append([o[0],o[1]+x,o[1]+y,o[3]*m[0],o[4]*m[1],o[5]*m[0]+m[2],o[6]*m[1]+m[3]]); sp.append(len(st))
            made.append((c,dict(strokes=st,pieces=pc,split=(sp[0],sp[1]),sim=0.)))
    X=np.concatenate(pool.map(many,[[s["strokes"] for _,s in made[i:i+500]] for i in range(0,len(made),500)])); pr,rd=score(rdr.read(X),np.array([code(c) for c,_ in made])); g={}
    for (c,s),a,w in zip(made,pr,rd): g.setdefault(c,[]).append((a+(w==c),s))
    weak={}
    for c,v in g.items():
        v.sort(key=lambda t:-t[0]); top=[t for t in v if t[0]>=1.4][:4]; 
        if top: weak[c]=[s for _,s in top]
    print("추가",len(weak),''.join(weak)); print("끝내 못 읽힘",''.join(c for c in miss if c not in weak))
    rid=pq.read_table(S+"/hf/recordings.parquet",columns=["recording_id"]).column(0).to_pylist()
    def pack(s): return [list(s["split"]) if s["split"] else None]+[[rid[p[0]],p[1],p[2]]+[round(float(x),4) for x in p[3:]] for p in s["pieces"]]
    out={"about":"Korean Handwriting Strokes (Jonathan Baudanza, handwriting by Jo YW, CC BY-SA 4.0) 에서 글자마다 어느 획을 쓸지 적은 목록. 획 좌표 자체는 들어 있지 않다. 이 목록도 CC BY-SA 4.0.","format":"글자: [[초성/중성 끝 획 번호], [recording_id, 시작 획, 끝 획, 가로 배율, 세로 배율, 가로 이동, 세로 이동], ...]","glyphs":{c:[pack(s) for s in v] for c,v in sorted(f.items())},"weak":{c:[pack(s) for s in v] for c,v in sorted(weak.items())}}
    json.dump(out,open(S+"/readable.json","w",encoding="utf-8"),ensure_ascii=False,separators=(",",":")); import os; print(os.path.getsize(S+"/readable.json")/1e6,"MB"); f.update(weak); pickle.dump(f,open(S+"/final2.pkl","wb"))
