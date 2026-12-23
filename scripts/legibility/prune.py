"""단어·문장에서 잘못 읽힌 표본 빼기. 단어 결과도 함께 보려면 인자 w"""
import os
import json,sys,numpy as np; from collections import defaultdict
S=os.environ.get("SON_WORK","work"); P="sonhangul/data/readable.json"; L=json.load(open(P,encoding="utf-8")); st=defaultdict(lambda:[0,0])
for c,i,n,b in json.load(open(S+"/trace.json")): st[(c,i)][0]+=n; st[(c,i)][1]+=b
W={(k[0],int(k[1:])):v for k,v in json.load(open(S+"/words.json")).items()} if len(sys.argv)>1 else {}
drop=0;few=[];weak=[]
for c in list(L["glyphs"]):
    v=L["glyphs"][c]; r=[]
    for i in range(len(v)):
        n,b=st[(c,i)]; a,m=W.get((c,i),(0,0)); tot=n+m; bad=b+(m-a); r.append((bad/tot if tot else .5*0, bad, i))   # 시험 못 한 표본은 판단하지 않는다
    ok=[i for q,b,i in r if q<=.08]
    if len(ok)<3:
        s=sorted(r)[:3]; few.append((c,[round(q,2) for q,_,_ in s])); ok=sorted(i for q,_,i in s if q<=.34)
        if not ok: weak.append(c); L["weak"][c]=[v[i] for _,_,i in s]; del L["glyphs"][c]; continue
    drop+=len(v)-len(ok); L["glyphs"][c]=[v[i] for i in sorted(ok)]
L["weak"]=dict(sorted(L["weak"].items())); json.dump(L,open(P,"w",encoding="utf-8"),ensure_ascii=False,separators=(",",":"))
print("뺀 표본",drop,"남은 표본",sum(map(len,L["glyphs"].values())),"표시로 옮김",''.join(weak),"| 표시 전체",len(L["weak"]),"| 3개 미만",sum(len(v)<3 for v in L["glyphs"].values())); print(few[:30])
