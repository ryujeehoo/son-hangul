"""표본이 모자란 글자 채우기: list → (choose.py 글자들 또는 compound.py) → add → (은행 지우고 words.py x) → keep

keep all 은 시험할 단어가 없던 글자도 받아들인다. compound.py 결과처럼 눈으로 확인했을 때만 쓴다.
"""
import os
import sys,json
S=os.environ.get("SON_WORK","work"); P="sonhangul/data/readable.json"
def load(p): return json.load(open(p,encoding="utf-8"))
def save(d,p): json.dump(d,open(p,"w",encoding="utf-8"),ensure_ascii=False,separators=(",",":"))
def short():
    L=load(P); print("".join([c for c,v in L["glyphs"].items() if len(v)<4]+list(L["weak"])))
def add():
    """새 후보를 잠시 목록 뒤에 붙인다. add 뒤에 글자를 적으면 그 글자는 덧붙이지 않고 통째로 바꾼다"""
    fresh=sys.argv[2] if len(sys.argv)>2 else ""
    L=load(P); save(L,S+"/pruned.json"); F={}
    for c,v in load(S+"/extra.json").items():
        cur=[] if c in L["weak"] or c in fresh else L["glyphs"].get(c,[])
        if not v or len(cur)>=6: continue
        F[c]=len(cur); L["weak"].pop(c,None); L["glyphs"][c]=cur+v
    save(F,S+"/extra_from.json"); save(L,P); print("시험할 글자",len(F))
def keep():
    """단어 속에서 늘 바르게 읽힌 후보만 남긴다. 시험할 단어가 없던 글자는 원래대로 둔다"""
    L=load(S+"/pruned.json"); T=load(P); W={(k[0],int(k[1:])):v for k,v in load(S+"/words_x.json").items()}
    for c,n in load(S+"/extra_from.json").items():
        v=T["glyphs"][c]; r=[(W[(c,i)][0]/W[(c,i)][1],W[(c,i)][1],-i) for i in range(n,len(v)) if (c,i) in W]; ok=[v[-i] for q,m,i in r if q==1 and m>=2]
        if not r and "all" in sys.argv: ok=v[n:]
        if ok:
            cur=v[:n]; L["weak"].pop(c,None); L["glyphs"][c]=cur+ok[:max(0,10-len(cur))]
        elif c in L["weak"]:
            best=[v[-i] for q,m,i in sorted(r,reverse=True)[:10] if q>=.5]
            if "all" in sys.argv: best=(best+[x for x in v[n:] if x not in best])[:12]   # 눈으로는 읽히는 것. 자동 검수가 문장마다 골라 쓴다
            if best: L["weak"][c]=best
    for k in ("glyphs","weak"): L[k]=dict(sorted(L[k].items()))
    save(L,P); print("확인됨",len(L["glyphs"]),"표시",len(L["weak"]))
{"list":short,"add":add,"keep":keep}[sys.argv[1]]()
