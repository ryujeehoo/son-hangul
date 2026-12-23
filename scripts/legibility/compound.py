"""모음이 두 부분인 글자(ㅘㅙㅚㅟㅢ) 만들기: '조' 를 통째로 왼쪽에 두고 ㅏ 를 붙여 '좌' 를 쓴다.
모음이 하나여도 받침이 있으면 '꼬' 에 ㅁ 을 붙여 '꼼' 을 쓴다 → extra.json

자모로 나눠 조합하면 ㅗ 의 꼭지가 첫소리 쪽으로 넘어가 '즈+ㅏ' 처럼 되기 쉬웠다. 뒤는 refill.py 와 같다.
"""
import os
import sys,json,time,random,pickle,numpy as np
S=os.environ.get("SON_WORK","work"); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from collections import defaultdict; from multiprocessing import Pool
from verify import Reader,many,code,score; from pick import robust,bb,apply
from vowel import check
from sonhangul.jamo import decompose; from sonhangul.penbank import load_bank
HV={"ㅘ":("ㅗ","ㅏ"),"ㅙ":("ㅗ","ㅐ"),"ㅚ":("ㅗ","ㅣ"),"ㅟ":("ㅜ","ㅣ"),"ㅢ":("ㅡ","ㅣ"),**{h:(h,"") for h in "ㅗㅛㅜㅠㅡ"}}
CHO="ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"; JUNG="ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
def syl(c,v): return chr(0xAC00+(CHO.index(c)*21+JUNG.index(v))*28)
def cut(entry,strokes,x,y):
    """표본의 x..y 번째 획을 (획, 조각 목록)으로. 조각은 원본 녹음의 획 번호와 배율·위치"""
    out=[];at=0
    for rid,a,b,kx,ky,dx,dy in entry[1:]:
        lo,hi=max(x,at),min(y,at+b-a)
        if lo<hi: out.append([rid,a+lo-at,a+hi-at,kx,ky,dx,dy])
        at+=b-a
    return strokes[x:y],out,at
def place(part,box,rng,stretch=1.35):
    """부분을 box(x0,y0,x1,y1) 안에 넣는다. 가로세로 비율은 stretch 배까지만 바꾼다"""
    st,pc=part; lo,hi=bb(st); w,h=np.maximum(hi-lo,.04); fx,fy=(box[2]-box[0])/w,(box[3]-box[1])/h
    if w<.12: fx=fy**.5
    f=np.clip([fx,fy],min(fx,fy),min(fx,fy)*stretch); c=np.array([(box[0]+box[2])/2,(box[1]+box[3])/2])+rng.normal(0,.012,2); m=np.r_[f,c-(lo+hi)/2*f]
    return apply(m,st),[[r,a,b,kx*m[0],ky*m[1],dx*m[0]+m[2],dy*m[1]+m[3]] for r,a,b,kx,ky,dx,dy in pc]
if __name__=="__main__":
    t=time.time(); rng=np.random.default_rng(0); L=json.load(open("sonhangul/data/readable.json",encoding="utf-8")); g=load_bank()["glyphs"]; pool=Pool(4)
    todo=[c for c in (sys.argv[1] if len(sys.argv)>1 else L["weak"]) if decompose(c)[1] in HV and (decompose(c)[1]!=HV[decompose(c)[1]][0] or decompose(c)[2])]
    V=defaultdict(list); F=defaultdict(list)
    for c,v in L["glyphs"].items():
        q=decompose(c)
        if len(g[c])!=len(v): continue
        for e,s in zip(v,g[c]):
            if not s["split"]: continue
            i,j=s["split"]; n=len(s["strokes"])
            if q[1] in "ㅏㅐㅣ" and not q[2] and q[0] in "ㅇㅅㅈㅎㄱㅂ" and check(c,s["strokes"])=="" and j-i=={"ㅏ":2,"ㅐ":3,"ㅣ":1}[q[1]]: V[q[1]].append(cut(e,s["strokes"],i,j)[:2])
            if q[2] and n>j: F[q[2]].append(cut(e,s["strokes"],j,n)[:2])
    print("재료",{k:len(v) for k,v in V.items()},"받침",len(F),flush=True); made=[]
    for c in todo:
        q=decompose(c); h,v=HV[q[1]]; b=syl(q[0],h); B=[cut(e,s["strokes"],0,len(s["strokes"]))[:2] for e,s in zip(L["glyphs"].get(b,[]),g.get(b,[])) if check(b,s["strokes"])==""]
        if not B or (q[2] and not F[q[2]]): print("재료 없음",c,b); continue
        for _ in range(220):
            r=lambda a,s=.02: a+rng.normal(0,s)
            w=.66 if v=="ㅣ" else .6; boxes=[(0,r(-.42),r(w),r(.12 if q[2] else .36)),(r(w+.1),-.5,r(w+.14 if v=="ㅣ" else w+.38),r(.16 if q[2] else .5))]; parts=[B[rng.integers(len(B))]]+([V[v][rng.integers(len(V[v]))]] if v else [])
            if not v: parts,boxes=parts[:1],[(0,-.5,r(.86,.04),r(.14))]
            if q[2]: parts.append(F[q[2]][rng.integers(len(F[q[2]]))]); boxes.append((r(.2),r(.2),r(.78),.52))
            st=[];pc=[]
            for p,x in zip(parts,boxes): a,o=place(p,x,rng); st+=a; pc+=o
            x0=min(s[:,0].min() for s in st); st=[np.c_[s[:,0]-x0,s[:,1:]] for s in st]
            for o in pc: o[5]-=x0
            made.append((c,dict(strokes=st,pieces=pc)))
    X=np.concatenate(pool.map(many,[[s["strokes"] for _,s in made[i:i+500]] for i in range(0,len(made),500)])); rdr=Reader(); pr,rd=score(rdr.read(X),np.array([code(c) for c,_ in made]))
    from collections import Counter
    see=defaultdict(Counter)
    for (c,_),w in zip(made,rd): see[c][w]+=1
    P=[m for m,a,w in zip(made,pr,rd) if w==m[0] and a>=.7]; lo,ok=robust(pool,rdr,P); new=defaultdict(list)
    for (c,s),a,o in zip(P,lo,ok):
        if o and a>=.55: s["p"]=float(a); new[c].append(s)
    out={};view={}
    for c in todo:
        n=[];src=Counter()
        for s in sorted(new[c],key=lambda s:-s["p"]):   # 같은 몸통만 되풀이되지 않게
            k=str(s["pieces"][0][:3])
            if src[k]<4 and len(n)<24: src[k]+=1; n.append(s)
        out[c]=[[None]+[p[:3]+[round(float(x),4) for x in p[3:]] for p in s["pieces"]] for s in n]; view[c]=[dict(strokes=s["strokes"],split=None) for s in n]
    json.dump(out,open(S+"/extra.json","w")); pickle.dump(view,open(S+"/sub.pkl","wb")); print(round(time.time()-t),"s",{c:(len(out[c]),see[c].most_common(2)) for c in todo})
