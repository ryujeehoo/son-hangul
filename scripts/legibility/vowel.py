"""모음 획이 헷갈리지 않는지 자로 잰다. 판독기가 봐주는 경우도 사람 눈에는 다른 글자로 보인다."""
import os
import numpy as np
from sonhangul.jamo import decompose
from sonhangul.strokesplit import densify
NEAR=.075   # 이보다 가까우면 펜 굵기 때문에 붙어 보인다
CLEAR=.115  # 이보다 멀어야 떨어져 보인다
def runs(d,steep):
    """곧은 구간들: (획 번호, 점 번호들). steep=True 면 세로, False 면 가로"""
    for k,s in enumerate(d):
        if len(s)<2: continue
        v=np.diff(s,axis=0); m=(np.abs(v[:,1])>1.8*np.abs(v[:,0])) if steep else (np.abs(v[:,0])>1.5*np.abs(v[:,1])); m=np.r_[m,m[-1:]]
        for r in np.split(np.arange(len(s)),np.flatnonzero(np.diff(m.astype(int)))+1):
            if len(r) and m[r[0]]: yield k,r

def check(ch,strokes):
    """괜찮으면 '', 아니면 까닭"""
    C0,J,T=decompose(ch); d=[densify(s,.025) for s in strokes]; P=np.concatenate(d); lo,hi=P.min(0),P.max(0); H=hi[1]-lo[1]; W=hi[0]-lo[0]
    if not T and C0 in "ㄱㅋ" and J in "ㅡㅗ" and len(strokes)<2: return "한 획이라 숫자 2 로 보임"
    if J in "ㅣㅓㅕㅏㅑ":
        c=[(d[k][r],k,r) for k,r in runs(d,True) if np.ptp(d[k][r,1])>(.34 if T else .5)*H]
        if not c: return "세로획 없음"
        st,k,r=max(c,key=lambda t:t[0][:,0].mean()); f=np.polyfit(st[:,1],st[:,0],1); y0,y1=st[:,1].min(),st[:,1].max(); h=y1-y0
        oth=np.concatenate([np.delete(s,r,0) if i==k else s for i,s in enumerate(d)]+[np.zeros((0,2))]); m=(oth[:,1]>y0+.04*h)&(oth[:,1]<y1-(.12 if T else .04)*h); o=oth[m]; dx=np.polyval(f,o[:,1])-o[:,0]
        # 첫소리에 다른 세로획이 섞여 있으면 'ㅐ' 나 'ㅒ' 처럼 보인다
        left=o[dx>0,0].min() if (dx>0).any() else 0; xs=float(st[:,0].mean())
        if C0 in "ㄴㄷㄸㄹㅅㅆㅇㅈㅉㅊㅌㅎ":
            for kk,rr in runs(d,True):
                q=d[kk][rr]
                if not (kk==k and rr[0]==r[0]) and np.ptp(q[:,1])>.42*h and q[:,1].mean()<y1-.25*h and left+.38*(xs-left)<q[:,0].mean()<xs-.04: return "세로획이 둘"
        # 첫소리에서 모음으로 한 획에 이어 쓴 경우: 세로획 위쪽에서 만나는 것은 자연스럽다
        if J=="ㅣ" and r[0]>0:
            s=d[k][:r[0]]; keep=~(np.isclose(o[:,None],s[None]).all(-1).any(1)&(o[:,1]<y0+.42*h)); dx=dx[keep]; o=o[keep]
        L=dx[dx>0]; R=-dx[dx<0]; near=len(L)>0 and L.min()<NEAR; clear=len(L)==0 or L.min()>=CLEAR
        if J=="ㅣ" and not clear: return "세로획 왼쪽에 닿음(ㅓ 로 보임)"
        if J=="ㅣ" and len(R) and R.max()>.07: return "오른쪽 가지(ㅏ 로 보임)"
        if J in "ㅏㅑ" and not (len(R) and R.max()>.12): return "오른쪽 가지 없음"
        if J in "ㅓㅕ":
            # 곁줄기: 세로획 바로 왼쪽에 닿고, 첫소리와 구별되게 가로로 뻗음
            if not near: return "곁줄기가 세로획에 안 닿음"
        if J in "ㅏㅑ":
            q=o[dx<-.04]; ys=np.sort(q[:,1]); n=1+int((np.diff(ys)>.09).sum()) if len(ys) else 0
            if J=="ㅏ" and n>1: return "가지가 둘(ㅑ)"
            if J=="ㅑ" and n<2: return "가지가 하나(ㅏ)"
    if J in "ㅡㅗㅛㅜㅠ":
        c=[(d[k][r],k,r) for k,r in runs(d,False) if np.ptp(d[k][r,0])>.6*W]; 
        mid=lo[1]+H*(.5 if T else .8); c=[x for x in c if (lo[1]+.28*H if T else lo[1]+.4*H)<x[0][:,1].mean()<(lo[1]+.78*H if T else hi[1]+1)]
        if not c: return "가로획 없음"
        st,k,r=min(c,key=lambda t:abs(t[0][:,1].mean()-mid)); f=np.polyfit(st[:,0],st[:,1],1); x0,x1=st[:,0].min(),st[:,0].max(); w=x1-x0
        oth=np.concatenate([np.delete(s,r,0) if i==k else s for i,s in enumerate(d)]+[np.zeros((0,2))]); m=(oth[:,0]>x0+.05*w)&(oth[:,0]<x1-.05*w); o=oth[m]; dy=np.polyval(f,o[:,0])-o[:,1]; U=dy[dy>0]; D=-dy[dy<0]
        up=len(U)>0 and U.min()<NEAR; dn=len(D)>0 and D.min()<NEAR
        if J=="ㅡ" and len(U) and U.min()<.10: return "가로획 위에 닿음(ㅗ 로 보임)"
        if J=="ㅡ" and len(D) and D.min()<.10: return "가로획 아래에 닿음(ㅜ 로 보임)"
        if J in "ㅗㅛ" and not up: return "위 꼭지가 안 닿음(ㅡ 로 보임)"
        if J in "ㅜㅠ" and not dn: return "아래 꼭지가 안 닿음(ㅡ 로 보임)"
    return ""
if __name__=="__main__":
    import sys,pickle; from collections import Counter,defaultdict
    from sonhangul.penbank import load_bank
    g=load_bank()["glyphs"]; by=defaultdict(Counter)
    for c,v in g.items():
        if decompose(c):
            for s in v: by[decompose(c)[1]][check(c,s["strokes"]) or "괜찮음"]+=1
    for J in "ㅣㅏㅑㅓㅕㅡㅗㅛㅜㅠ": print("지금 쓰는 표본",J,by[J].most_common(4))
    f=pickle.load(open(os.path.join(os.environ.get("SON_WORK","work"),"scored.pkl"),"rb")); print("원본에서 통과:",{c:f"{sum(not check(c,s['strokes']) for s in f[c])}/{len(f[c])}" for c in "피림님김팀미리비니이다하고그요드을는습해" if c in f})
