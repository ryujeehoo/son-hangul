"""편지 문장으로 최종 확인: python sent.py basic,neat 4"""
import os
import sys,numpy as np; S=os.environ.get("SON_WORK", "work"); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from PIL import Image
T="""귀사의 무궁한 발전을 기원합니다|지난달 행사에 와 주셔서 감사했습니다|말씀해 주신 의견 꼼꼼히 읽었습니다|그동안 애써 주신 덕분에 프로젝트를|무사히 마칠 수 있었습니다|처음 뵈었을 때의 밝은 미소가 떠올라|짧게나마 고마운 마음을 적어 봅니다|환절기 감기 조심하시고 따뜻하게|지내시길 바라겠습니다|결혼을 진심으로 축하드립니다|두 분의 새 출발을 응원하겠습니다|승진 축하드려요 부장님|고객지원팀 정하윤 드림|인사팀 신입사원 여러분께|오래도록 찾아 주신 단골 손님께|커피 한 잔의 여유가 늘 함께하기를|아이가 건강하게 자라길 바랍니다|퇴근길 조심히 들어가세요|생일 축하해요 행복한 하루 보내요|빠른 쾌유를 빕니다 힘내세요|조경훈 이사님 그리고 황보람 대리님|서울특별시 강남구 테헤란로|궁금한 점은 언제든 연락 주십시오|소중한 인연 오래 이어 가겠습니다""".split("|")
def err(a,b):
    a=a.replace(" ","");b=b.replace(" ","").replace(".","").replace(",",""); d=np.arange(len(b)+1)
    for i,x in enumerate(a,1):
        p=d.copy(); d[0]=i
        for j,y in enumerate(b,1): d[j]=min(p[j]+1,d[j-1]+1,p[j-1]+(x!=y))
    return int(d[-1])
def job(a):
    import ocr; from sonhangul.render import render_text,HandStyle; from sonhangul.versions import apply_style; from sonhangul.ink import get_pen
    st,sd,t=a; h,p=apply_style(st,HandStyle(size=56,seed=sd,messiness=1.0,wobble=1.0),get_pen("gel")); al=render_text(t,h,p,width=1700).alpha; ys,xs=np.nonzero(al>.2); im=Image.fromarray(np.uint8(255-255*al[ys.min()-6:ys.max()+7,xs.min()-10:xs.max()+11])); s,_=ocr.decode(ocr.logits([im])[0]); return st,t,s,err(t,s)
if __name__=="__main__":
    from sonhangul.penbank import load_bank; load_bank()
    from multiprocessing import Pool; from collections import Counter
    st=sys.argv[1].split(","); n=int(sys.argv[2]); J=[(a,b,c) for a in st for b in range(n) for c in T]
    with Pool(4) as p: R=p.map(job,J,chunksize=6)
    for a in st:
        r=[x for x in R if x[0]==a]; tot=sum(len(t.replace(" ","")) for _,t,_,_ in r); e=sum(x[3] for x in r); print(f"{a:9s} 잘못 읽힌 글자 {e}/{tot} = {e/tot:.2%} | 완벽히 읽힌 줄 {np.mean([x[3]==0 for x in r]):.0%}",[(t,s) for _,t,s,q in r if q][:4])
