"""판독기 학습 그림 만들기: $SON_WORK/kf/*.ttf (한글 폰트들) → train.npz"""
import os
import sys,glob,random,numpy as np,time
from multiprocessing import Pool
from PIL import Image,ImageDraw,ImageFont,ImageFilter
from fontTools.ttLib import TTFont
S=os.environ.get("SON_WORK", "work"); N=48
KS=[bytes([a,c]).decode("euc-kr") for a in range(0xB0,0xC9) for c in range(0xA1,0xFF)]
HAND=("NanumPen","NanumBrush","HiMelody","Gaegu","PoorStory","EastSea","Dokdo","GamjaFlower","SingleDay","CuteFont","YeonSung","Gowun","Diphylleia","Stylish")
def fit(im):
    """글자 상자를 잘라 비율을 지켜 N x N 가운데에 놓는다(검은 바탕 흰 글자)"""
    b=im.getbbox()
    if not b: return None
    im=im.crop(b); k=(N-6)/max(im.size); im=im.resize((max(1,round(im.width*k)),max(1,round(im.height*k))),Image.BILINEAR); o=Image.new("L",(N,N),0); o.paste(im,((N-im.width)//2,(N-im.height)//2)); return np.asarray(o)
def warp(im,rng):
    w,h=im.size; a=rng.normal(0,.05); sh=rng.normal(.03,.10); sx,sy=1+rng.normal(0,.10),1+rng.normal(0,.08)
    # 격자 변형(사람 글씨처럼 획이 조금씩 휨)
    g=4; P=rng.normal(0,.022*w,(g+1,g+1,2)); mesh=[]
    def pt(i,j): x,y=j*w/g,i*h/g; X,Y=x-w/2,y-h/2; return ((X*sx+sh*Y+a*Y)+w/2+P[i,j,0],(Y*sy-a*X)+h/2+P[i,j,1])
    for i in range(g):
        for j in range(g):
            q=pt(i,j)+pt(i+1,j)+pt(i+1,j+1)+pt(i,j+1); mesh.append(((int(j*w/g),int(i*h/g),int((j+1)*w/g),int((i+1)*h/g)),q))
    return im.transform(im.size,Image.Transform.MESH,mesh,Image.BILINEAR)
def job(a):
    path,n,seed,aug=a; rng=np.random.default_rng(seed); cm=TTFont(path,lazy=True).getBestCmap(); f=ImageFont.truetype(path,80); X=[];Y=[]
    ext=[chr(0xAC00+i) for i in rng.integers(0,11172,900*n)] if aug else []
    for ch in KS*n+ext:
        if ord(ch) not in cm: continue
        im=Image.new("L",(150,150),0); b=f.getbbox(ch); ImageDraw.Draw(im).text((75-(b[0]+b[2])/2,75-(b[1]+b[3])/2),ch,font=f,fill=255,stroke_width=int(rng.integers(0,3)) if aug else 1,stroke_fill=255)
        if aug: im=warp(im,rng)
        x=fit(im)
        if x is None: continue
        X.append(x); k=ord(ch)-0xAC00; Y.append((k//588,k%588//28,k%28))
    return np.array(X,np.uint8),np.array(Y,np.int32)
if __name__=="__main__":
    t=time.time(); fs=sorted(glob.glob(S+"/kf/*.ttf")); val=[f for f in fs if "NanumPen" in f or "HiMelody" in f]; tr=[f for f in fs if f not in val]
    J=[(f,1,i*10+k,True) for i,f in enumerate(tr) for k in range(3 if any(h in f for h in HAND) else 1)]
    with Pool(4) as p: r=p.map(job,J,chunksize=1); v=p.map(job,[(f,1,0,False) for f in val])
    np.savez(S+"/train.npz",X=np.concatenate([a for a,_ in r]),Y=np.concatenate([b for _,b in r]),**{f"vX{i}":a for i,(a,_) in enumerate(v)},**{f"vY{i}":b for i,(_,b) in enumerate(v)}); print(sum(len(a) for a,_ in r),"장",[len(a) for a,_ in v],[f.split('/')[-1] for f in val],round(time.time()-t),"s")
