"""외부 판독기(PP-OCRv5 korean, ONNX) 부르기: $SON_WORK/ocr/{rec.onnx,dict.txt}"""
import os
import numpy as np, onnxruntime as ort
from PIL import Image
D=os.environ.get("SON_WORK", "work") + "/ocr/"
CH=["<b>"]+open(D+"dict.txt",encoding="utf-8").read().split("\n")
while CH[-1]=="" : CH.pop()
CH.append(" ")
o=ort.SessionOptions(); o.intra_op_num_threads=1; SES=ort.InferenceSession(D+"rec.onnx",o); INP=SES.get_inputs()[0].name
def logits(imgs):
    """흰 바탕 L 이미지 목록(같은 크기) → (N,T,C) 확률"""
    x=[]
    for im in imgs:
        w=max(48,int(im.width*48/im.height)); a=np.asarray(im.convert("RGB").resize((w,48),Image.BILINEAR),np.float32)/255; x.append(((a-.5)/.5).transpose(2,0,1)[::-1])
    W=max(max(a.shape[2] for a in x),96); b=np.ones((len(x),3,48,W),np.float32)
    for i,a in enumerate(x): b[i,:,:,:a.shape[2]]=a
    return SES.run(None,{INP:b})[0]
def decode(p):
    k=p.argmax(-1); s="";q=[];prev=0
    for t,c in enumerate(k):
        if c and c!=prev and c<len(CH): s+=CH[c]; q.append(p[t,c])
        prev=c
    return s,(float(np.mean(q)) if q else 0.)
