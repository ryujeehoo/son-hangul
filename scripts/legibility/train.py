"""초성·중성·종성을 맞히는 작은 CNN 학습(JAX, CPU): python train.py 7 → reader.pkl"""
import os
import sys,time,numpy as np,jax,jax.numpy as jnp,pickle
S=os.environ.get("SON_WORK", "work"); d=np.load(S+"/train.npz"); X,Y=d["X"],d["Y"]; key=jax.random.PRNGKey(0)
def init(key):
    p={}; ch=[1,32,64,96,128]
    for i in range(4): key,k=jax.random.split(key); p[f"c{i}"]=(jax.random.normal(k,(3,3,ch[i],ch[i+1]))*np.sqrt(2/(9*ch[i])),jnp.zeros(ch[i+1]))
    key,k=jax.random.split(key); p["d"]=(jax.random.normal(k,(128*9,384))*np.sqrt(2/1152),jnp.zeros(384))
    for n,o in (("cho",19),("jung",21),("jong",28)): key,k=jax.random.split(key); p[n]=(jax.random.normal(k,(384,o))*.03,jnp.zeros(o))
    return p
def net(p,x,drop=None):
    x=x[...,None].astype(jnp.float32)/255.
    for i in range(4):
        w,b=p[f"c{i}"]; x=jax.nn.relu(jax.lax.conv_general_dilated(x,w,(1,1) if i else (2,2),"SAME",dimension_numbers=("NHWC","HWIO","NHWC"))+b)
        if i: x=jax.lax.reduce_window(x,-jnp.inf,jax.lax.max,(1,2,2,1),(1,2,2,1),"SAME")
    x=x.reshape(x.shape[0],-1); x=jax.nn.relu(x@p["d"][0]+p["d"][1])
    if drop is not None: x=x*jax.random.bernoulli(drop,.7,x.shape)/.7
    return [x@p[n][0]+p[n][1] for n in ("cho","jung","jong")]
def loss(p,x,y,k): return sum(-jnp.take_along_axis(jax.nn.log_softmax(o),y[:,i:i+1],1).mean() for i,o in enumerate(net(p,x,k)))
@jax.jit
def step(p,m,v,t,x,y,k,lr):
    l,g=jax.value_and_grad(loss)(p,x,y,k); m=jax.tree.map(lambda a,b:.9*a+.1*b,m,g); v=jax.tree.map(lambda a,b:.999*a+.001*b*b,v,g)
    p=jax.tree.map(lambda q,a,b:q-lr*(a/(1-.9**t))/(jnp.sqrt(b/(1-.999**t))+1e-8),p,m,v); return p,m,v,l
pred=jax.jit(lambda p,x:[jax.nn.log_softmax(o) for o in net(p,x)])
def acc(p,X,Y):
    ok=[]
    for i in range(0,len(X),500): o=pred(p,X[i:i+500]); ok.append(np.all([np.asarray(a).argmax(1)==Y[i:i+500,j] for j,a in enumerate(o)],0))
    return np.concatenate(ok).mean()
if __name__=="__main__":
    p=jax.tree.map(jnp.asarray,pickle.load(open(S+"/reader.pkl","rb"))); m=jax.tree.map(jnp.zeros_like,p); v=m; B=256; E=int(sys.argv[1]); n=len(X)//B*E; t=0; t0=time.time(); rng=np.random.default_rng(0); print(len(X),n,"steps",flush=True)
    for e in range(E):
        for idx in np.array_split(rng.permutation(len(X))[:len(X)//B*B],len(X)//B):
            t+=1; key,k=jax.random.split(key); p,m,v,l=step(p,m,v,t,X[idx],Y[idx],k,1.1e-3*0.5*(1+np.cos(np.pi*t/n))+1e-5)
        print(e,float(l),"안 배운 폰트",[f"{acc(p,d[f'vX{i}'],d[f'vY{i}']):.1%}" for i in range(2)],round(time.time()-t0),"s",flush=True); pickle.dump(jax.tree.map(np.asarray,p),open(S+"/reader.pkl","wb"))
