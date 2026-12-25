"""NumPy replica of Phonon's language model, to read its attention."""
import json, struct, math, sys, time
import numpy as np

# ---- rand 0.9 StdRng (ChaCha12) + rand_distr 0.5 StandardNormal
M64=(1<<64)-1
def seed_words(state):
    out=[]
    for _ in range(8):
        state=(state*6364136223846793005+11634580027462260723)&M64
        x=(((state>>18)^state)>>27)&0xffffffff; r=state>>59
        out.append(((x>>r)|(x<<((32-r)&31)))&0xffffffff)
    return out
def chacha12(seed, n):
    """n 64-byte blocks as u64 pairs"""
    key=np.array(seed_words(seed),np.uint32)
    s=np.zeros((16,n),np.uint32)
    s[:4]=np.array([0x61707865,0x3320646e,0x79622d32,0x6b206574],np.uint32)[:,None]
    s[4:12]=key[:,None]; s[12]=np.arange(n)
    x=s.copy()
    def rot(v,k): return (v<<np.uint32(k))|(v>>np.uint32(32-k))
    def q(a,b,c,d):
        x[a]+=x[b]; x[d]=rot(x[d]^x[a],16); x[c]+=x[d]; x[b]=rot(x[b]^x[c],12)
        x[a]+=x[b]; x[d]=rot(x[d]^x[a],8); x[c]+=x[d]; x[b]=rot(x[b]^x[c],7)
    for _ in range(6):
        q(0,4,8,12);q(1,5,9,13);q(2,6,10,14);q(3,7,11,15);q(0,5,10,15);q(1,6,11,12);q(2,7,8,13);q(3,4,9,14)
    x+=s
    w=x.T.reshape(-1).astype(np.uint64)
    return w[0::2]|(w[1::2]<<np.uint64(32))
R=3.654152885361008796; V=0.00492867323399
def tables():
    f=lambda x: math.exp(-x*x/2); inv=lambda y: math.sqrt(-2*math.log(y))
    x=[V/f(R),R]
    for i in range(2,256): x.append(inv(V/x[-1]+f(x[-1])))
    x.append(0.0)
    return x,[f(v) for v in x]
X,F=tables()
class Normal:
    def __init__(s,seed,temp): s.std=np.float32(math.sqrt(np.float32(temp))); s.seed=seed; s.n=256; s.b=[int(v) for v in chacha12(seed,s.n)]; s.i=0
    def u64(s):
        if s.i==len(s.b): s.n*=2; s.b=[int(v) for v in chacha12(s.seed,s.n)]
        v=s.b[s.i]; s.i+=1; return v
    def open01(s): return ((s.u64()>>12)*2.0**-52+1.0)-(1.0-2.0**-53)
    def one(s):
        while True:
            b=s.u64(); i=b&0xff; u=((b>>12)*2.0**-52+1.0)*2-3.0; x=u*X[i]
            if abs(x)<X[i+1]: return x
            if i==0:
                while True:
                    a=math.log(s.open01())/R; y=math.log(s.open01())
                    if -2*y>=a*a: return a-R if u<0 else R-a
            if F[i+1]+(F[i]-F[i+1])*((s.u64()>>11)*2.0**-53)<math.exp(-x*x/2): return x
    def frame(s): return np.array([s.one() for _ in range(32)],np.float32)*s.std

# ---- weights
def safetensors(fn):
    f=open(fn,"rb"); n=struct.unpack("<Q",f.read(8))[0]; h=json.loads(f.read(n)); h.pop("__metadata__",None); raw=f.read(); out={}
    for k,v in h.items():
        a,b=v["data_offsets"]; buf=raw[a:b]
        if v["dtype"]=="F32": x=np.frombuffer(buf,"<f4")
        elif v["dtype"]=="BF16": x=(np.frombuffer(buf,"<u2").astype(np.uint32)<<16).view(np.float32)
        elif v["dtype"]=="F16": x=np.frombuffer(buf,"<f2").astype(np.float32)
        out[k]=x.reshape(v["shape"])
    return out
def gguf(fn):
    d=memoryview(open(fn,"rb").read()); p=0
    def rd(fmt):
        nonlocal p
        v=struct.unpack_from("<"+fmt,d,p); p+=struct.calcsize("<"+fmt); return v[0]
    def st():
        nonlocal p
        n=rd("Q"); s=bytes(d[p:p+n]).decode(); p+=n; return s
    assert rd("I")==0x46554747; ver=rd("I"); nt=rd("Q"); nk=rd("Q"); T="BbHhIif?"
    def val(t):
        if t<8: return rd(T[t])
        if t==8: return st()
        if t==9:
            et=rd("I"); n=rd("Q"); return [val(et) for _ in range(n)]
        return rd({10:"Q",11:"q",12:"d"}[t])
    kv={}
    for _ in range(nk):
        k=st(); kv[k]=val(rd("I"))
    infos=[]
    for _ in range(nt):
        n=st(); nd=rd("I"); dims=[rd("Q") for _ in range(nd)]; ty=rd("I"); off=rd("Q"); infos.append((n,dims[::-1],ty,off))
    al=kv.get("general.alignment",32); base=(p+al-1)//al*al; out={}; types={}
    for n,dims,ty,off in infos:
        c=int(np.prod(dims)); o=base+off; types[n]=ty
        if ty==0: x=np.frombuffer(d,"<f4",c,o)
        elif ty==1: x=np.frombuffer(d,"<f2",c,o).astype(np.float32)
        elif ty==30: x=(np.frombuffer(d,"<u2",c,o).astype(np.uint32)<<16).view(np.float32)
        elif ty==8:
            b=np.frombuffer(d,np.dtype([("s","<f2"),("q","i1",32)]),c//32,o); x=(b["q"].astype(np.float32)*b["s"].astype(np.float32)[:,None]).reshape(-1)
        else: raise ValueError((n,ty))
        out[n]=x.reshape(dims)
    return out,kv,types

class Tok:
    def __init__(s,fn):
        v=json.load(open(fn))["model"]["vocab"]; s.v={w:(i,p) for i,(w,p) in enumerate(v)}; s.m=max(map(len,s.v)); s.unk=min(p for _,p in v)-10
    def word(s,w):
        """[(piece, id)] of one word with its leading ▁"""
        n=len(w); best=[(0.0,0,None)]+[(-1e9,0,None)]*n
        for e in range(1,n+1):
            for b in range(max(0,e-s.m),e):
                t=s.v.get(w[b:e])
                if t and best[b][0]+t[1]>best[e][0]: best[e]=(best[b][0]+t[1],b,t[0])
            if best[e][2] is None: best[e]=(best[e-1][0]+s.unk,e-1,0)
        out=[]; e=n
        while e: out.append((w[best[e][1]:e],best[e][2])); e=best[e][1]
        return out[::-1]
    def __call__(s,text): return [s.word("▁"+w) for w in text.split()]

def gelu(x):
    from scipy.special import erf
    return 0.5*x*(1+erf(x*np.float32(0.70710678)))
def silu(x): return x/(1+np.exp(-x))
def ln(x,w=None,b=None,eps=1e-5):
    m=x.mean(-1,keepdims=True); x=(x-m)/np.sqrt(((x-m)**2).mean(-1,keepdims=True)+eps)
    return x if w is None else x*w+b

class LM:
    def __init__(s,W):
        s.W=W; f="flow_lm."; s.L=[]
        for i in range(6):
            p=f"{f}transformer.layers.{i}."
            s.L.append({k:np.ascontiguousarray(W[p+k],np.float32) for k in ("norm1.weight","norm1.bias","norm2.weight","norm2.bias","self_attn.in_proj.weight","self_attn.out_proj.weight","linear1.weight","linear2.weight")})
        c=f+"condition_provider.conditioners."
        s.emb=W[c+"transcript_in_segment.embed.weight"]; s.spk=W[c+"speaker_wavs.output_proj.weight"]
        s.c=c; s.inv=1/10000**(np.arange(32,dtype=np.float32)/32)
        s.cond(0.0)
    def cond(s,dd):
        W,c=s.W,s.c; pos=1000.0*dd; ph=pos/10000**(np.arange(64,dtype=np.float32)/63)
        s.cnd=W[c+"num_speakers.output_proj.weight"]@W[c+"num_speakers.embed.weight"][1]+W[c+"duration_delta.output_proj.weight"]@np.concatenate([np.cos(ph),np.sin(ph)]).astype(np.float32)
    def forward(s,x,cache,attn=None):
        T=x.shape[0]; P=cache[0][0].shape[1] if cache[0] is not None else 0
        a=np.arange(P,P+T,dtype=np.float32)[:,None]*s.inv; co,si=np.cos(a),np.sin(a)
        def rot(y):
            r,i=y[...,0::2],y[...,1::2]; o=np.empty_like(y); o[...,0::2]=r*co-i*si; o[...,1::2]=r*si+i*co; return o
        for n,l in enumerate(s.L):
            h=ln(x,l["norm1.weight"],l["norm1.bias"]); qkv=(h@l["self_attn.in_proj.weight"].T).reshape(T,3,6,64).transpose(1,2,0,3)
            q,k,v=rot(qkv[0]),rot(qkv[1]),qkv[2]
            if cache[n] is not None: k=np.concatenate([cache[n][0],k],1); v=np.concatenate([cache[n][1],v],1)
            cache[n]=(k,v)
            w=q@k.transpose(0,2,1)/8.0
            if T>1: w=w+np.where(np.arange(P+T)[None]>np.arange(P,P+T)[:,None],-np.inf,0).astype(np.float32)
            w=np.exp(w-w.max(-1,keepdims=True)); w/=w.sum(-1,keepdims=True)
            if attn is not None: attn.append(w)
            x=x+(w@v).transpose(1,0,2).reshape(T,384)@l["self_attn.out_proj.weight"].T
            h=ln(x,l["norm2.weight"],l["norm2.bias"])
            x=x+gelu(h@l["linear1.weight"].T)@l["linear2.weight"].T
        return x
    def flow(s,z,noise):
        W=s.W; p="flow_lm.flow_net."; g=lambda n,x: x@W[p+n+".weight"].T+W[p+n+".bias"]
        x=g("input_proj",noise); y=silu(g("cond_embed",z))
        for i in range(4):
            b=f"res_blocks.{i}."; sh,sc,ga=np.split(g(b+"adaLN_modulation.1",y),3)
            h=ln(x,W[p+b+"in_ln.weight"],W[p+b+"in_ln.bias"],1e-6)*(1+sc)+sh
            x=x+ga*g(b+"mlp.2",silu(g(b+"mlp.0",h)))
        sh,sc=np.split(g("final_layer.adaLN_modulation.1",y),2)
        return g("final_layer.linear",ln(x,eps=1e-6)*(1+sc)+sh)
    def voice(s,lat):
        c=[None]*6; s.forward(lat@s.spk.T,c); return c
    def run(s,voice,ids,rng,words,heads=True):
        W=s.W; cache=list(voice); V=voice[0][0].shape[1]; n=len(ids)
        bos=W["flow_lm.bos_emb"]@W["flow_lm.input_linear.weight"].T+s.cnd
        x=np.concatenate([s.emb[ids],bos[None]]); lats=[]; A=[]; E=[]; left=None
        for f in range(int(math.ceil((n/3+2)*12.5))):
            at=[]; h=s.forward(x,cache,at)[-1]
            A.append(np.stack([w[:,-1,V:V+n] for w in at]))      # layers, heads, tokens
            z=ln(h,W["flow_lm.out_norm.weight"],W["flow_lm.out_norm.bias"])
            eos=float(W["flow_lm.out_eos.weight"][0]@z+W["flow_lm.out_eos.bias"][0]); E.append(eos)
            lat=s.flow(z,rng.frame()); lats.append(lat)
            if left is None and eos>4.0: left=3 if words<=4 else 1
            if left is not None:
                if left==0: break
                left-=1
            x=(lat@W["flow_lm.input_linear.weight"].T+s.cnd)[None]
        return np.array(lats),np.array(A),E
