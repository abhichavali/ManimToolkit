from feats import quiet
import glob, pickle, sys, time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, os
torch.set_num_threads(3); torch.manual_seed(0); rng=np.random.default_rng(0)
CH=" ,.?!^'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"; IX={c:i+1 for i,c in enumerate(CH)}   # 0 = padding
def tokens(text):
    """What is spoken, one symbol a letter: words apart by ' ' or their mark; capitals only for spelled letters."""
    out="^"; words=text.split()
    for n,w in enumerate(words):
        core="".join(c for c in w if c.isalnum() or c=="'"); mark=next((c for c in w[::-1] if c in ",.?!"),"")
        named=len(core)==1 and core not in "aAI'" or core.isupper() and len(core)>1; core=core.upper() if named else core.lower()
        core=core.replace("-","")
        out+=core+(mark or (" " if n<len(words)-1 else "."))
    return out
NEG,NTOT=600,3000
class Net(nn.Module):
    def __init__(s,h=112,d=64):
        super().__init__(); D=float(os.environ.get("DROP","0.1"))
        s.a1=nn.Conv1d(40,h,5,padding=2); s.a2=nn.Conv1d(h,h,5,padding=2); s.a3=nn.Conv1d(h,d,1)
        s.e=nn.Embedding(len(CH)+1,48); s.t1=nn.Conv1d(48,h,5,padding=2); s.t2=nn.Conv1d(h,h,3,padding=1); s.t3=nn.Conv1d(h,d,1); s.b=nn.Conv1d(h,1,1); s.dr=nn.Dropout(D)
    def audio(s,x): return s.a3(s.dr(F.gelu(s.a2(s.dr(F.gelu(s.a1(x)))))))
    def text(s,y):
        h=s.dr(F.gelu(s.t1(s.e(y).transpose(1,2)))); h=s.dr(F.gelu(s.t2(h))); return s.t3(h),s.b(h)[:,0]
    def forward(s,x,y):
        a=s.audio(x); k,b=s.text(y); return torch.einsum("bdt,bdn->btn",a,k)/8+b[:,None]
def load(files):
    out=[]
    for f in files:
        for o in pickle.load(open(f,"rb")):
            if any(c not in IX and c!="-" for c in "".join(tokens(o["text"]))): continue
            t=tokens(o["text"]); x=o["x"]; T=len(x)
            # guide: the frames in which the model attends to a piece, widened for its lead
            at=o["att"].astype(np.float32); at/=at.sum(1,keepdims=True); pieces=[p for w in o["pieces"] for p in w]
            on=at>0.15; f0=np.where(on.any(0),on.argmax(0),-1); f1=np.where(on.any(0),len(on)-1-on[::-1].argmax(0),-1)
            for k in range(len(pieces)):          # pieces never attended: between their neighbours
                if f0[k]<0: f0[k]=f1[k-1] if k else 0; f1[k]=f0[k]
            f0=np.minimum.accumulate(f0[::-1])[::-1]; f1=np.maximum.accumulate(f1)
            chars=[]                                # piece index of every letter/mark, in order
            for k,p in enumerate(pieces): chars+=[(c.lower(),k) for c in p if c not in "▁-\""]
            own=[]; q=0
            for c in t:
                if c=="^": own.append(0)
                elif c==" ": own.append(own[-1])
                else:
                    if q<len(chars) and chars[q][0]==c.lower(): own.append(chars[q][1]); q+=1
                    else: own.append(own[-1])
            if q!=len(chars): continue
            own=np.array(own); lo=np.maximum(0,f0[own]*8-4); hi=(f1[own]+1)*8+36; lo[0]=0; hi[np.array([c in ',.?!' for c in t])]+=100; hi[-1]=T+9
            out.append((x,np.array([IX[c] for c in t if c!="-"]),lo,hi,quiet(x)[:,None]*np.array([-3. if c.isalpha() else 0. for c in t if c!='-'],np.float32)))
    return out
def batches(D,frames=9000):
    ix=np.argsort([len(d[0])+rng.uniform(0,60) for d in D]); b=[]; out=[]
    for i in ix:
        if b and (len(b)+1)*len(D[i][0])>frames: out.append(b); b=[]
        b.append(i)
    out.append(b); rng.shuffle(np.array(out,dtype=object)); return [out[i] for i in rng.permutation(len(out))]
def run(net,D,b,guide,aug=True):
    T=max(len(D[i][0]) for i in b); N=max(len(D[i][1]) for i in b); x=np.zeros((len(b),40,T),np.float32); y=np.zeros((len(b),N),np.int64); m=np.full((len(b),T,N),-1e4,np.float32); tt=np.arange(T)[:,None]
    for r,i in enumerate(b):
        d=D[i]; X=d[0].astype(np.float32).T; n=len(d[1]); x[r,:,:X.shape[1]]=X; y[r,:n]=d[1]
        if guide: m[r,:,:n]=np.where((tt>=d[2])&(tt<d[3]),0,-1e4)
        else: m[r,:,:n]=0
        m[r,:len(d[0]),:n]+=d[4]
        if aug: x[r]+=rng.normal(0,.12,(40,1))
    x=torch.from_numpy(x); y=torch.from_numpy(y); a=net.audio(x); k,bb=net.text(y); s=torch.einsum("bdt,bdn->btn",a,k)/8+bb[:,None]
    K=k.transpose(1,2)[y>0]; B=bb[y>0]; q=torch.randperm(len(K))[:NEG]; neg=torch.einsum("bdt,md->btm",a,K[q])/8+B[q]
    own=s.masked_fill((y==0)[:,None],-1e4); Z=torch.logaddexp(torch.logsumexp(own,-1),torch.logsumexp(neg,-1)+math.log(NTOT/len(q)))
    lp=(own+torch.from_numpy(m)-Z[...,None]).transpose(0,1)
    return s,F.ctc_loss(F.pad(lp,(1,0),value=-1e3),torch.arange(1,N+1)[None].expand(len(b),N),torch.tensor([len(D[i][0]) for i in b]),torch.tensor([len(D[i][1]) for i in b]),reduction="none",zero_infinity=True),y
if __name__=="__main__":
    files=sorted(glob.glob("train/*.pkl")); D=load(files[1:]); va=load(files[:1]); print(len(D),len(va),"utterances",sum(len(d[0]) for d in D)/360000,"h",flush=True)
    net=Net(); 
    if len(sys.argv)>3: net.load_state_dict(torch.load(sys.argv[3]))
    print(sum(p.numel() for p in net.parameters()),"parameters",flush=True)
    E=int(sys.argv[1]); G=float(os.environ.get("G","0.7")); opt=torch.optim.AdamW(net.parameters(),2e-3,weight_decay=1e-3); nb=len(batches(D)); sch=torch.optim.lr_scheduler.OneCycleLR(opt,float(os.environ.get('LR','3e-3')),total_steps=E*nb+60,pct_start=.15); t0=time.time()
    for e in range(E):
        net.train(); tot=fr=0
        for b in batches(D):
            _,l,_=run(net,D,b,e<E*G); l=l.sum()/sum(len(D[i][0]) for i in b); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step(); sch.step(); tot+=l.item(); fr+=1
        net.eval()
        with torch.no_grad(): v=np.mean([float((run(net,va,[i],False,False)[1]/len(va[i][0]))[0]) for i in range(len(va))])
        print(e,"train",round(tot/fr,3),"val",round(float(v),3),"s",round(time.time()-t0),flush=True); torch.save(net.state_dict(),sys.argv[2])
