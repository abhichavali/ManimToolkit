from rep import *
def elu(x): return np.where(x>0,x,np.expm1(np.minimum(x,0)))
def conv(x,w,b=None,dil=1):          # x (C,T) causal
    k=w.shape[2]; pad=(k-1)*dil; x=np.pad(x,((0,0),(pad,0))); T=x.shape[1]-pad; y=0
    for j in range(k): y=y+w[:,:,j]@x[:,j*dil:j*dil+T]
    return y if b is None else y+b[:,None]
def convtr(x,w,b,stride,dw=False):   # w (in,out,k)
    C,T=x.shape; k=w.shape[2]; O=C if dw else w.shape[1]; y=np.zeros((O,(T-1)*stride+k),np.float32)
    for j in range(k):
        y[:,j:j+(T-1)*stride+1:stride]+= (x*w[:,0,j][:,None]) if dw else w[:,:,j].T@x
    y=y[:,:T*stride]
    return y if b is None else y+b[:,None]
def decode(W,lat):
    x=(lat*W["flow_lm.emb_std"]+W["flow_lm.emb_mean"]).T
    x=W["mimi.quantizer.output_proj.weight"][:,:,0]@x
    x=convtr(x,W["mimi.upsample.convtr.convtr.weight"],None,16,True)
    h=(W["mimi.decoder_transformer.input_proj.weight"]@x).T; T=len(h)
    a=np.arange(T,dtype=np.float32)[:,None]/10000**(np.arange(32,dtype=np.float32)/32); co,si=np.cos(a),np.sin(a)
    d=np.arange(T)[:,None]-np.arange(T)[None]; mask=np.where((d>=0)&(d<250),0,-np.inf).astype(np.float32)
    def rot(y):
        r,i=y[...,0::2],y[...,1::2]; o=np.empty_like(y); o[...,0::2]=r*co-i*si; o[...,1::2]=r*si+i*co; return o
    for n in range(12):
        g=lambda k: W[f"mimi.decoder_transformer.transformer.layers.{n}.{k}"]
        z=ln(h,g("norm1.weight"),g("norm1.bias")); q=(z@g("self_attn.in_proj.weight").T).reshape(T,3,2,64).transpose(1,2,0,3)
        w=rot(q[0])@rot(q[1]).transpose(0,2,1)/8+mask; w=np.exp(w-w.max(-1,keepdims=True)); w/=w.sum(-1,keepdims=True)
        h=h+(w@q[2]).transpose(1,0,2).reshape(T,128)@g("self_attn.out_proj.weight").T*g("layer_scale_1.scale")
        z=ln(h,g("norm2.weight"),g("norm2.bias")); h=h+gelu(z@g("linear1.weight").T)@g("linear2.weight").T*g("layer_scale_2.scale")
    x=h.T; m="mimi.decoder.model."; c=lambda x,n: conv(x,W[m+n+".weight"],W[m+n+".bias"])
    x=c(x,"0.conv")
    for i,s in ((2,6),(5,5),(8,4)):
        x=convtr(elu(x),W[f"{m}{i}.convtr.weight"],W[f"{m}{i}.convtr.bias"],s)
        x=x+c(elu(c(elu(x),f"{i+1}.block.1.conv")),f"{i+1}.block.3.conv")
    return c(elu(x),"11.conv")[0]
