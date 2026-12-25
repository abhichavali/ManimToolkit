import numpy as np
SR=24000; HOP=240; NB=40
def melbank(n=512,lo=80,hi=10000):
    m=lambda f:2595*np.log10(1+f/700); c=700*(10**(np.linspace(m(lo),m(hi),NB+2)/2595)-1); f=np.arange(n//2+1)*SR/n
    return np.maximum(0,np.minimum((f[None]-c[:-2,None])/(c[1:-1]-c[:-2])[:,None],(c[2:,None]-f[None])/(c[2:]-c[1:-1])[:,None])).astype(np.float32)
MB=melbank(); WIN=np.hanning(480).astype(np.float32)
def feats(x):
    """log-mel, 10 ms steps; frame k is centred on k*10+5 ms"""
    n=len(x)//HOP; x=np.pad(x,(120,480)); f=np.lib.stride_tricks.sliding_window_view(x,480)[::HOP][:n]*WIN
    y=np.log((np.abs(np.fft.rfft(f,512))**2)@MB.T+1e-9); top=np.percentile(y.max(1),95); y=np.maximum(y,top-14)
    return ((y-y.mean(0))/3).astype(np.float32)
def quiet(x,depth=1.5,run=8):
    """Rows of silence at least 80 ms long."""
    e=x.astype(np.float32).mean(1)*3; q=e<np.percentile(e,2)+depth; d=np.flatnonzero(np.diff(np.concatenate([[0],q,[0]])))
    for a,b in d.reshape(-1,2):
        if b-a<run: q[a:b]=False
    return q
