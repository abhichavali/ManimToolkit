"""Replace MathJax's glyph outlines (emboldened for screens) by the original Computer Modern Type 1 ones, matched by shape."""
import sys,re,json,os
import numpy as np, skia
from py_mini_racer import MiniRacer
from fontTools.t1Lib import T1Font
from fontTools.pens.basePen import BasePen
S=os.environ['W']                                  # the work folder made by build.sh
c=MiniRacer(); c.eval(open(S+'/build/dump.out.js').read()); mj=json.loads(c.eval('dumped')); c.close()
class Pen(BasePen):
    def __init__(s,gs): super().__init__(gs); s.p=skia.Path(); s.o=[]
    def r(s,p): return [round(v) for v in p]
    def _moveTo(s,p): p=s.r(p); s.p.moveTo(*p); s.o.append(('M',p))
    def _lineTo(s,p): p=s.r(p); s.p.lineTo(*p); s.o.append(('L',p))
    def _curveToOne(s,a,b,d): a,b,d=map(s.r,(a,b,d)); s.p.cubicTo(*a,*b,*d); s.o.append(('C',a+b+d))
    def _closePath(s): s.p.close(); s.o.append(('Z',[]))
    _endPath=_closePath
# candidate fonts in preference order
FONTS=['cmr10','cmmi10','cmsy10','cmex10','msam10','msbm10','cmbx10','cmmib10','cmbsy10','eufm10','eufb10','cmss10','cmssbx10','cmssi10','cmtt10','cmti10','cmbxti10']
PREF={'normal':['cmr10','cmsy10','cmmi10','cmex10','msam10','msbm10','cmti10'],'bold':['cmbx10','cmbsy10','cmmib10','msam10'],'italic':['cmmi10','cmti10'],'bold-italic':['cmmib10','cmbxti10'],
 'double-struck':['msbm10'],'fraktur':['eufm10'],'bold-fraktur':['eufb10'],'script':[], 'bold-script':[],'sans-serif':['cmss10'],'bold-sans-serif':['cmssbx10'],'sans-serif-italic':['cmssi10'],
 'sans-serif-bold-italic':['cmssi10'],'monospace':['cmtt10'],'-smallop':['cmex10'],'-largeop':['cmex10'],'-size3':['cmex10'],'-size4':['cmex10','cmsy10'],'-tex-calligraphic':['cmsy10'],'-tex-bold-calligraphic':['cmbsy10'],
 '-tex-oldstyle':['cmmi10'],'-tex-bold-oldstyle':['cmmib10'],'-tex-mathit':['cmti10'],'-tex-variant':['msbm10','msam10','cmr10','cmsy10']}
cand={}
for fn in FONTS:
    f=T1Font(f'{S}/ams/{fn}.pfb'); f.parse(); gs=f.getGlyphSet(); cand[fn]=[]
    for n in gs.keys():
        if n=='.notdef': continue
        p=Pen(gs); gs[n].draw(p)
        if not p.o: continue
        b=p.p.computeTightBounds(); cand[fn].append((n,p.p,(b.left(),b.top(),b.right(),b.bottom()),p.o,gs[n].width))
def topath(d):
    toks=re.findall(r'[A-Z]|-?\d*\.?\d+','M'+d+'Z'); p=skia.Path(); i=0; x=y=qx=qy=0; op=''; prev=''
    while i<len(toks):
        if toks[i].isalpha(): op=toks[i]; i+=1
        def n(k):
            nonlocal i
            v=[float(t) for t in toks[i:i+k]]; i+=k; return v
        if op=='Z': p.close()
        elif op=='M': x,y=n(2); p.moveTo(x,y); 
        elif op=='L': x,y=n(2); p.lineTo(x,y)
        elif op=='H': x,=n(1); p.lineTo(x,y)
        elif op=='V': y,=n(1); p.lineTo(x,y)
        elif op=='Q': qx,qy,x,y=n(4); p.quadTo(qx,qy,x,y)
        elif op=='T':
            if prev in 'QT' and prev: qx,qy=2*x-qx,2*y-qy
            else: qx,qy=x,y
            x,y=n(2); p.quadTo(qx,qy,x,y)
        else: raise Exception(op)
        prev=op
        if op=='M': op='L'
    return p
def raster(p,box,k):
    x0,y0,x1,y1=box; W=int((x1-x0)*k)+3; H=int((y1-y0)*k)+3
    a=np.zeros((H,W,4),np.uint8); s=skia.Surface(a); cv=s.getCanvas(); cv.scale(k,k); cv.translate(-x0+1/k,-y0+1/k); cv.drawPath(p,skia.Paint(Color=0xFFFFFFFF,AntiAlias=True)); s.flushAndSubmit() if hasattr(s,'flushAndSubmit') else None
    return a[:,:,0].astype(float)/255
out={}; low=[]; hist=[]; none=[]; n=0
for v,chars in mj.items():
    if v not in PREF: print('variant?',v,len(chars)); continue
    out[v]={}
    for code,(h,d,w,pstr) in chars.items():
        n+=1
        P=topath(pstr); b=P.computeTightBounds(); B=(b.left(),b.top(),b.right(),b.bottom()); best=None
        cx,cy=(B[0]+B[2])/2,(B[1]+B[3])/2
        for rank,fn in enumerate(PREF[v] if v!='normal' or int(code)<0x2100 else PREF[v]+[f for f in FONTS if f not in PREF[v]]):
            shift_ok = fn in('cmex10',) or v in('-smallop','-largeop','-size3','-size4')
            for name,q,C,o,adv in cand[fn]:
                dw=abs((C[2]-C[0])-(B[2]-B[0])); dh=abs((C[3]-C[1])-(B[3]-B[1]))
                if dw>45 or dh>45: continue
                dx=0; dy=0
                if shift_ok: dy=round(cy-(C[1]+C[3])/2); 
                if shift_ok or v.startswith('-size'): dx=round(cx-(C[0]+C[2])/2) if abs(cx-(C[0]+C[2])/2)>12 else 0
                if abs(cx-(C[0]+C[2])/2-dx)>30 or abs(cy-(C[1]+C[3])/2-dy)>30: continue
                box=(min(B[0],C[0]+dx),min(B[1],C[1]+dy),max(B[2],C[2]+dx),max(B[3],C[3]+dy)); k=min(.15,220/max(box[2]-box[0],box[3]-box[1]))
                q2=skia.Path(q); q2.offset(dx,dy)
                a1,a2=raster(P,box,k),raster(q2,box,k); iou=np.minimum(a1,a2).sum()/max(1e-9,np.maximum(a1,a2).sum())
                # containment: the thin original should lie inside the emboldened one
                cont=np.minimum(a1,a2).sum()/max(1e-9,a2.sum())
                s=iou*.5+cont*.5-.002*rank
                if best is None or s>best[0]: best=(s,iou,cont,fn,name,dx,dy,o,q2)
        ch=chr(int(code))
        if best is None: none.append((v,code,ch)); continue
        s,iou,cont,fn,name,dx,dy,o,q2=best
        if s<.85: low.append(f'{s:.2f} {iou:.2f} {cont:.2f} {v} {int(code):x} {ch} {fn}/{name}')
        hist.append(s)
        if s<.62: continue
        t=''.join(op+' '.join(str(int(p+(dx if i%2==0 else dy))) for i,p in enumerate(pts)) for op,pts in o)
        out[v][code]=[t,round(s,3),fn+'/'+name,dx,dy]
json.dump(out,open(S+'/build/cm.json','w'))
print(n,"chars",sum(len(x) for x in out.values()),"matched"); open(S+"/low.txt","w").write("\n".join(sorted(low)))
from collections import defaultdict
g=defaultdict(str)
for v,code,ch in none: g[v]+=ch if ord(ch)>32 else '?'
for k,x in g.items(): print('NONE',k,x)

print(np.histogram(hist,bins=[0,.5,.55,.6,.65,.7,.72,.75,.78,.8,.85,.9,1]))
# ---- filters and compositions
for v in list(out):
    for code in list(out[v]):
        t,s,src,dx,dy=out[v][code]; ch=chr(int(code))
        if s<.70 and ch not in 'ı': del out[v][code]
        elif 'oldstyle' in v and not ch.isdigit(): del out[v][code]
        elif ch=='ℏ' and src.endswith('/h'): del out[v][code]
G={(fn,n):(q,C,adv) for fn in cand for n,q,C,o,adv in cand[fn]}
def dump(p):
    p=skia.AsWinding(skia.Simplify(p)); V=skia.Path.Verb; r=[]
    f=lambda q:f'{round(q.x(),1):g} {round(q.y(),1):g}'
    for v,pts in p:
        if v==V.kMove_Verb: r.append('M'+f(pts[0]))
        elif v==V.kLine_Verb: r.append('L'+f(pts[1]))
        elif v==V.kQuad_Verb: r.append('Q'+' '.join(map(f,pts[1:])))
        elif v==V.kCubic_Verb: r.append('C'+' '.join(map(f,pts[1:])))
        elif v==V.kClose_Verb: r.append('Z')
        elif v==V.kConic_Verb: raise Exception('conic')
    return ''.join(r)
def compose(v,ch,parts,fit=True):
    code=str(ord(ch)); 
    if code not in mj[v]: return
    p=skia.Path()
    for fn,n,x,y in parts:
        q=skia.Path(G[(fn,n)][0]); q.offset(x,y); p.addPath(q)
    b=topath(mj[v][code][3]).computeTightBounds(); c=p.computeTightBounds()
    ex=(b.left()+b.right()-c.left()-c.right())/2; ey=(b.top()+b.bottom()-c.top()-c.bottom())/2
    if fit is True: p.offset(round(ex),0)
    elif fit=='xy': p.offset(round(ex),round(ey))
    c=p.computeTightBounds()
    print('compose',v,ch,[round(t) for t in (b.left(),b.top(),b.right(),b.bottom())],[round(t) for t in (c.left(),c.top(),c.right(),c.bottom())])
    out[v][code]=[dump(p),1,'compose',0,0]
for v,sy in (('normal','cmsy10'),('bold','cmbsy10')):
    J=-167+833-778+0
    eq=('cmr10' if v=='normal' else 'cmbx10','equal'); A=lambda n:(sy,n); W=lambda k:G[k][2]
    j=-167
    compose(v,'⟹',[(*eq,0,0),(*A('arrowdblright'),W(eq)+j,0)]); compose(v,'⟸',[(*A('arrowdblleft'),0,0),(*eq,W(A('arrowdblleft'))+j,0)])
    compose(v,'⟺',[(*A('arrowdblleft'),0,0),(*A('arrowdblright'),W(A('arrowdblleft'))+j,0)])
    compose(v,'⟶',[(*A('minus'),0,0),(*A('arrowright'),W(A('minus'))+j,0)]); compose(v,'⟵',[(*A('arrowleft'),0,0),(*A('minus'),W(A('arrowleft'))+j,0)])
    compose(v,'⟷',[(*A('arrowleft'),0,0),(*A('arrowright'),W(A('arrowleft'))+j,0)])
    compose(v,'↦',[(*A('mapsto'),0,0),(*A('arrowright'),0,0)])
    compose(v,'⟼',[(*A('mapsto'),0,0),(*A('minus'),0,0),(*A('arrowright'),W(A('minus'))+j,0)])
    compose(v,'≠',[(*eq,0,0),(*A('negationslash'),0,0)]); compose(v,'∉',[(*A('element'),0,0),(*A('negationslash'),-55,0)],False)
    compose(v,'̸',[(*A('negationslash'),0,0)])
    mi='cmmi10' if v=='normal' else 'cmmib10'; r='cmr10' if v=='normal' else 'cmbx10'
    compose(v,'⃗',[(mi,'vector',0,0)],'xy'); compose(v,'˙',[(r,'dotaccent',0,0)],'xy')
    # dots: the period, at the centre of each MathJax dot
    q,C,_=G[(r,'period')]
    for ch in '…⋯⋮⋱':
        code=str(ord(ch))
        if code not in mj[v]: continue
        cs=[topath(sub).computeTightBounds() for sub in re.split(r'Z?M|Z',mj[v][code][3]) if sub.strip()]
        compose(v,ch,[(r,'period',round((b.left()+b.right())/2-(C[0]+C[2])/2),round((b.top()+b.bottom())/2-(C[1]+C[3])/2)) for b in cs],False)
for ch,n in (('⎟','parenrightex'),('⎥','bracketrightex')):
    q=skia.Path(G[('cmex10',n)][0]); src={'⎟':'⎞','⎥':'⎤'}[ch]
    q.offset(0,out['-size4'][str(ord('⎜' if ch=='⎟' else '⎢'))][4]); out['-size4'][str(ord(ch))]=[dump(q),1,'fixed',0,0]
    print(ch,q.computeTightBounds(),G[('cmex10','parenrighttp' if ch=='⎟' else 'bracketrighttp')][1])
for v,n,steps in (('-smallop','integraltext',None),('normal','integraltext',None),('-largeop','integraldisplay',None)):
    q,C,adv=G[('cmex10',n)]
    for ch,k in (('∬',2),('∭',3)):
        code=str(ord(ch))
        if code not in mj[v]: continue
        b=topath(mj[v][code][3]).computeTightBounds(); w=C[2]-C[0]+14; step=((b.right()-b.left())-w)/(k-1)
        compose(v,ch,[('cmex10',n,round(i*step),0) for i in range(k)],'xy')
# rewrite MathJax's font sources
NM={'normal':'normal','bold':'bold','italic':'italic','bold-italic':'bold-italic','double-struck':'double-struck','fraktur':'fraktur','bold-fraktur':'fraktur-bold','sans-serif':'sans-serif',
 'bold-sans-serif':'sans-serif-bold','sans-serif-italic':'sans-serif-italic','sans-serif-bold-italic':'sans-serif-bold-italic','monospace':'monospace','-smallop':'smallop','-largeop':'largeop','-size3':'tex-size3','-size4':'tex-size4',
 '-tex-calligraphic':'tex-calligraphic','-tex-bold-calligraphic':'tex-calligraphic-bold','-tex-oldstyle':'tex-oldstyle','-tex-bold-oldstyle':'tex-oldstyle-bold','-tex-mathit':'tex-mathit','-tex-variant':'tex-variant'}
tot=0
for v,fn in NM.items():
    s=open(f'{S}/build/orig-tex-fonts/{fn}.js').read(); done=set()
    def sub(m):
        global tot
        code=str(int(m.group(1),16)); val=m.group(2)
        if code in out.get(v,{}) and re.match(r'-?[\d.]',val) :
            tot+=1; done.add(code); return f"0x{m.group(1)}: '{out[v][code][0][1:-1]}'"
        return m.group(0)
    s=re.sub(r"0x([0-9A-F]+): '((?:[^'\\]|\\.)*)'",sub,s)
    miss=set(out.get(v,{}))-done
    if miss: print(v,'not rewritten',''.join(chr(int(x)) for x in miss)[:80])
    open(f'{S}/build/node_modules/mathjax-full/js/output/svg/fonts/tex/{fn}.js','w').write(s)
print('replaced',tot)
