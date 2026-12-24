"""Extract glyph outlines, advances, kerning and ligatures of Latin Modern Roman 10 into compact JSON."""
import json, sys
from fontTools.ttLib import TTFont
from fontTools.pens.basePen import BasePen
src, out = sys.argv[1], sys.argv[2]
CH = [c for c in list(range(0x20,0x7f))+list(range(0xa1,0x180))+[0x192,0x1fa,0x1fb,0x1fc,0x1fd,0x1fe,0x1ff,0x218,0x219,0x21a,0x21b,0x237]
      +list(range(0x1ea0,0x1efa))+list(range(0x2010,0x2027))+[0x2030,0x2032,0x2033,0x2039,0x203a,0x203b,0x2044,0x20ac,0x2116,0x2117,0x2122,0x212e,0x2190,0x2191,0x2192,0x2193,0xfb00,0xfb01,0xfb02,0xfb03,0xfb04,0x2212,0x25cf,0x25e6,0x266a]]
class Pen(BasePen):
    def __init__(s, gs): super().__init__(gs); s.o=[]
    n=staticmethod(lambda p: f"{p[0]:g} {p[1]:g}")
    def _moveTo(s,p): s.o.append("M"+s.n(p))
    def _lineTo(s,p): s.o.append("L"+s.n(p))
    def _curveToOne(s,a,b,c): s.o.append("C"+s.n(a)+" "+s.n(b)+" "+s.n(c))
    def _closePath(s): s.o.append("Z")
    def _endPath(s): s.o.append("Z")
res={}
for key,name in dict(regular="regular",bold="bold",italic="italic",bolditalic="bolditalic").items():
    f=TTFont(f"{src}/lmroman10-{name}.otf"); cm=f.getBestCmap(); gs=f.getGlyphSet(); hm=f["hmtx"]
    g2c={}; 
    for c in CH:
        if c in cm: g2c.setdefault(cm[c],chr(c))
    ligs={}
    gsub=f["GSUB"].table
    liga=set(i for fr in gsub.FeatureList.FeatureRecord if fr.FeatureTag=="liga" for i in fr.Feature.LookupListIndex)
    rl={}
    for i in sorted(liga):
        for st in gsub.LookupList.Lookup[i].SubTable:
            st=getattr(st,"ExtSubTable",st)
            if st.LookupType!=4: continue
            for first,ls in st.ligatures.items():
                for l in ls: rl[tuple([first]+l.Component)]=l.LigGlyph
    U={"f_f":"\ufb00","f_i":"\ufb01","f_l":"\ufb02","f_f_i":"\ufb03","f_f_l":"\ufb04"}
    for comp,g in rl.items():
        if all(c in g2c for c in comp):
            s="".join(g2c[c] for c in comp)
            if s in ("ff","fi","fl","ffi","ffl"): ligs[s]=g
    LC={"ff":"\ufb00","fi":"\ufb01","fl":"\ufb02","ffi":"\ufb03","ffl":"\ufb04"}
    for s,g in ligs.items(): g2c[g]=LC[s]
    glyphs={}
    for c in CH:
        if c in cm:
            p=Pen(gs); gs[cm[c]].draw(p); glyphs[chr(c)]=[hm[cm[c]][0],"".join(p.o)]
    for s,g in ligs.items():
        p=Pen(gs); gs[g].draw(p); glyphs[LC[s]]=[hm[g][0],"".join(p.o)]
    # kerning
    kern={}
    gpos=f["GPOS"].table
    kl=sorted(set(i for fr in gpos.FeatureList.FeatureRecord if fr.FeatureTag=="kern" for i in fr.Feature.LookupListIndex))
    done=set()
    for i in kl:
        for st in gpos.LookupList.Lookup[i].SubTable:
            st=getattr(st,"ExtSubTable",st)
            if st.LookupType!=2: continue
            cov=st.Coverage.glyphs
            if st.Format==1:
                for a,ps in zip(cov,st.PairSet):
                    for r in ps.PairValueRecord:
                        k=(a,r.SecondGlyph)
                        if k in done: continue
                        done.add(k); v=r.Value1.XAdvance if r.Value1 else 0
                        if a in g2c and r.SecondGlyph in g2c and v: kern.setdefault(g2c[a],{})[g2c[r.SecondGlyph]]=v
            else:
                for a in cov:
                    if a not in g2c: continue
                    c1=st.ClassDef1.classDefs.get(a,0)
                    for b in g2c:
                        k=(a,b)
                        if k in done: continue
                        done.add(k)
                        rv=st.Class1Record[c1].Class2Record[st.ClassDef2.classDefs.get(b,0)].Value1
                        v=getattr(rv,"XAdvance",0) if rv else 0
                        if v: kern.setdefault(g2c[a],{})[g2c[b]]=v
    # several source glyphs may share a code; compact kern as "char": {"value": "chars"}
    ck={}
    for a,d in kern.items():
        inv={}
        for b,v in d.items(): inv.setdefault(str(v),[]).append(b)
        ck[a]={v:"".join(sorted(bs)) for v,bs in inv.items()}
    res[key]={"glyphs":glyphs,"kern":ck}
    print(key,f["head"].unitsPerEm,len(glyphs),sum(len(d) for d in kern.values()),sorted(ligs),kern.get("A",{}).get("V"),kern.get("V",{}).get("a"),glyphs[" "][0])
for k,v in res.items(): json.dump(v,open(f"{out}/roman-{k}.json","w"),ensure_ascii=False,separators=(",",":"))
for k in res: print(k,[c in res[k]["glyphs"] for c in "\ufb00\ufb01\ufb02\ufb03\ufb04"])
