"""Symbols MathJax lacks, from Latin Modern Math."""
import json,sys
from fontTools.ttLib import TTFont
from fontTools.pens.basePen import BasePen
otf,cmjson,out=sys.argv[1:4]
f=TTFont(otf); cm=f.getBestCmap(); gs=f.getGlyphSet(); hm=f['hmtx']; have=set(json.load(open(cmjson))['normal'])
class Pen(BasePen):
    def __init__(s,gs): super().__init__(gs); s.o=[]
    n=staticmethod(lambda p:f"{round(p[0])} {round(p[1])}")
    def _moveTo(s,p): s.o.append('M'+s.n(p))
    def _lineTo(s,p): s.o.append('L'+s.n(p))
    def _curveToOne(s,a,b,c): s.o.append('C'+s.n(a)+' '+s.n(b)+' '+s.n(c))
    def _closePath(s): s.o.append('Z')
    _endPath=_closePath
R=[(0xa1,0xff),(0x370,0x3ff),(0x2010,0x205f),(0x2070,0x209f),(0x20a0,0x20bf),(0x2100,0x214f),(0x2190,0x23ff),(0x2500,0x27ff),(0x2900,0x2bff),(0x1d400,0x1d7ff)]
o={}
for a,b in R:
    for c in range(a,b+1):
        if c in cm and str(c) not in have:
            p=Pen(gs); gs[cm[c]].draw(p)
            if p.o: o[chr(c)]=[hm[cm[c]][0],''.join(p.o)]
json.dump(o,open(out,'w'),ensure_ascii=False,separators=(',',':')); print(len(o),''.join(o)[:900])
