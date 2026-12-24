"""Kerning and ligatures for \\text{...}: the ASCII part of the roman faces, for the engine bundle."""
import json,sys

A,out=sys.argv[1:3]
import re
ok=set(chr(c) for c in range(0x21,0x7f))|set('’‘“”ﬀﬁﬂﬃﬄ')
res={}
for v,f in {'normal':'regular','bold':'bold','-tex-mathit':'italic'}.items():
    d=json.load(open(f'{A}/roman-{f}.json')); k={}
    for a,m in d['kern'].items():
        if a in ok:
            m={val:''.join(c for c in bs if c in ok) for val,bs in m.items()}; m={x:y for x,y in m.items() if y}
            if m: k[a]=m
    lig={}
    for c in 'ﬀﬁﬂﬃﬄ':
        adv,p=d['glyphs'][c]; lig[ord(c)]=[.694 if v!='-tex-mathit' else .694,.205 if v=='-tex-mathit' else 0,adv/1000,p[1:-1]]
    res[v]={'kern':k,'lig':lig}
json.dump(res,open(out,'w'),ensure_ascii=False,separators=(',',':'))
