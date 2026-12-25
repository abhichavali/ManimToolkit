import glob, json, os, re, random, pickle, time, sys, io, tokenize, ast
os.environ.setdefault("VECLIB_MAXIMUM_THREADS","2")
from rep import *; from feats import feats
import ptts
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),"..",".."))
from ltk import voice as V
import warnings; warnings.simplefilter("ignore")
P=os.environ.get("PHONON", "phonon") + "/"
S=json.load(open("sents.json")); rnd=random.Random(11)
SP=os.path.dirname(os.path.dirname(__import__("numpy").__file__)) + "/"
doc=set()
for pkg in ("scipy/stats","scipy/signal","scipy/optimize","scipy/spatial","sympy/geometry","sympy/physics","sympy/stats","sympy/combinatorics","numpy/random","numpy/linalg"):
    for f in glob.glob(SP+pkg+"/**/*.py",recursive=True):
        try: t=ast.parse(open(f).read())
        except Exception: continue
        for n in ast.walk(t):
            if isinstance(n,(ast.FunctionDef,ast.ClassDef,ast.Module)):
                d=ast.get_docstring(n) or ""
                for s in re.split(r"(?<=[.])\s+",re.sub(r"\s+"," ",d)):
                    if re.fullmatch(r"[A-Z][a-z]+( [A-Za-z][a-z']*,?){6,24}\.",s): doc.add(s)
doc=sorted(doc); rnd.shuffle(doc); print("doc sentences",len(doc),doc[:3],flush=True)
tok=Tok(P+"model/tokenizer.json")
def ok(s): return sum(len(w) for w in tok(s))<=50 or not re.search(r"[.!?]\s",s)
def clean(s):
    o=[x for x in V._tokens(s)]; return V._script(o)[0].replace(":",",").replace(";",",")
todo=[("n",s) for s in S if ok(s)]+[("d",clean(s)) for s in doc[:1700]]
todo=[x for x in todo if ok(x[1])]; rnd.shuffle(todo); print(len(todo),flush=True)
voices=[json.loads(l) for l in open(P+"voices/voices.jsonl")]; F={v["name"]:P+"voices/"+v["filename"] for v in voices if v["language"]=="en"}
names=[v["name"] for v in voices if v["language"]=="en" and v["gender"]]; print(len(names),flush=True)
ptts.set_num_threads(2); m=ptts.TTS(P+"model",lang="none",device="cpu"); lm=LM(safetensors(P+"model/model.safetensors")); os.makedirs("train",exist_ok=True)
i0=int(sys.argv[1]); chunk=100
for b in range(i0,min(len(todo),int(sys.argv[2])),chunk):
    fn=f"train/{b:05d}.pkl"
    if os.path.exists(fn): continue
    name=names[(b//chunk)%len(names)]; m.add_voice(name,F[name]); vo=lm.voice(safetensors(F[name])["speaker_wavs"][0].T); out=[]; bad=0
    for j,(kind,s) in enumerate(todo[b:b+chunk]):
        seed=1+(b+j)%3; a=m.synth(s,voice=name,seed=seed); T=tok(s); ids=[i for x in T for _,i in x]
        lat,A,E=lm.run(vo,ids,Normal(seed,0.3),len(s.split()))
        if len(a)!=1920*len(lat): bad+=1; continue
        out.append(dict(voice=name,kind=kind,text=s,seed=seed,x=feats(a).astype(np.float16),att=A[:,2,1].astype(np.float16),pieces=[[p for p,_ in x] for x in T]))
    pickle.dump(out,open(fn,"wb")); print(b,name,len(out),"bad",bad,flush=True)
