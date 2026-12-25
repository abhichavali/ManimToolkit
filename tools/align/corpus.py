"""Real narration (texts of LTK's cached clips) spoken by several voices: audio from ptts, attention from the replica."""
import glob, json, os, re, random, pickle, time, sys
os.environ.setdefault("VECLIB_MAXIMUM_THREADS","2")
from mimi import *
import ptts
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),"..",".."))
from ltk import voice as V
P=os.environ.get("PHONON", "phonon") + "/"
texts=set()
for f in glob.glob(os.path.expanduser("~/.cache/ltk/voice/*.json")):
    texts.add(json.load(open(f))["text"])
texts=sorted(t for t in texts if 40<len(t)<400); random.Random(5).shuffle(texts); print(len(texts))
def sents(t):
    toks=V._tokens(t)
    for ix in V._chunks(toks,limit=170,hard=230): yield V._script([toks[i] for i in ix])[0].replace(":",",").replace(";",",")
S=[s for t in texts for s in sents(t)]
print(len(S), S[:4])
json.dump(S,open("sents.json","w"))
if len(sys.argv)>1:
    voices=[json.loads(l) for l in open(P+"voices/voices.jsonl")]; F={v["name"]:P+"voices/"+v["filename"] for v in voices if v["language"]=="en"}
    ptts.set_num_threads(2); m=ptts.TTS(P+"model",lang="none",device="cpu")
    W=safetensors(P+"model/model.safetensors"); lm=LM(W); tok=Tok(P+"model/tokenizer.json"); out=[]; bad=0; k=0; t0=time.time(); ta=tb=0
    for name in ["Harper","Spencer","Hugh","Hadley","Preston","Everly","Edwin","Miles"]:
        m.add_voice(name,F[name]); vo=lm.voice(safetensors(F[name])["speaker_wavs"][0].T)
        for s in S[k:k+int(sys.argv[1])]:
            t=time.time(); a=m.synth(s,voice=name,seed=1); ta+=time.time()-t; T=tok(s); ids=[i for x in T for _,i in x]
            if len(ids)>50 and re.search(r"[.!?]\s",s): continue
            t=time.time(); lat,A,E=lm.run(vo,ids,Normal(1,0.3),len(s.split())); tb+=time.time()-t
            ok=len(a)==1920*len(lat); bad+=not ok
            if not ok: print("MISMATCH",name,len(a)/1920,len(lat),len(ids),s)
            out.append(dict(voice=name,text=s,wav=(a*32767).astype("<i2"),att=A[:,2,1],pieces=[[p for p,_ in x] for x in T],ok=ok))
        k+=int(sys.argv[1])
    pickle.dump(out,open("corpus.pkl","wb")); sec=sum(len(o["wav"]) for o in out)/24000
    print(len(out),"clips",round(sec),"s; mismatches",bad,"ptts s",round(ta,1),"replica s",round(tb,1))
