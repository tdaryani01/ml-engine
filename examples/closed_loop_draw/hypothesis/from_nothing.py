"""She can name what she said the last time she heard each answer word. usage: HYP_DATA=<folder with the weights and skills> from_nothing.py SEED TOP
Same code for every task: answer words are whatever the world uses; nothing here knows what they mean."""
import sys, time, json, hashlib, numpy as np
here=str(__import__('pathlib').Path(__file__).resolve().parent)
sys.path[:0]=[here, here+'/..', here+'/../../..']
import math_world as M, loop as L
from skill_codec import assemble
from src.closed_loop import skills as S
M.GUESSES=None; M.SAFETY=300      # my numbers: safety stop 10000, 1600 warm-up games, 400 replays, checks up to 4000, 8 tries per situation, 300 rows
WARMUP, REPLAY, MAXCHECK, TRIES, ROWS = 1600, 400, 4000, 8, 300
seed=int(sys.argv[1]); TOP=int(sys.argv[2]); t0=time.time(); TRIES=20; ROUNDS=6; M.SAFETY=10000
# how the WORLD presents the number game: the range arrives as two things already heard. TOP is added to the upper end (0: as given).
def opening(tag, shown): return [(shown[0],'higher'),(str(int(shown[1])+TOP),'lower')] if tag=='number game' else []
def say(x): print(x, flush=True)
memory,pool=M.held_skills(__import__('os').environ['HYP_DATA']+f'/skills_fixed.npz'); run=M.skill_runner(memory)
# a replay is lost for certain once the trial's total cost passes the old total plus GAIN a game: stop there (cost only goes up)
import inspect, textwrap
src=textwrap.dedent(inspect.getsource(M.MathWorld.play))
def edit(a,b):
    global src; assert src.count(a)==1,a; src=src.replace(a,b)
edit("replay=False):", "replay=False, budget=None):")
edit("        if not len(rows):\n", "        if budget is not None and sum(g['cost'] for g in out) > budget:\n            return None\n        if not len(rows):\n")
ns={}; exec(src, M.__dict__, ns); M.MathWorld.play=ns["play"]
world=M.MathWorld(__import__('os').environ['HYP_DATA']+f'/untrained_seed{seed}.npz', seed)      # never played
F=L.Fillers(pool,run); two=[s for s,a in pool.items() if a==2]

def noticed(tag, shown, history):
    out=L.noticed(shown, history)
    for s,w in opening(tag, shown)+list(history): out["heard:"+w]=s
    return out
def situation(tag, shown, history): return tuple(sorted({w for _,w in opening(tag, shown)+list(history)}))
def speaker(hyp):
    def speak(tag, shown, history):
        f=hyp.get((tag, situation(tag, shown, history)))
        return None if f is None else F.value(f, noticed(tag, shown, history))
    return speak

def table(skill):
    t=F.tables.get(skill)
    if t is None: t=F.tables[skill]=np.full(L.SMALL**2,-3,np.int32)
    return t
def look(skill,x,y):
    ok=(x>=0)&(y>=0)&(x<L.SMALL)&(y<L.SMALL); at=np.where(ok,x.astype(np.int64)*L.SMALL+y,0); t=table(skill); got=t[at]
    miss=ok&(got==-3)
    if miss.any():
        for k in np.unique(at[miss]): t[k]=F._skill_id(skill,[int(k)//L.SMALL,int(k)%L.SMALL])
        got=t[at]
    return np.where(ok,got,-1)

def rows_of(games):
    """Every choice of these games, by the situation it was made in: {situation: [noticed values + what she said]}."""
    out={}
    for g in games:
        h=[]
        for t in g["turns"]:
            v=noticed(g["tag"], g["shown"], h); v["said"]=t[0]
            out.setdefault(situation(g["tag"], g["shown"], h), []).append(v); h.append((t[0],t[1]))
    return out

def ranked(rows, said):
    """Fillers of one situation, most often said in her good games first."""
    if len(rows)>ROWS: rows=[rows[i] for i in np.sort(np.random.default_rng(0).choice(len(rows),ROWS,replace=False))]
    names=sorted({k for v in rows for k in v if k!="said"})
    cols={n: np.array([F.id(v[n]) if n in v else -1 for v in rows], np.int64) for n in names+["said"]}
    g=L.Rows(cols, np.arange(len(rows))); gs=g.col("said"); consts=np.array([F.id(t) for t in said],np.int32)
    best, order, floor = [], 0, 0.02
    def keep(share, n, f):
        nonlocal order
        order+=1; best.append((share,n,order,f))
    for n in names: keep(float((g.col(n)==gs).mean()), 0, ("copy",n))
    for i in np.unique(gs): keep(float((gs==i).mean()), 0, ("say",F.texts[i]))
    inner, seen = [], set()
    for s in two:
        for a in names:
            for c in names:
                f=("do",s,(a,c)); v=F.column(f,g)
                keep(float((v==gs).mean()), 1, f)
                k=v.tobytes()
                if (v>=0).mean()>0.5 and k not in seen: seen.add(k); inner.append((f,v))
    cc=np.concatenate([np.tile(consts,(g.n,1)), np.stack([g.col(n) for n in names],1)],1)
    outs=[("say",t) for t in said]+names
    for s in two:
        for f,v in inner:
            x=np.broadcast_to(v[:,None],cc.shape)
            for swap in (False,True):
                share=((look(s,cc,x) if swap else look(s,x,cc))==gs[:,None]).mean(0)
                for j in np.flatnonzero(share>floor): keep(float(share[j]), 2, ("do",s,(outs[j],f) if swap else (f,outs[j])))
                if len(best)>400:
                    best.sort(key=lambda b:(-b[0],b[1],b[2])); del best[100:]; floor=max(floor,best[-1][0]-1e-9)
    best.sort(key=lambda b:(-b[0],b[1],b[2]))
    out, answers = [], set()
    for share,_,_,f in best:
        k=F.column(f,g).tobytes()
        if k not in answers: answers.add(k); out.append((share,f))
        if len(out)>=TRIES: break
    return out

def costs(games): return np.array([g["cost"] for g in games],float)

HYP, ideas = {}, 0
before_of = {}
for tag in ("number game","take-away"):
    for rnd in range(1,ROUNDS+1):
        # her record is her OWN play, with whatever she holds by now
        record=world.play(world.new_cases(tag,WARMUP), speaker(HYP))
        draw=[g for i,g in enumerate(record) if i%4<2]; replay=[g["case"] for i,g in enumerate(record) if i%4==3][-REPLAY:]
        med=np.median(costs(draw)); good=[g for g in draw if g["cost"]<med] or draw
        by_good, by_all = rows_of(good), rows_of(draw)
        said=sorted({t[0] for g in draw for t in g["turns"]})
        say(f"\n[{tag}] round {rnd}: {WARMUP} games of her own: middle {np.median(costs(record))+1:.0f} guesses, mean {costs(record).mean()+1:.1f}, unfinished at 10000: {sum(not g['solved'] for g in record)}; games played so far {world.new_games}")
        changed=False
        for sit in sorted(by_good, key=lambda s:-len(by_all[s])):
            if len(by_good[sit])<L.MIN_FIT: continue
            cands=ranked(by_good[sit], said)
            say(f"[{tag}] heard {list(sit)} ({len(by_good[sit])} good choices), most often said: " + " | ".join(f"{s:.3f} {L.show(f)}" for s,f in cands[:6]) + f"   ({time.time()-t0:.0f}s)")
            harmless=None
            for share,f in cands:
                if HYP.get((tag,sit))==f: continue
                ideas+=1; trial={**HYP, (tag,sit):f}
                key=(tag, rnd, tuple(sorted(HYP.items())))
                if key not in before_of: before_of[key]=costs(world.play(replay, speaker(HYP), replay=True))
                before=before_of[key]
                after=world.play(replay, speaker(trial), replay=True, budget=before.sum()+L.GAIN*len(replay))
                if after is None: say(f"  idea {ideas}: {L.show(f)} -> put aside, replay worse than -{L.GAIN} (stopped once lost)   ({time.time()-t0:.0f}s)"); continue
                rg=float((before-costs(after)).mean())
                if rg < -L.GAIN: say(f"  idea {ideas}: {L.show(f)} -> put aside, replay {rg:+.2f}"); continue
                diffs, verdict, alpha = [], "play on", L.ALPHA/(ideas*(ideas+1))
                while verdict=="play on" and len(diffs)<MAXCHECK:
                    cases=world.new_cases(tag,100)
                    a=costs(world.play(cases, speaker(trial))); b=costs(world.play(cases, speaker(HYP), replay=True))
                    for d in b-a:
                        diffs.append(float(d)); verdict=L.decide(diffs, alpha)
                        if verdict!="play on": break
                mean,r=L.bound(diffs,alpha)
                say(f"  idea {ideas}: {L.show(f)} -> {len(diffs)} new games, gain {mean:+.2f} ({mean-r:+.2f} to {mean+r:+.2f}), replay {rg:+.2f}: {'HELD (it pays)' if verdict=='accept' else 'not held'}   ({time.time()-t0:.0f}s, games so far {world.new_games})")
                if verdict=="accept": HYP[(tag,sit)]=f; changed=True; break
                if harmless is None and mean-r > -L.GAIN: harmless=(f,mean,r)
            else:
                if harmless and (tag,sit) not in HYP:
                    HYP[(tag,sit)]=harmless[0]; changed=True; say(f"  KEPT as a habit that does no harm (none paid): {L.show(harmless[0])}  {harmless[1]:+.2f}")
        if not changed: say(f"[{tag}] round {rnd} changed nothing; stopping this task"); break

def used(f, out):
    if f[0]=="copy": out.add(f[1])
    elif f[0]=="do":
        for n in f[2]:
            if isinstance(n,str): out.add(n)
            else: used(n,out)
    return out

def compile_skill(tag, hyp):
    """What she holds as her own skill lines. She is handed the things she can notice (among them what she recalls saying at each answer word)."""
    entries={sit:f for (t,sit),f in hyp.items() if t==tag}
    words=sorted({w for sit in entries for w in sit})
    names=sorted(set().union(*[used(f,set()) for f in entries.values()]) | {"heard:"+w for w in words})
    slot={n:n.replace("heard:","at_") for n in names}
    slots=["tag"]+[slot[n] for n in names]+["out","p","q","u","v","w"]
    lines=[]
    for k,(sit,f) in enumerate(sorted(entries.items())):
        miss=f"next{k}"
        lines.append(["if_equal","tag",tag,len(lines)+2]); lines.append(["if_equal","out","[out]",miss])
        for w in words:
            s=slot["heard:"+w]
            if w in sit: lines.append(["if_empty",s,miss])
            else: lines.append(["if_empty",s,len(lines)+2]); lines.append(["if_equal","out","[out]",miss])
        def work(f, dst, spare):
            if f[0]=="say": lines.append(["set",dst,f[1]])
            elif f[0]=="copy": lines.append(["set",dst,""]); lines.append(["put",slot[f[1]],dst,"back"]); lines.append(["if_empty",dst,"end"])
            else:
                args, rest = [], list(spare)
                for n in f[2]:
                    a=rest.pop(0)
                    work(("copy",n) if isinstance(n,str) else n, a, rest); args.append(a)
                lines.append(["do",f[1],[[a,i] for i,a in enumerate(args)],dst]); lines.append(["if_empty",dst,"end"])
        work(f,"out",["p","q","u","v","w"])
        lines.append(["stop","out"])
        lines.append(miss)
    lines.append("end"); lines.append(["set","out",""]); lines.append(["stop","out"])
    labels, clean = {}, []
    for ln in lines:
        if isinstance(ln,str): labels[ln]=len(clean)
        else: clean.append(ln)
    # jumps written as numbers counted the marks; renumber them
    at=[i for i,ln in enumerate(lines) if not isinstance(ln,str)]
    for ln in clean:
        if ln[0] in ("if_equal","if_empty"):
            t=ln[-1]
            ln[-1]=labels[t] if isinstance(t,str) else sum(1 for i in at if i<t)
    return {"slots":slots,"lines":clean}, names

def skill_speaker(name, tag_of, names):
    def speak(tag, shown, history):
        if tag!=tag_of: return None
        v=noticed(tag, shown, history)
        rep=S.step_on(memory, S.start(name, [tag]+[v.get(n,"") for n in names]))
        return rep.get("value") if rep["state"]=="done" else None
    return speak

say(f"\n== HELD: {ideas} ideas tried")
written={}
for tag in ("number game","take-away"):
    mine={s:f for (t,s),f in HYP.items() if t==tag}
    for s,f in mine.items(): say(f"   [{tag}] heard {list(s)}: {L.show(f)}")
    if not mine: say(f"   [{tag}] nothing"); continue
    spec,names=compile_skill(tag,HYP); name="n"+hashlib.sha256(json.dumps(spec).encode()).hexdigest()[:8]
    assert memory.learn(name, assemble(spec)), memory.refused
    cases=world.new_cases(tag,200)
    a=world.play(cases,speaker(HYP),replay=True); b=world.play(cases,skill_speaker(name,tag,names),replay=True)
    same=sum([t[:3] for t in x["turns"]]==[t[:3] for t in y["turns"]] for x,y in zip(a,b))
    say(f"   written into her memory on the copy as skill {name}; handed {names}; plays the same as what she held in {same} of 200 games\n   lines: {json.dumps(spec['lines'])}")
    written[tag]=(name,names)
for who,w in (("her own untrained weights in the holes",world),):
    for tag,lo,hi in (("number game",0,50),("number game",20,80),("number game",0,100),("take-away",None,None)):
        cases=w.test_cases(tag,2000,lo,hi)
        for label,sp in [("without",lambda *a: None)]+([("with",skill_speaker(written[tag][0],tag,written[tag][1]))] if tag in written else []):
            g=w.play(cases,sp,replay=True); c=costs(g)+1
            say(f"  TEST {who} | {tag} {'' if lo is None else f'{lo}-{hi}'} {label:7s}: mean {c.mean():.2f} guesses, middle {np.median(c):.0f}, unfinished at 10000: {100*np.mean([not x['solved'] for x in g]):.2f}%  ({time.time()-t0:.0f}s)")
say(f"kept-back guard: {M.CHECKED}\nDONE")
