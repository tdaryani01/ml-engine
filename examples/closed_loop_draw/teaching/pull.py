import json,re,sys
from pathlib import Path
from examples.closed_loop_draw import fresh_window as F, names_window as W
F.bootstrap_im2col_gemm_runtime()
st=Path(sys.argv[1]); t=W.Talk(json.loads((st/"session.json").read_text()), st, json.loads((st/"stall_gap.json").read_text()), lambda *a: None)
FORMS=["what is {} usually?","what kind of thing is {}?","what does {} mean?","what means the same as {}?"]
pats=[re.compile("^"+re.escape(f).replace(r"\{\}",r"([a-z]+)")+"$") for f in FORMS]
asked={q for q,_ in t.held()}
for line in (st/"chat.log").read_text(errors="ignore").splitlines():
    if line.startswith("You\t"): asked.add(line.split("\t",1)[1].strip().lower())
words={m[1] for q in asked for p in pats for m in [p.match(q)] if m}
facts=[]
for i,f in enumerate(FORMS):
    for w in sorted(words):
        q=f.format(w)
        r=t._reply(q) if t._known(q) else t.skills.fact(q)
        if r is None: r=t.found.get(q)      # not the walked paths: going through all of them for every miss is what took too long
        if r is None: continue
        r=[x for x in re.findall(r"[a-z]+",r.lower()) if x not in ("nothing","yes","no")]
        if r: facts.append([i,w,r])
(st.parent/"real_facts.json").write_text(json.dumps({"forms":FORMS,"facts":facts}))
import collections
print("facts",len(facts),"| per form",sorted(collections.Counter(i for i,_,_ in facts).items()),"| things",len({w for _,w,_ in facts}))
print("ladder:",[(FORMS[i].format(w),r) for i,w,r in facts if w=="ladder"])
