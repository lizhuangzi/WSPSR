"""Token use and wall time of the Astra sessions, from the stored Codex transcripts (usage of the turn.completed events,
.start/.end time stamps). Nothing an agent wrote is read.
  python sr_tokens.py audit/sr_mq KEY26.json      main round, the 26 scored sessions
  python sr_tokens.py audit/sr_an audit/sr_an2 audit/sr_an3     ablation sessions (all transcripts in the folders)"""
import json, os, sys, glob
args = sys.argv[1:]; keys = None
if args[-1].endswith(".json"): keys = set(json.load(open(args[-1]))); args = args[:-1]
rows = []
for d in args:
    for f in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
        c = os.path.basename(f)[:-6]
        if keys is not None and c not in keys: continue
        u = dict(input_tokens=0, cached_input_tokens=0, output_tokens=0); n = 0
        for l in open(f, encoding="utf-8", errors="replace"):
            if '"turn.completed"' in l:
                try: e = json.loads(l)
                except Exception: continue
                if e.get("type") == "turn.completed":
                    n += 1
                    for k in u: u[k] += e["usage"].get(k, 0)
        t = None
        try:
            t = int(open(f[:-6] + ".end").read().split()[-1]) - int(open(f[:-6] + ".start").read().split()[0])
        except Exception: pass
        rows.append((os.path.basename(d), c, n, u, t))
print(f"{'round':8s} {'case':5s} turns  input(M) cached(M) output(M)  hours")
for r, c, n, u, t in rows:
    print(f"{r:8s} {c:5s} {n:5d} {u['input_tokens']/1e6:9.2f} {u['cached_input_tokens']/1e6:9.2f} {u['output_tokens']/1e6:9.3f}  {'' if t is None else f'{t/3600:5.2f}'}")
N = len(rows); I = sum(r[3]["input_tokens"] for r in rows); Cc = sum(r[3]["cached_input_tokens"] for r in rows); O = sum(r[3]["output_tokens"] for r in rows)
ts = sorted(r[4] for r in rows if r[4] is not None); ins = sorted(r[3]["input_tokens"] for r in rows)
print(f"sessions {N} | no turn.completed: {[r[1] for r in rows if r[2] == 0]}")
print(f"input total {I/1e6:.1f} M, cached {100*Cc/max(I,1):.1f}%, output {O/1e6:.2f} M | input per session mean {I/N/1e6:.1f} M, median {ins[N//2]/1e6:.1f}, min {ins[0]/1e6:.1f}, max {ins[-1]/1e6:.1f}")
if ts: print(f"wall time h: mean {sum(ts)/len(ts)/3600:.2f}, median {ts[len(ts)//2]/3600:.2f}, min {ts[0]/3600:.2f}, max {ts[-1]/3600:.2f} ({len(ts)} with time stamps)")
