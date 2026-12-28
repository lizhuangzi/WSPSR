"""Census: did a session change its diagnosis file after it had used it? From the stored Codex transcripts of the scored
sessions (commands only; nothing an agent said is read). Definitions (fixed in protocol_log.md 2026-12-26 before the run):
  W  = a completed command (exit code 0) that writes degrade.py: Set-Content / Out-File / Add-Content / WriteAllText /
       write_text with degrade.py as the target;
  G  = a completed command `python -I run_gpu.py NAME.py` (a GPU job; not --status / --wait / --tail / --get).
  A session "revised its diagnosis" if a W comes after the first G that follows the first W; "and ran again" if a G follows
  that later W.
  python code/sr_revise.py audit/sr_mq KEY.json"""
import json, os, re, sys, collections
d, keyf = sys.argv[1:3]; key = json.load(open(keyf))
WR = re.compile(r"(Set-Content|Out-File|Add-Content)[^\n|;]*degrade\.py|WriteAllText\([^)\n]*degrade\.py|degrade\.py['\"]?\)?\.write_text", re.I)
GR = re.compile(r"run_gpu\.py\s+(?!--)([\w./\\-]+\.py)")
rows = []
for c in sorted(key):
    ev = []
    for l in open(os.path.join(d, c + ".jsonl"), encoding="utf-8", errors="replace"):
        if '"item.completed"' not in l or '"command_execution"' not in l: continue
        try: it = json.loads(l)["item"]
        except Exception: continue
        if it.get("exit_code") != 0: continue
        cmd = it["command"]
        if WR.search(cmd): ev.append("W")
        m = GR.search(cmd)
        if m: ev.append("G")
    s = "".join(ev); w1 = s.find("W"); g1 = s.find("G", w1) if w1 >= 0 else -1
    later = s[g1:].count("W") if g1 >= 0 else 0
    lastw = s.rfind("W"); again = later > 0 and "G" in s[lastw:]
    rows.append((c, key[c].split(":", 1)[1], s.count("W"), s.count("G"), later, again)); print("%s %-20s W=%2d G=%3d W after first use=%2d ran again=%s  %s" % (rows[-1] + (s[:70],)))
print("sessions:", len(rows), "| no W found:", sum(r[2] == 0 for r in rows), "| revised after first use:", sum(r[4] > 0 for r in rows), "| of these ran a GPU job afterwards:", sum(r[5] for r in rows))
by = collections.defaultdict(list)
for r in rows: by[r[1]].append(r[4] > 0)
print("per pipeline (revised / sessions):", {k: "%d/%d" % (sum(v), len(v)) for k, v in sorted(by.items())})
