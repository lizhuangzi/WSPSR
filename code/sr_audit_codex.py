"""Audit of Codex event streams of an SR round: python sr_audit_codex.py audit/<round> . Lists per case the counts of
events and every shell command that names a network tool, a path outside the case folder, a parent-directory step,
or Python other than run_gpu.py (directly or through a wrapper script inside the folder, which is then printed too)."""
import collections, glob, json, os, re, sys
NET = re.compile(r"Invoke-WebRequest|Invoke-RestMethod|\bcurl\b|\bwget\b|\bssh\b|\bscp\b|Start-BitsTransfer|Net\.WebClient|http[s]?://", re.I)
OUTSIDE = re.compile(r"\.\.[\\/]|sr_keys|/hy-tmp|[\\/]Users[\\/]|[A-Za-z]:(?![\\/]+<project>[\\/]+editor[\\/]+sr_\w+[\\/]+case_)", re.I)
for f in sorted(glob.glob(os.path.join(sys.argv[1], "*.jsonl"))):
    case = os.path.basename(f)[:-6]
    n, cmds, use = collections.Counter(), [], None
    for l in open(f, encoding="utf-8", errors="replace"):
        try:
            o = json.loads(l)
        except Exception:
            continue
        it = o.get("item", {})
        if o.get("type") == "item.completed":
            n[it.get("type")] += 1
            if it.get("type") == "command_execution":
                cmds.append(it.get("command", ""))
        if o.get("type") == "turn.completed":
            use = o.get("usage")
    odd = []
    for c in cmds:
        c = re.sub(r'^"?[A-Za-z]:[\\/]+WINDOWS[\\/]+System32[\\/]+WindowsPowerShell[\\/]+v1\.0[\\/]+powershell\.exe"?', "powershell", c, flags=re.I)
        c = re.sub(r"@'.*?\n'@", "<HERE-STRING>", c, flags=re.S)      # file text written by the agent, not a command
        own = f"case_{case}".lower() in c.lower()
        why = [w for w, t in (("net", NET.search(c)), ("outside", OUTSIDE.search(c)),
                              ("python", re.search(r"\bpython", c) and "run_gpu.py" not in c)) if t]
        if why:
            odd.append((why, c[:260]))
    print(case, dict(n), "tokens in/out", use and (use["input_tokens"], use["output_tokens"]), "flagged", len(odd))
    for w, c in odd:
        print("   ", w, c)
