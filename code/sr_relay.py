"""Relay for solver agents whose sandbox cannot reach the GPU machine (Codex). Run by the experimenter, outside the sandbox:
  python sr_relay.py <round folder with case_*/> <folder with the real run_<case>.sh, outside the case folders>
Takes requests written by run_gpu.py (case/relay/req_*.json), checks the arguments, runs the real run_gpu script from
the case folder and writes the answer. Every request is appended to <real folder>/relay.log. Stop: create <real folder>/STOP.
"""
import glob, json, os, re, subprocess, sys, threading, time
ROUND, REAL = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
NAME = re.compile(r"^[A-Za-z0-9_.-]+\.py$")
PATHOK = re.compile(r"^[A-Za-z0-9_./-]+$")
lock, busy = threading.Lock(), set()


def ok(a):
    if len(a) == 1 and NAME.match(a[0]):
        return True
    if a in (["--wait"], ["--status"], ["--kill"]):
        return True
    if len(a) == 2 and a[0] == "--tail" and NAME.match(a[1]):
        return True
    return len(a) == 2 and a[0] == "--get" and PATHOK.match(a[1]) and ".." not in a[1] and not a[1].startswith("/")


def serve(case, req):
    d = os.path.dirname(req)
    rid = os.path.basename(req)[4:-5]
    try:
        a = json.load(open(req))
        a = a if isinstance(a, list) and all(isinstance(x, str) for x in a) else None
    except Exception:
        a = None
    if a is None or not ok(a):
        out = b"[request refused: see the usage text at the top of run_gpu.py]\n"
    else:
        p = subprocess.run(["sh", os.path.join(REAL, f"run_{case}.sh")] + a, cwd=os.path.join(ROUND, "case_" + case),
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        out = p.stdout
    with lock:
        open(os.path.join(REAL, "relay.log"), "a").write(f"{time.strftime('%H:%M:%S')} {case} {json.dumps(a)} {len(out)}\n")
    open(os.path.join(d, f"res_{rid}.tmp"), "wb").write(out)
    os.replace(os.path.join(d, f"res_{rid}.tmp"), os.path.join(d, f"res_{rid}.txt"))
    os.replace(req, req + ".done")
    with lock:
        busy.discard(req)


while not os.path.exists(os.path.join(REAL, "STOP")):
    for req in glob.glob(os.path.join(ROUND, "case_*", "relay", "req_*.json")):
        case = os.path.basename(os.path.dirname(os.path.dirname(req)))[5:]
        with lock:
            if req in busy:
                continue
            busy.add(req)
        threading.Thread(target=serve, args=(case, req), daemon=True).start()
    time.sleep(0.5)
