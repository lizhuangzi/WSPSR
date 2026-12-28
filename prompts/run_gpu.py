"""run_gpu.py -- the only way to compute. Usage (from this folder):
  python -I run_gpu.py myscript.py     upload the script, run it on the GPU inside the case folder, wait, print its output
  python -I run_gpu.py --wait          wait again for a script that was not finished
  python -I run_gpu.py --status        budget used, calls so far, whether a script is queued or running
  python -I run_gpu.py --tail NAME     the stored output of script NAME so far
  python -I run_gpu.py --kill          stop the queued or running script (the time it ran is booked)
  python -I run_gpu.py --get PATH      copy one file (at most 20 MB) from the case folder to this folder
It hands the request to a relay through the folder `relay/` here and waits for the answer (up to 11 minutes).
"""
import json, os, sys, time
here = os.path.dirname(os.path.abspath(__file__))
d = os.path.join(here, "relay")
os.makedirs(d, exist_ok=True)
rid = f"{int(time.time() * 1000)}_{os.getpid()}"
tmp = os.path.join(d, f"req_{rid}.tmp")
json.dump(sys.argv[1:], open(tmp, "w"))
os.replace(tmp, os.path.join(d, f"req_{rid}.json"))
res, t0 = os.path.join(d, f"res_{rid}.txt"), time.time()
while not os.path.exists(res):
    if time.time() - t0 > 660:
        print("[no answer from the relay within 11 minutes; a started script keeps running: use --wait]")
        sys.exit(3)
    time.sleep(1.0)
sys.stdout.buffer.write(open(res, "rb").read())
