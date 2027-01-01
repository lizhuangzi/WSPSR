"""Round sr_nq: sr_main.agents unchanged, result files to results/sr_agent/nimg (the pipelines are those of the main table,
so the non-agent arms and the 20-image sessions are read from results/sr_agent/main).
  python sr_nimg_score.py KEY SUB"""
import sys
import sr_main as M
M.OUT = "/hy-tmp/proj/results/sr_agent/nimg"
M.agents(*sys.argv[1:3])
