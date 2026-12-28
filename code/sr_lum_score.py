"""Round sr_lq: the scoring commands of sr_main.py and sr_cdformer.py on the four pipelines of sr_lum_conds, unchanged
otherwise; result files go to results/sr_agent/lum. Test numbers are written to the files only.
  python sr_lum_score.py blind | base | cdf | agents KEY SUB"""
import sys
import sr_main as M
import sr_lum_conds as LC
M.OUT = "/hy-tmp/proj/results/sr_agent/lum"
M.MC = LC
c = sys.argv[1]
if c == "cdf":
    import sr_cdformer as CD
    CD.MC = LC
    CD.run()
else:
    dict(blind=M.blind, base=M.base, agents=M.agents)[c](*sys.argv[2:])
