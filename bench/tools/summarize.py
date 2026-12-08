import json, sys, glob, statistics as st, re, os
def tl(d, ev):
    return dict(d["timeline"]).get(ev)
rows = {}
for tag in sys.argv[1:]:
    for f in sorted(glob.glob(f"bench/results/{tag}/*_r*/metrics.json")):
        tgt = os.path.basename(os.path.dirname(f)).rsplit("_r", 1)[0]
        d = json.load(open(f))
        tl_txt = open(os.path.join(os.path.dirname(f), "time_l.txt")).read()
        real = float(re.search(r"([\d.]+) real", tl_txt).group(1))
        fp = int(re.search(r"(\d+)\s+peak memory footprint", tl_txt).group(1)) / 2**30
        rows.setdefault((tag, tgt), []).append(dict(real=real, ps=d["phases"].get("predict_step", 0), load=d["phases"].get("load_checkpoint", 0),
            pre=(tl(d, "predict_step:start") or 0) - (tl(d, "trainer_predict:start") or 0),
            post=(tl(d, "trainer_predict:end") or 0) - (tl(d, "write_outputs:end") or 0),
            drv=d["peak_mps_driver_GiB"], fp=fp, exit=d["exit"]))
def fmt(v): return f"{st.median(v):6.1f} [{min(v):.1f}-{max(v):.1f}]"
print(f"{'tag':14s} {'target':14s} n  {'wall s':19s} {'predict_step':19s} {'ckpt load':19s} {'trainer->step':19s} {'teardown':19s} {'MPS drv GiB':12s} {'footprint GiB'}")
for (tag, tgt), r in rows.items():
    g = lambda k: [x[k] for x in r]
    print(f"{tag:14s} {tgt:14s} {len(r)}  {fmt(g('real'))} {fmt(g('ps'))} {fmt(g('load'))} {fmt(g('pre'))} {fmt(g('post'))} {max(g('drv')):6.2f}       {max(g('fp')):5.2f}  exits={set(g('exit'))}")
