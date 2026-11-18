#!/usr/bin/env python3
"""Plot seed-aggregated GMC metrics with interquartile bands."""
from __future__ import annotations
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PLOTS = [
("k","method_quality_median","method_quality_q25","method_quality_q75","Quality vs k","Quality","quality_vs_k"),
("k","method_energy_gap_median",None,None,"Energy gap vs k","Energy gap","energy_gap_vs_k"),
("k","method_hamming_median",None,None,"Normalized Hamming distance vs k","Normalized Hamming distance","hamming_vs_k"),
("k","improvement_index_median","improvement_index_q25","improvement_index_q75","Improvement index vs k","Improvement index (%)","improvement_index_vs_k"),
("k","quality_ratio_median","quality_ratio_q25","quality_ratio_q75","GMC/random quality ratio vs k","Quality ratio","quality_ratio_vs_k"),
("average_cluster_size","method_quality_median","method_quality_q25","method_quality_q75","Quality vs average cluster size","Quality","quality_vs_cluster_size"),
("average_cluster_size","quality_ratio_median","quality_ratio_q25","quality_ratio_q75","GMC/random quality ratio vs average cluster size","Quality ratio","quality_ratio_vs_cluster_size"),
("average_cluster_size","fraction_improved",None,None,"Fraction improved vs average cluster size","Fraction improved","fraction_improved_vs_cluster_size"),
]

def parse_args():
 p=argparse.ArgumentParser(description="Plot aggregated GMC statistics")
 p.add_argument("--input-csv",type=Path,required=True); p.add_argument("--output-dir",type=Path,required=True)
 p.add_argument("--method",action="append",choices=("balanced","unbalanced")); p.add_argument("--topology",action="append")
 p.add_argument("--solver-type",action="append",choices=("dwave","neal","exact"))
 p.add_argument("--format",choices=("png","pdf","svg"),default="png"); p.add_argument("--dpi",type=int,default=300)
 p.add_argument("--show",action="store_true"); p.add_argument("--quality-linthresh",type=float,default=1e-5)
 p.add_argument("--improvement-linthresh",type=float,default=25.0)
 p.add_argument("--timing-csv",type=Path,help="Optional timing_by_configuration.csv for the Pareto plot")
 return p.parse_args()

def plot_one(data, definition, output, args):
 x,y,lo,hi,title,ylabel,_=definition; fig,ax=plt.subplots(figsize=(8.5,5.5))
 colors={n:plt.get_cmap("tab10")(i%10) for i,n in enumerate(sorted(data.n.unique()))}
 styles={"balanced":"-","unbalanced":"--"}; markers={"balanced":"o","unbalanced":"s"}
 for (n,method,solver_type),g in data.groupby(["n","method","solver_type"],sort=True):
  g=g.sort_values(x); xv=g[x].to_numpy(float); yv=g[y].to_numpy(float)
  ax.plot(xv,yv,color=colors[n],linestyle=styles.get(method,"-"),marker=markers.get(method,"o"),label=f"n={n}, {method}, {solver_type}")
  if lo and hi: ax.fill_between(xv,g[lo].to_numpy(float),g[hi].to_numpy(float),color=colors[n],alpha=.18)
 ax.set_xscale("log",base=2); ax.set_xlabel("Number of clusters k" if x=="k" else "Average cluster size n/k")
 ax.set_ylabel(ylabel); ax.set_title(title); ax.grid(True,which="both",alpha=.3)
 if y=="method_quality_median": ax.set_yscale("symlog",linthresh=args.quality_linthresh,base=10)
 elif y=="method_energy_gap_median" and (data[y]==0).any():
  positive=data.loc[data[y]>0,y]; threshold=max(float(positive.min())/10,1e-12) if len(positive) else 1e-12
  ax.set_yscale("symlog",linthresh=threshold,base=10)
 elif y=="improvement_index_median": ax.axhline(0,color="black",linewidth=.9,linestyle=":")
 elif y=="quality_ratio_median": ax.set_yscale("log",base=10); ax.axhline(1,color="black",linewidth=.9,linestyle=":")
 elif y=="fraction_improved": ax.set_ylim(-.02,1.02); ax.axhline(.5,color="black",linewidth=.9,linestyle=":")
 ax.legend(); fig.tight_layout(); output.parent.mkdir(parents=True,exist_ok=True); fig.savefig(output,dpi=args.dpi,bbox_inches="tight")
 if args.show: plt.show()
 plt.close(fig)

def plot_pareto(quality, timing, output, args):
 """Plot median quality against median end-to-end time for each configuration."""
 # analyze_baseline.py labels the GMC rows "balanced"/"unbalanced", while the
 # timing CSV uses "gmc"/"random". Normalize before merging.
 quality = quality.copy()
 quality["method"] = quality["method"].replace(
  {"balanced": "gmc", "unbalanced": "gmc"})
 merged = quality.merge(
  timing[["experiment_id", "k", "method", "solver_type",
          "t_e2e_median", "t_e2e_q25", "t_e2e_q75"]],
  on=["experiment_id", "k", "method", "solver_type"], how="inner")
 merged = merged[np.isfinite(merged.t_e2e_median) & np.isfinite(merged.method_quality_median)]
 if merged.empty:
  print("Skipping Pareto plot: no configuration has both quality and timing")
  return
 fig, ax = plt.subplots(figsize=(8.5, 5.5))
 colors = {n: plt.get_cmap("tab10")(i % 10) for i, n in enumerate(sorted(merged.n.unique()))}
 styles = {"gmc": "-", "random": "--"}
 markers = {"gmc": "o", "random": "s"}
 for (n, method), group in merged.groupby(["n", "method"], sort=True):
  group = group.sort_values("t_e2e_median")
  ax.errorbar(
   group.t_e2e_median.to_numpy(float), group.method_quality_median.to_numpy(float),
   xerr=[group.t_e2e_median.to_numpy(float) - group.t_e2e_q25.to_numpy(float),
         group.t_e2e_q75.to_numpy(float) - group.t_e2e_median.to_numpy(float)],
   color=colors[n], linestyle=styles.get(method, "-"), marker=markers.get(method, "o"),
   capsize=3, label=f"n={n}, {method}")
  for _, row in group.iterrows():
   ax.annotate(f"k={int(row.k)}", (row.t_e2e_median, row.method_quality_median),
               textcoords="offset points", xytext=(4, 4), fontsize=7)
 ax.set_xscale("log", base=10)
 ax.set_yscale("symlog", linthresh=args.quality_linthresh, base=10)
 ax.set_xlabel("End-to-end time (s, median)")
 ax.set_ylabel("Quality (median)")
 ax.set_title("Quality vs end-to-end time")
 ax.grid(True, which="both", alpha=.3)
 ax.legend()
 fig.tight_layout(); output.parent.mkdir(parents=True, exist_ok=True)
 fig.savefig(output, dpi=args.dpi, bbox_inches="tight")
 if args.show: plt.show()
 plt.close(fig)


def main():
 args=parse_args(); data=pd.read_csv(args.input_csv)
 required={"n","method","topology","solver_type"}
 for d in PLOTS: required.update(c for c in d[:4] if c)
 missing=sorted(required-set(data.columns))
 if missing: raise ValueError(f"Missing columns: {missing}")
 if args.method: data=data[data.method.isin(args.method)]
 if args.topology: data=data[data.topology.isin(args.topology)]
 if args.solver_type: data=data[data.solver_type.isin(args.solver_type)]
 if data.empty: raise ValueError("No rows remain after filtering")
 for d in PLOTS:
  output=args.output_dir/f"{d[-1]}.{args.format}"; plot_one(data,d,output,args); print(f"Created: {output}")
 if args.timing_csv:
  timing=pd.read_csv(args.timing_csv)
  if args.solver_type: timing=timing[timing.solver_type.isin(args.solver_type)]
  output=args.output_dir/f"quality_vs_e2e_time.{args.format}"
  plot_pareto(data,timing,output,args); print(f"Created: {output}")
 return 0
if __name__=="__main__": raise SystemExit(main())
