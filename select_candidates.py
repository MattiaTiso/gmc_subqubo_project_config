#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
KEYS=["n","topology","k","average_cluster_size","method","solver_type"]
def args():
 p=argparse.ArgumentParser(); p.add_argument('--aggregate-csv',type=Path,required=True); p.add_argument('--tests-csv',type=Path,required=True); p.add_argument('--output-csv',type=Path,required=True); p.add_argument('--solver-type',choices=('dwave','neal','exact')); p.add_argument('--min-instances',type=int,default=5); p.add_argument('--alpha',type=float,default=.05); return p.parse_args()
def main():
 a=args(); x=pd.read_csv(a.aggregate_csv).merge(pd.read_csv(a.tests_csv),on=KEYS,validate='one_to_one',suffixes=('','_test'))
 if a.solver_type: x=x[x.solver_type==a.solver_type]
 if x.empty: raise ValueError('No candidates after filtering')
 ratio=np.clip(x.quality_ratio_median.to_numpy(float),1e-12,None); sig=((x.difference_ci_lower>0)&(x.wilcoxon_p_adjusted_bh<a.alpha)).astype(float)
 x['candidate_score']=.4*np.maximum(0,-np.log10(ratio))+.35*x.fraction_improved+.15*sig+.1*x.exact_solution_rate
 enough=x.n_instances>=a.min_instances; beneficial=(x.quality_ratio_median<1)&(x.quality_difference_median>0)
 x['candidate_class']=np.select([enough&beneficial&(x.fraction_improved>=.8)&(sig==1),enough&beneficial&(x.fraction_improved>=.7),beneficial],['strong','promising','uncertain'],default='not_recommended')
 rank={'strong':0,'promising':1,'uncertain':2,'not_recommended':3}; x['_rank']=x.candidate_class.map(rank); x=x.sort_values(['solver_type','n','_rank','candidate_score'],ascending=[True,True,True,False]).drop(columns='_rank')
 a.output_csv.parent.mkdir(parents=True,exist_ok=True); x.to_csv(a.output_csv,index=False); print(f'Wrote {len(x)} candidates to {a.output_csv}'); return 0
if __name__=='__main__': raise SystemExit(main())
