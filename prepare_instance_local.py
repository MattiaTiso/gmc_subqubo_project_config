
#!/usr/bin/env python3
import argparse
from pathlib import Path
import networkx as nx
import numpy as np
from src.io_utils import load_config,resolve_project_path,copy_config,save_json,save_npz,matrix_sha256,vector_sha256,encode_mapping
from src.topology import acquire_qpu_instance_graph,build_mappings
from src.posiform import generate_posiform, qubo_density

p=argparse.ArgumentParser(); p.add_argument('--config',type=Path,required=True); a=p.parse_args()
c,config_path=load_config(a.config,{'experiment','qubo','dwave','output'}); q=c['qubo']; out=c['output']; output_dir=resolve_project_path(out['directory']); output_dir.mkdir(parents=True,exist_ok=True)
sampler=None
try:
    sampler,physical,topology=acquire_qpu_instance_graph(q['n'],q['instance_seed'],c['dwave'].get('solver_name'))
    l2p,p2l=build_mappings(physical); logical=nx.relabel_nodes(physical,p2l,copy=True); instance=generate_posiform(logical,q['instance_seed'])
    density=qubo_density(instance['Q'])
    x0=np.random.default_rng(q['initial_seed']).integers(0,2,q['n'],dtype=np.int8); qhash=matrix_sha256(instance['Q']); xhash=vector_sha256(x0)
    save_npz(output_dir/out['instance_arrays'],Q=instance['Q'],planted=instance['planted'],initial_solution=x0)
    save_npz(output_dir/out['gmc_input_arrays'],Q=instance['Q'],initial_solution=x0)
    save_json(output_dir/out['instance_metadata'],{'experiment_id':c['experiment']['id'],'n':q['n'],'instance_seed':q['instance_seed'],'initial_seed':q['initial_seed'],'matrix_sha256':qhash,'initial_solution_sha256':xhash,'offset':instance['offset'], 'density':density, 'topology_metadata':topology,'logical_to_physical':encode_mapping(l2p),'physical_to_logical':encode_mapping(p2l),'physical_edges':list(physical.edges),'clauses':instance['clauses']})
    save_json(output_dir/out['gmc_input_metadata'],{'experiment_id':c['experiment']['id'],'n':q['n'],'matrix_sha256':qhash,'initial_solution_sha256':xhash,'npz_file':out['gmc_input_arrays'],'matrix_key':'Q','solution_key':'initial_solution'})
    copy_config(config_path,output_dir,'qubo_config.json')
finally:
    if sampler is not None: sampler.close()
