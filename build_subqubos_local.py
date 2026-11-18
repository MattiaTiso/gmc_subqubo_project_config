
#!/usr/bin/env python3
import argparse
import time
from pathlib import Path
from src.io_utils import load_config,resolve_project_path,copy_config,load_json,load_npz,save_json,save_npz,matrix_sha256,vector_sha256,validate_clusters, balanced_clusters
from src.subqubo import build_all_subqubos

p=argparse.ArgumentParser()
p.add_argument('--config',type=Path,required=True)
a=p.parse_args()

c,config_path=load_config(a.config,{'experiment','instance','clustering','subqubo_output'})
ins=c['instance']; clu=c['clustering']
out=c['subqubo_output']
instance_dir=resolve_project_path(ins['directory'])
cluster_dir=resolve_project_path(clu['directory'])
output_dir=resolve_project_path(out['directory'])
output_dir.mkdir(parents=True,exist_ok=True)
instance=load_json(instance_dir/ins['metadata_file'])
arrays=load_npz(instance_dir/ins['arrays_file'])
cluster_data=load_json(cluster_dir/clu['clusters_file'])
Q=arrays['Q']
x0=arrays['initial_solution']
if matrix_sha256(Q)!=instance['matrix_sha256'] or vector_sha256(x0)!=instance['initial_solution_sha256']: 
    raise RuntimeError('Local instance checksum mismatch')
if cluster_data['matrix_sha256']!=instance['matrix_sha256'] or cluster_data['initial_solution_sha256']!=instance['initial_solution_sha256']: 
    raise RuntimeError('Cluster result belongs to another Q or x0')
clusters=validate_clusters(cluster_data['clusters'],len(Q))
balancing_started=time.perf_counter()
bal_clusters=balanced_clusters(clusters, len(Q))
balancing_seconds=time.perf_counter()-balancing_started
build_started=time.perf_counter()
subs=build_all_subqubos(Q,bal_clusters,x0,instance['offset'])
build_seconds=time.perf_counter()-build_started
payload={'initial_solution':x0}
metadata=[]
for sub in subs:
    cid=sub['cluster_id']
    mk=f'Q_{cid}'
    vk=f'variables_{cid}'
    payload[mk]=sub['matrix']
    payload[vk]=sub['global_variables']
    metadata.append({'cluster_id':cid,'size':len(sub['global_variables']),'offset':sub['offset'],'matrix_key':mk,'variables_key':vk})
save_npz(output_dir/out['arrays_file'],**payload)
save_json(output_dir/out['metadata_file'],{'experiment_id':c['experiment']['id'],'matrix_sha256':instance['matrix_sha256'],'initial_solution_sha256':instance['initial_solution_sha256'],'k':len(bal_clusters),'clusters':bal_clusters,'subqubos':metadata,'timing':{'balancing_seconds':balancing_seconds,'build_seconds':build_seconds,'input_cluster_sizes':[len(cluster) for cluster in clusters],'balanced_cluster_sizes':[len(cluster) for cluster in bal_clusters]},'gmc_metadata':{'feature_view_order':cluster_data.get('feature_view_order'),'feature_view_shapes':cluster_data.get('feature_view_shapes'),'feature_generation_seconds':cluster_data.get('feature_generation_seconds'),'gmc_fit_wall_seconds':cluster_data.get('gmc_fit_wall_seconds'),'gmc_elapsed_seconds':cluster_data.get('gmc_elapsed_seconds'),'model_kwargs':cluster_data.get('model_kwargs')}})
copy_config(config_path,output_dir,f"subqubo_config_k{len(bal_clusters)}.json")
