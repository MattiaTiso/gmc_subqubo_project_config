
#!/usr/bin/env python3
import argparse
from pathlib import Path
from src.io_utils import load_config,resolve_project_path,copy_config,load_json,load_npz,save_json,matrix_sha256,vector_sha256
from src.gmc_adapter import run_gmcgpu
p=argparse.ArgumentParser(); p.add_argument('--config',type=Path,required=True); a=p.parse_args()
c,config_path=load_config(a.config,{'experiment','input','gmc','output'}); inp=c['input']; g=c['gmc']; out=c['output']; input_dir=resolve_project_path(inp['directory']); output_dir=resolve_project_path(out['directory']); output_dir.mkdir(parents=True,exist_ok=True)
meta=load_json(input_dir/inp['metadata_file']); arrays=load_npz(input_dir/inp['arrays_file']); Q=arrays[inp['matrix_key']]; x0=arrays[inp['solution_key']]
if matrix_sha256(Q)!=meta['matrix_sha256'] or vector_sha256(x0)!=meta['initial_solution_sha256']: raise RuntimeError('GMC input checksum mismatch')
result=run_gmcgpu(Q,x0,g['k'],g['repository'],g['module'],g['class'],g.get('model_kwargs'))
save_json(output_dir/out['clusters_file'],{'experiment_id':c['experiment']['id'],'n':len(Q),'k':g['k'],'matrix_sha256':meta['matrix_sha256'],'initial_solution_sha256':meta['initial_solution_sha256'],**result})
copy_config(config_path,output_dir,f"gmc_config_k{g['k']}.json")
