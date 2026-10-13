
from __future__ import annotations
import importlib,sys,time
from pathlib import Path
import numpy as np
from .io_utils import validate_clusters


def import_symbol(repository_path,module_name,symbol_name):
    repository=str(Path(repository_path).expanduser().resolve())
    if repository not in sys.path: sys.path.insert(0,repository)
    importlib.invalidate_caches(); module=importlib.import_module(module_name)
    symbol=getattr(module,symbol_name,None)
    if symbol is None: raise AttributeError(f'{symbol_name!r} not found in {module_name!r}')
    return symbol


def synchronize_cupy():
    try:
        import cupy as cp; cp.cuda.get_current_stream().synchronize()
    except ImportError: pass


def run_gmcgpu(Q,x,k,repository_path,gmc_module,gmc_class,model_kwargs=None):
    Q=np.asarray(Q) 
    x=np.asarray(x,dtype=np.int8).reshape(-1); n=len(Q)
    if Q.shape!=(n,n) or not np.allclose(Q,Q.T):
         raise ValueError('Q must be square and symmetric')
    if x.shape!=(n,) or not np.all(np.isin(x,(0,1))):
         raise ValueError('x must be binary with length n')
    prepare=import_symbol(repository_path,'adjacency','prepare_multiview_from_qubo')
    GMCGPU=import_symbol(repository_path,gmc_module,gmc_class)
    t0=time.perf_counter()
    feature_dict=prepare(Q,x)
    names=sorted(feature_dict)
    views=[np.asarray(feature_dict[name]) for name in names]
    for name,view in zip(names,views):
        if view.ndim!=2 or view.shape[0]!=n or not np.all(np.isfinite(view)): raise ValueError(f'Invalid feature view {name}: {view.shape}')
    feature_seconds=time.perf_counter()-t0
    kwargs=dict(model_kwargs or {})
    kwargs.pop('k',None)
    model=GMCGPU(k=k,**kwargs)
    synchronize_cupy()

    t1=time.perf_counter()
    model.fit(views)
    synchronize_cupy()
    fit_seconds=time.perf_counter()-t1

    labels=np.asarray(model.labels_,dtype=np.int32)
    clusters=[np.flatnonzero(labels==label).tolist() for label in np.unique(labels)]
    clusters=validate_clusters(clusters,n)

    if len(clusters)!=k:
         print(f'GMCGPU returned {len(clusters)} clusters, expected {k}')

    return {'labels':labels,'clusters':clusters,'feature_view_order':names,'feature_view_shapes':{n:list(v.shape) for n,v in zip(names,views)},'feature_generation_seconds':feature_seconds,'gmc_fit_wall_seconds':fit_seconds,'gmc_elapsed_seconds':getattr(model,'elapsed_seconds_',None),'eigensolver':getattr(model,'eigensolver_',None),'eigenvalues':getattr(model,'eigenvalues_',None),'view_weights':getattr(model,'weights_',None),'history':getattr(model,'history_',None),'model_kwargs':kwargs}
