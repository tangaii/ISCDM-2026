import os, tempfile, torch
import torch.distributed as dist
import torch.multiprocessing as mp

def worker(rank, path):
    dist.init_process_group('nccl', init_method='file://' + path, rank=rank, world_size=2)
    x=torch.tensor([float(rank+1)],device=f'cuda:{rank}'); dist.all_reduce(x); torch.cuda.synchronize(rank)
    print(f'rank={rank} all_reduce={x.item()}',flush=True); assert x.item()==3.0
    dist.destroy_process_group()

if __name__=='__main__':
    path='/tmp/ppu_ddp_'+str(os.getpid()); mp.spawn(worker,args=(path,),nprocs=2,join=True); print('DDP_OK')

