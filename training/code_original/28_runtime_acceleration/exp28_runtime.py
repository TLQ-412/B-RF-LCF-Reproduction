from pathlib import Path
import sys,time,gc
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'24_combination_screen'))
import exp24_common as core
import numpy as np,torch

class EpochIndexLoader:
    """Consume the exact original sampler, then transfer one epoch of indices."""
    def __init__(self,dataset,*,batch_size,shuffle,generator,device):
        self.tensors=tuple(t.to(device) for t in dataset.tensors)
        self.indices=torch.utils.data.DataLoader(range(len(dataset)),batch_size=batch_size,
            shuffle=shuffle,generator=generator,collate_fn=list)
        self.device=device
    def __len__(self):return len(self.indices)
    def __iter__(self):
        batches=list(self.indices)
        index=torch.tensor([i for batch in batches for i in batch],dtype=torch.long,device=self.device)
        start=0
        for batch in batches:
            part=index.narrow(0,start,len(batch));start+=len(batch)
            yield tuple(t.index_select(0,part) for t in self.tensors)

def fit_predict(X,y,valX,prep,c,variant,seed,offset,*,epochs=60,threads=1,fast_logging=True,fast_indices=True):
    torch.set_num_threads(threads);core.pause_check();started=time.perf_counter()
    selected=np.arange(19) if variant=='No L1 selection' else prep['selected']
    model=core.build_model(selected,c,variant,seed,offset)
    criterion=core.old.ex.BinaryFocalLoss(float(np.mean(y==0)),0. if variant=='Weighted BCE gamma0' else 2.)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.0001)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=epochs)
    ds=torch.utils.data.TensorDataset(torch.from_numpy(prep['scaled']),torch.from_numpy(y.astype(np.float32)))
    Loader=EpochIndexLoader if fast_indices else core.ResidentLoader
    loader=Loader(ds,batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(seed),device=core.DEVICE)
    losses=[];model.train()
    for epoch in range(epochs):
        core.pause_check();total=0.;count=0;pending=[];sizes=[]
        for bx,by in loader:
            optimizer.zero_grad();loss=criterion(model(bx),by);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
            if fast_logging:
                pending.append(loss.detach());sizes.append(len(by))
            else:total+=float(loss.detach())*len(by)
            count+=len(by)
        if fast_logging:
            # Same original sequential Python-double arithmetic; no GPU sum or
            # change in training, gradients, random draws, or logging precision.
            values=torch.stack(pending).cpu().tolist()
            for value,n in zip(values,sizes):total+=float(value)*n
        losses.append(total/count);schedule.step()
    model.eval();scaled=prep['scaler'].transform(valX).astype(np.float32)
    with torch.no_grad():q=torch.sigmoid(model(torch.from_numpy(scaled).to(core.DEVICE))).cpu().numpy()
    del model;gc.collect()
    return q,np.array(losses),time.perf_counter()-started

def apply_profile(profile):
    def accelerated(X,y,valX,prep,c,variant,seed,offset):
        return fit_predict(X,y,valX,prep,c,variant,seed,offset,epochs=60,threads=profile['threads'],
            fast_logging=profile['fast_logging'],fast_indices=profile['fast_indices'])
    core.fit_predict=accelerated
