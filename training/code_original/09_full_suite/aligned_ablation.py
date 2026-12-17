"""Controlled changes to the archived main implementation, without modifying it."""
from suite_common import *
import numpy as np
import torch
from brflcf import experiment as ex

OriginalConformer=ex.FeatureTokenConformer

class AlignedConformer(OriginalConformer):
    def __init__(self,*args,use_conv=True,use_transformer=True,**kwargs):
        # Preserve module allocation order, initialization and RNG consumption.
        super().__init__(*args,**kwargs)
        self.use_conv=use_conv
        self.use_transformer=use_transformer

    def forward(self,x):
        if self.use_conv and self.use_transformer:
            return super().forward(x)
        x=x.index_select(1,self.selected_features)
        tokens=self.value_projection(x.unsqueeze(-1))
        tokens=tokens+self.feature_embedding(self.selected_features).unsqueeze(0)
        if self.use_conv:
            local=self.local_conv(tokens.transpose(1,2)).transpose(1,2)
            tokens=self.local_norm(tokens+local)
        if self.use_transformer:
            cls=self.cls_token.expand(tokens.shape[0],-1,-1)
            representation=self.encoder(torch.cat([cls,tokens],dim=1))[:,0]
        else:
            representation=tokens.mean(dim=1)
        return self.classifier(representation).squeeze(-1)

def fit_variant(X,y,params,device,seed,variant):
    original_class=ex.FeatureTokenConformer
    original_select=ex.select_features
    def factory(*args,**kwargs):
        return AlignedConformer(*args,use_conv=variant!='No local convolution',
                                use_transformer=variant!='No Transformer',**kwargs)
    ex.FeatureTokenConformer=factory
    if variant=='No L1 selection':
        ex.select_features=lambda values,labels,random_seed:np.arange(values.shape[1])
    settings=dict(params)
    if variant=='Weighted BCE gamma0': settings['gamma']=0.
    try:
        return ex.fit_tl(X,y,settings,device,seed)
    finally:
        ex.FeatureTokenConformer=original_class
        ex.select_features=original_select

def check_equivalence():
    torch.set_num_threads(4)
    selected=np.array([0,2,5,9])
    kwargs=dict(selected_features=selected,embed_dim=32,nhead=4,num_layers=1,dropout=.3,total_features=19)
    ex.seed_everything(142)
    reference=OriginalConformer(**kwargs).eval()
    ex.seed_everything(142)
    aligned=AlignedConformer(**kwargs).eval()
    assert all(torch.equal(reference.state_dict()[k],aligned.state_dict()[k]) for k in reference.state_dict())
    values=torch.from_numpy(np.random.default_rng(142).normal(size=(11,19)).astype(np.float32))
    with torch.no_grad(): assert torch.equal(reference(values),aligned(values))
    logits=torch.linspace(-3,3,11)
    labels=torch.arange(11)%2
    calculated=ex.BinaryFocalLoss(.9,0)(logits,labels)
    base=torch.nn.functional.binary_cross_entropy_with_logits(logits,labels.float(),reduction='none')
    expected=(base*torch.where(labels==1,.9,.1)).mean()
    assert torch.allclose(calculated,expected)
    atomic_json(dict(status='PASS',initial_state_bitwise_equal=True,forward_bitwise_equal=True,
                     gamma0_weighted_bce_equivalent=True),RUN/'aligned_ablation_check.json')
    print('Aligned full model and gamma=0 weighted BCE checks PASS',flush=True)

if __name__=='__main__': check_equivalence()
