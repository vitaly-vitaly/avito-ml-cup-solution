import sys, numpy as np, torch
from avito.seqrank import *
run, ck_name = sys.argv[1], sys.argv[2]
torch.set_num_threads(16)
ck=torch.load(f'{run}/{ck_name}',weights_only=True); model=SeqRanker(**ck['cfg']); model.load_state_dict(ck['state']); model.to(sys.argv[3] if len(sys.argv)>3 else "cpu"); model.eval()
print('step',ck.get('step'),ck.get('ndcg'),flush=True)
for name in ['val','test']:
    s=Split('artifacts/nn','data/competition',name)
    sc=predict(model,s,np.arange(len(s)),12000,3,256); np.save(f'{run}/{name}_scores.npy',sc)
    if name=='val': print('val check',evaluate(s,sc,np.arange(len(s))),flush=True)
print('done')
