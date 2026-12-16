"""Fine-tune a checkpoint on val by folds; OOF val scores + fold-averaged test scores (always from last.pt)."""
import subprocess, sys, numpy as np, torch
from avito.seqrank import *
init, out, epochs, lr, threads, device = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), sys.argv[6]
extra = sys.argv[7:]
val = Split('artifacts/nn', 'data/competition', 'val'); test = Split('artifacts/nn', 'data/competition', 'test')
fold = feed_hash_fold(val.feed_id, 5)
oof = np.zeros(int(val.co[-1]), np.float32); tst = np.zeros(int(test.co[-1]), np.float32)
torch.set_num_threads(threads)
for k in range(5):
    d = f'{out}/f{k}'
    subprocess.run([sys.executable, '-m', 'avito.seqrank', '--output', d, '--train-split', 'val', '--fold', str(k), '--init', init,
                    '--epochs', epochs, '--lr', lr, '--threads', str(threads), '--device', device, '--bce', '1', '--listwise', '0.02', *extra], check=True,
                   stdout=open(f'{out}_f{k}.log', 'w'), stderr=subprocess.STDOUT)
    ck = torch.load(f'{d}/last.pt', weights_only=True); model = SeqRanker(**ck['cfg']); model.load_state_dict(ck['state']); model.to(device)
    feeds = np.where(fold == k)[0]
    s = predict(model, val, feeds, 12000, 3, 256)
    for f in feeds: oof[val.co[f]:val.co[f+1]] = s[val.co[f]:val.co[f+1]]
    tst += predict(model, test, np.arange(len(test)), 12000, 3, 256) / 5
    print(k, ck['ndcg'], flush=True)
np.save(f'{out}/val_scores.npy', oof); np.save(f'{out}/test_scores.npy', tst)
print('OOF', evaluate(val, oof, np.arange(len(val))))
