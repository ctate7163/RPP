"""A stand-in for torch_cluster.knn (9 Dec 2026, RPP deck depth test): used only when the real torch_cluster wheel
cannot be installed for this torch.  knn(x, y, k, batch_x, batch_y) -> LongTensor [2, len(y) * k]: row 0 the index in
y, row 1 the index of one of its k nearest points in x (torch_cluster's order), by chunked torch.cdist on x's device."""
import torch


def knn(x, y, k, batch_x=None, batch_y=None, cosine=False, num_workers=1, batch_size=None):
    k = int(k)
    rows, cols = [], []
    bx = torch.zeros(len(x), dtype=torch.long, device=x.device) if batch_x is None else batch_x
    by = torch.zeros(len(y), dtype=torch.long, device=y.device) if batch_y is None else batch_y
    for b in torch.unique(by):
        iy = torch.nonzero(by == b).flatten()
        ix = torch.nonzero(bx == b).flatten()
        if not len(ix):
            continue
        xs = x[ix].float()
        kk = min(k, len(ix))
        step = max(1, int(2 ** 28 // max(len(ix), 1)))
        for s in range(0, len(iy), step):
            q = iy[s:s + step]
            d = torch.cdist(y[q].float(), xs)
            nn = torch.topk(d, kk, dim=1, largest=False).indices
            rows.append(q.repeat_interleave(kk))
            cols.append(ix[nn.reshape(-1)])
    if not rows:
        return torch.zeros((2, 0), dtype=torch.long, device=y.device)
    return torch.stack([torch.cat(rows), torch.cat(cols)])
