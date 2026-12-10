"""
Uji unit shift_mask.shifted dan masked: hanya eksogen horizon yang berubah, dengan nilai yang benar.
Jalankan dari folder repo: python tests/test_shift_mask.py
"""
import os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shift_mask import shifted, masked

torch.manual_seed(0)
N, L, LL, P, C = 20, 168, 48, 24, 3
bx, by = torch.randn(N, L, C), torch.randn(N, LL + P, C)
for k in [0, 1, 3, 6, 12, 24]:
    y = shifted(bx, by, k, P)
    assert torch.equal(y[:, :-P], by[:, :-P]) and torch.equal(y[..., -1], by[..., -1]), 'selain eksogen horizon berubah'
    for h in range(P):
        src = by[:, -P + h - k, :-1] if h - k >= 0 else bx[:, L + h - k, :-1]
        assert torch.equal(y[:, -P + h, :-1], src), (k, h)
for p in [0, 0.25, 0.5, 0.75, 1.0]:
    y = masked(bx, by, p, P, torch.Generator().manual_seed(1))
    assert torch.equal(y[:, :-P], by[:, :-P]) and torch.equal(y[..., -1], by[..., -1])
    hilang = (y[:, -P:, :-1] != by[:, -P:, :-1]).all(-1)                 # jam yang diganti (semua eksogen)
    assert (hilang.sum(1) == round(p * P)).all(), p
    mean = bx[:, :, :-1].mean(1)
    for i in range(N):
        assert torch.allclose(y[i, -P:, :-1][hilang[i]], mean[i].expand(int(hilang[i].sum()), -1))
print('ok: 6 pergeseran dan 5 tingkat masking lulus')
