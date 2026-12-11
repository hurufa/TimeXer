"""
Uji unit stres_uji.satu_var: hanya variabel eksogen j di horizon yang berubah, dengan nilai yang benar.
Jalankan dari folder repo: python tests/test_stres_uji.py
"""
import os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stres_uji import satu_var

torch.manual_seed(0)
N, L, LL, P, C = 20, 168, 48, 24, 3
bx, by = torch.randn(N, L, C), torch.randn(N, LL + P, C)
for j in range(C - 1):
    h = satu_var(by, bx, j, P, 'hilang')
    lain = [c for c in range(C) if c != j]
    assert torch.equal(h[:, :, lain], by[:, :, lain]) and torch.equal(h[:, :-P], by[:, :-P])
    assert torch.allclose(h[:, -P:, j], bx[:, :, j].mean(1, keepdim=True).expand(-1, P))
    for k in (6, 12, 24):
        t = satu_var(by, bx, j, P, 'telat', k)
        assert torch.equal(t[:, :, lain], by[:, :, lain]) and torch.equal(t[:, :-P], by[:, :-P])
        ex = torch.cat([bx[:, :, j], by[:, -P:, j]], 1)
        assert torch.equal(t[:, -P:, j], ex[:, L - k:L - k + P])
print('ok: hilang dan telat per variabel lulus')
