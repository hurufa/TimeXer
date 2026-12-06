"""
Uji unit perm_importance.permute: tiap bagian hanya mengubah apa yang dilihat model untuk bagian itu.
Jalankan dari folder repo: python tests/test_perm_importance.py
"""
import os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from perm_importance import permute, norm_stats

torch.manual_seed(0)
N, L, LL, P, C = 50, 168, 48, 24, 3          # sampel, riwayat, label_len, horizon, kolom (2 eksogen + target)
bx = torch.randn(N, L, C) * 5 + 10
by = torch.randn(N, LL + P, C) * 5 + 10
idx = torch.randperm(N)


def seen(x, y):
    """Apa yang dilihat model: riwayat dan prakiraan horizon setelah normalisasi dari riwayat."""
    m, s = norm_stats(x, True)
    return (x - m) / s, (y[:, -P:] - m) / s


h0, f0 = seen(bx, by)
for j in range(C - 1):
    for b in ['riwayat', 'masa_depan', 'keduanya']:
        px, py = permute(bx, by, *norm_stats(bx, True), j, b, idx, P)
        h, f = seen(px, py)
        lain = [k for k in range(C) if k != j]
        assert torch.allclose(h[:, :, lain], h0[:, :, lain]) and torch.allclose(f[:, :, lain], f0[:, :, lain]), b
        assert torch.equal(py[:, -P:, -1], by[:, -P:, -1]), 'target horizon tidak boleh berubah'
        hj = h0[idx, :, j] if b in ('riwayat', 'keduanya') else h0[:, :, j]
        fj = f0[idx, :, j] if b in ('masa_depan', 'keduanya') else f0[:, :, j]
        assert torch.allclose(h[:, :, j], hj, atol=1e-4), (j, b, 'riwayat')
        assert torch.allclose(f[:, :, j], fj, atol=1e-4), (j, b, 'masa depan')
print('ok: 6 kombinasi variabel x bagian lulus')
