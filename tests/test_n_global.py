# Uji unit --n_global (ablation celah C, Tahap 3): n_global = 1 identik dengan model commit 6c30986 untuk semua varian,
# n_global > 1 berjalan dengan bentuk keluaran benar, tanpa kebocoran target, dan semua global token menerima gradien.
# Jalankan dari root repo: git show 6c30986:models/TimeXer.py > /tmp/TimeXer_6c30986.py && python tests/test_n_global.py /tmp/TimeXer_6c30986.py
import sys, types, importlib.util, torch
sys.path.insert(0, '.')
from models.TimeXer import Model as New
spec = importlib.util.spec_from_file_location('old', sys.argv[1]); old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
def cfg(fe, g=0, p=0.0, G=1):
    return types.SimpleNamespace(task_name='long_term_forecast', features='MS', seq_len=168, pred_len=24, label_len=48,
        use_norm=1, patch_len=24, enc_in=3, d_model=64, d_ff=64, n_heads=4, e_layers=2, factor=1, dropout=0.1,
        activation='gelu', embed='timeF', freq='h', future_exo=fe, future_gate=g, future_drop=p, n_global=G)
B = 8; torch.manual_seed(0)
x = torch.randn(B, 168, 3); xm = torch.randn(B, 168, 4); y = torch.randn(B, 72, 3); ym = torch.randn(B, 72, 4)
def dec(y):
    d = torch.zeros_like(y[:, -24:, :]); d[:, :, :-1] = y[:, -24:, :-1]; return torch.cat([y[:, :48, :], d], 1)
VAR = [('none', 0, 0.0), ('extend', 0, 0.0), ('cross', 0, 0.0), ('cross', 1, 0.3)]
for fe, g, p in VAR:  # 1) n_global = 1 identik: inisialisasi (seed sama) dan keluaran
    torch.manual_seed(1); a = old.Model(cfg(fe, g, p)).eval()
    torch.manual_seed(1); b = New(cfg(fe, g, p, 1)).eval()
    sa, sb = a.state_dict(), b.state_dict()
    assert sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa), (fe, g, 'inisialisasi beda')
    if g: a.fut_gates.data.fill_(0.5); b.fut_gates.data.fill_(0.5)  # gate 0 menutup cabang; buka agar ikut diuji
    with torch.no_grad():
        assert torch.equal(a(x, xm, dec(y), ym), b(x, xm, dec(y), ym)), (fe, g, 'keluaran beda')
for G in (2, 4):  # 2) n_global > 1
    for fe, g, p in VAR:
        torch.manual_seed(1); m = New(cfg(fe, g, p, G))
        if g: m.fut_gates.data.fill_(0.5)
        m.eval()
        with torch.no_grad():
            o = m(x, xm, dec(y), ym); y2 = y.clone(); y2[:, -24:, -1] += 100  # target horizon diubah
            assert o.shape == (B, 24, 1) and torch.equal(o, m(x, xm, dec(y2), ym)), (G, fe, 'bentuk/kebocoran')
        m.train(); m(x, xm, dec(y), ym).pow(2).mean().backward()
        gr = m.en_embedding.glb_token.grad
        assert gr.shape[2] == G and (gr.abs().sum(-1) > 0).all(), (G, fe, 'ada global token tanpa gradien')
print('ok: n_global=1 identik dengan 6c30986 (4 varian); n_global 2 dan 4 lulus bentuk, kebocoran, gradien')
