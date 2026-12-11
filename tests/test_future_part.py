"""
Uji unit --future_part (Tahap 3 revisi, isolasi sumber perbaikan extend) dan kontrol extend_swap.
Jalankan dari root repo:
  git show 62641b4:models/TimeXer.py > /tmp/TimeXer_62641b4.py && python tests/test_future_part.py /tmp/TimeXer_62641b4.py
Memeriksa: (1) future_part=both identik dengan model 62641b4 untuk semua varian; (2) cal tidak peka terhadap nilai
prakiraan horizon, fc tidak peka terhadap kalender horizon, both peka terhadap keduanya; (3) Dataset_Custom swap:
target dan riwayat tidak berubah, prakiraan horizon = data hari lain (kelipatan 24 jam, >= 192 jam, di bagian data
yang sama), tetap per indeks pada val/test.
"""
import sys, types, importlib.util
import numpy as np, torch
sys.path.insert(0, '.')
from models.TimeXer import Model as New
spec = importlib.util.spec_from_file_location('old', sys.argv[1]); old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)


def cfg(fe, part='both'):
    return types.SimpleNamespace(task_name='long_term_forecast', features='MS', seq_len=168, pred_len=24, label_len=48,
        use_norm=1, patch_len=24, enc_in=3, d_model=64, d_ff=64, n_heads=4, e_layers=2, factor=1, dropout=0.1,
        activation='gelu', embed='timeF', freq='h', future_exo=fe, future_gate=0, future_drop=0.0, n_global=1,
        future_part=part)


B = 8; torch.manual_seed(0)
x, xm = torch.randn(B, 168, 3), torch.randn(B, 168, 4)
y, ym = torch.randn(B, 72, 3), torch.randn(B, 72, 4); y[:, -24:, -1] = 0
run = lambda m, y_, ym_: m.eval()(x, xm, y_, ym_)

# (1) both identik dengan 62641b4
for fe in ['none', 'extend', 'cross', 'cross_shuffle']:
    torch.manual_seed(1); a = old.Model(cfg(fe))
    torch.manual_seed(1); b = New(cfg(fe))
    with torch.no_grad():
        assert torch.equal(run(a, y, ym), run(b, y, ym)), fe
print('both identik dengan 62641b4: OK')

# (2) kepekaan tiap bagian
y2, ym2 = y.clone(), ym.clone()
y2[:, -24:, :-1] += torch.randn(B, 24, 2); ym2[:, -24:] += torch.randn(B, 24, 4)
with torch.no_grad():
    for part, beda_fc, beda_cal in [('both', True, True), ('cal', False, True), ('fc', True, False)]:
        torch.manual_seed(1); m = New(cfg('extend', part))
        o = run(m, y, ym)
        d_fc = not torch.allclose(o, run(m, y2, ym)); d_cal = not torch.allclose(o, run(m, y, ym2))
        assert (d_fc, d_cal) == (beda_fc, beda_cal), (part, d_fc, d_cal)
print('cal/fc/both peka terhadap bagian yang benar: OK')
try:
    New(cfg('cross', 'cal')); raise SystemExit('future_part di cross seharusnya ditolak')
except AssertionError:
    pass

# (3) extend_swap di Dataset_Custom (data NP)
from data_provider.data_loader import Dataset_Custom
mk = lambda part, flag: Dataset_Custom(types.SimpleNamespace(future_part=part, augmentation_ratio=0), './dataset/EPF/',
                                       flag=flag, size=[168, 48, 24], features='MS', data_path='NP.csv', target='OT',
                                       timeenc=1, freq='h')
for flag in ['train', 'val', 'test']:
    a, s = mk('both', flag), mk('swap', flag)
    n = len(s.data_y); idx = range(0, len(s), 7 if flag == 'train' else 1)
    for i in idx:
        xa, ya, xma, yma = a[i]; xs, ys, xms, yms = s[i]
        assert np.array_equal(xa, xs) and np.array_equal(xma, xms) and np.array_equal(yma, yms)
        assert np.array_equal(ya[:, -1], ys[:, -1]) and np.array_equal(ya[:-24], ys[:-24])
        h = ys[-24:, :-1]; s_end = i + 168
        cand = [k for k in range(-(s_end // 24), (n - 24 - s_end) // 24 + 1) if abs(k) >= 8
                and np.array_equal(s.data_y[s_end + 24 * k:s_end + 24 * k + 24, :-1], h)]
        assert cand, (flag, i)
        if flag != 'train':
            assert np.array_equal(ys, s[i][1])
    print(f'swap {flag}: {len(idx)} sampel OK')
print('SEMUA UJI LULUS')
