"""
stres_uji.py - Stres uji Tahap 3 revisi (umpan balik dosen): prakiraan yang buruk, per variabel, tanpa latih ulang.

Memuat best.pth tiap run (<out_root>/runs/<PASAR>_<mode>_s<seed>/) dan mengevaluasi data uji dengan prakiraan horizon
(24 jam) yang dirusak. Riwayat 168 jam dan target tidak diubah. Skenario:
  hilang_var  satu variabel eksogen hilang di seluruh horizon (diisi rerata riwayat sampel, = 0 setelah normalisasi)
  telat_var   satu variabel terlambat k jam (k = 6, 12, 24): prakiraan jam t+h diganti nilai jam t+h-k
  noise       semua variabel eksogen horizon diberi noise Gaussian a * sigma_j, a = 0,1; 0,25; 0,5; 1 (3 ulangan).
              sigma_j = simpangan baku selisih 24 jam variabel j di data latih (skala dataset). Data EPF tidak memuat
              nilai realisasi, jadi residual prakiraan sebenarnya tidak dapat dihitung; a = 1 setara "prakiraan tidak
              lebih baik dari nilai kemarin". Ini asumsi skala, dicatat di laporan.
Galat dilaporkan total dan per jam target (kolom mse_h00..mse_h23).

Dijalankan oleh notebook Tahap3_Run_EPF.ipynb dari folder repo TimeXer:
  python -u stres_uji.py --out_root "<folder Hasil Tahap 2>"
  python -u stres_uji.py --out_root <tmp> --markets PJM --seeds 2021 --max_samples 64 --set d_model=32   # uji CPU
Keluaran: <out_root>/stres_uji/<run_id>.csv. Run yang CSV-nya sudah ada dilewati.
"""
import argparse, os, subprocess, sys, time
import numpy as np, pandas as pd
import torch
from tahap2_runner import build_args, save_json, atomic_write, gpu_name, now
from perm_importance import collect_test
from shift_mask import shifted

LATE = [6, 12, 24]
NOISE = [0.1, 0.25, 0.5, 1.0]


def se_per_jam(exp, args, bx, by, bxm, bym, bs):
    """MSE per jam target (24) dan MAE total, skala ternormalisasi seperti exp.test."""
    se, ae, n = torch.zeros(args.pred_len, dtype=torch.float64), 0.0, 0
    with torch.no_grad():
        for i in range(0, len(bx), bs):
            x, y, xm, ym = [t[i:i + bs].to(exp.device) for t in (bx, by, bxm, bym)]
            out = exp.model(x, xm, exp._build_dec_inp(y), ym)[:, -args.pred_len:, -1]
            d = (out - y[:, -args.pred_len:, -1]).double().cpu()
            se += d.pow(2).sum(0); ae += d.abs().sum().item(); n += d.shape[0]
    return se / n, ae / (n * args.pred_len)


def satu_var(by, bx, j, P, how, k=0):
    """by dengan hanya variabel eksogen j yang dirusak: hilang (rerata riwayat) atau telat k jam."""
    out = by.clone()
    if how == 'hilang':
        out[:, -P:, j] = bx[:, :, j].mean(1, keepdim=True)
    else:
        out[:, -P:, j] = shifted(bx, by, k, P)[:, -P:, j]
    return out


def one_run(run_dir, market, mode, seed, cli, commit):
    from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
    cli.num_workers, cli.train_epochs = cli.workers, 10
    args = build_args(market, mode, cli)
    args.batch_size = cli.batch
    exp = Exp_Long_Term_Forecast(args)
    exp.model.load_state_dict(torch.load(os.path.join(run_dir, 'best.pth'), map_location=exp.device))
    exp.model.eval()
    cols = [c.strip() for c in pd.read_csv(f'./dataset/EPF/{market}.csv', nrows=0).columns
            if c.strip() not in ('date', 'OT')]
    tr = exp._get_data(flag='train')[0].data_y
    sigma = torch.tensor(np.std(tr[24:, :-1] - tr[:-24, :-1], axis=0), dtype=torch.float32)  # per variabel eksogen
    bx, by, bxm, bym = collect_test(exp, cli.max_samples)
    P, t0, run_id = args.pred_len, time.time(), os.path.basename(run_dir)
    base = dict(run_id=run_id, market=market, mode=mode, seed=seed, n_uji=len(bx), commit=commit, gpu=gpu_name())
    rows = []

    def ev(y, **kw):
        s, mae = se_per_jam(exp, args, bx, y, bxm, bym, cli.batch)
        rows.append(dict(base, **kw, mse=s.mean().item(), mae=mae, **{f'mse_h{h:02d}': s[h].item() for h in range(P)}))

    ev(by, skenario='dasar', variabel='-', tingkat=0, ulangan=0)
    for j, c in enumerate(cols):
        ev(satu_var(by, bx, j, P, 'hilang'), skenario='hilang_var', variabel=c, tingkat=1, ulangan=0)
        for k in LATE:
            ev(satu_var(by, bx, j, P, 'telat', k), skenario='telat_var', variabel=c, tingkat=k, ulangan=0)
    for r in range(cli.repeats):
        g = torch.Generator().manual_seed(cli.noise_seed + r)  # noise sama untuk semua run satu pasar
        z = torch.randn(len(bx), P, len(cols), generator=g)
        for a in NOISE:
            y = by.clone(); y[:, -P:, :-1] += a * sigma * z
            ev(y, skenario='noise', variabel='semua', tingkat=a, ulangan=r)
    df = pd.DataFrame(rows)
    df['naik_mse_persen'] = 100 * (df.mse / df.mse.iloc[0] - 1)
    print(f'>>> {run_id} | N uji {len(bx)} | MSE dasar {df.mse.iloc[0]:.5f} | sigma {sigma.numpy().round(3)} '
          f'({time.time() - t0:.0f} s)')
    print(df.groupby(['skenario', 'variabel', 'tingkat']).naik_mse_persen.mean().round(2).to_string())
    return df


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out_root', required=True)
    p.add_argument('--markets', nargs='+', default=['NP', 'PJM', 'BE', 'FR', 'DE'])
    p.add_argument('--modes', nargs='+', default=['extend', 'cross'])
    p.add_argument('--seeds', nargs='+', type=int, default=[2021, 2022, 2023])
    p.add_argument('--repeats', type=int, default=3); p.add_argument('--noise_seed', type=int, default=3000)
    p.add_argument('--batch', type=int, default=256); p.add_argument('--workers', type=int, default=2)
    p.add_argument('--max_samples', type=int, default=0, help='uji kecil saja: batasi jumlah sampel uji')
    p.add_argument('--redo', action='store_true')
    p.add_argument('--set', action='append', default=[], help='uji kecil saja: override argumen run.py, k=v')
    cli = p.parse_args()
    assert all(m.startswith('extend') or m == 'cross' for m in cli.modes), 'stres uji hanya untuk varian dengan prakiraan'
    commit = subprocess.run('git rev-parse --short HEAD', shell=True, capture_output=True, text=True).stdout.strip()
    out_dir = os.path.join(cli.out_root, 'stres_uji'); os.makedirs(out_dir, exist_ok=True)
    for mk in cli.markets:
        for mo in cli.modes:
            for sd in cli.seeds:
                run_id = f'{mk}_{mo}_s{sd}'
                run_dir, out = os.path.join(cli.out_root, 'runs', run_id), os.path.join(out_dir, f'{run_id}.csv')
                if not os.path.exists(os.path.join(run_dir, 'best.pth')):
                    continue
                if os.path.exists(out) and not cli.redo:
                    print(f'{run_id}: sudah dihitung, dilewati'); continue
                torch.manual_seed(0)
                df = one_run(run_dir, mk, mo, sd, cli, commit)
                atomic_write(out, lambda pth: df.to_csv(pth, index=False))
    save_json(os.path.join(out_dir, 'info.json'), dict(commit=commit, gpu=gpu_name(), repeats=cli.repeats,
                                                      noise_seed=cli.noise_seed, late=LATE, noise=NOISE,
                                                      max_samples=cli.max_samples, torch=torch.__version__,
                                                      selesai_utc=now()))
    return 0


if __name__ == '__main__':
    sys.exit(main())
