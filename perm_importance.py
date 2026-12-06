"""
perm_importance.py - Permutation importance per variabel eksogen untuk model Tahap 2, tanpa latih ulang.

Untuk tiap run (best.pth di <out_root>/runs/<PASAR>_<mode>_s<seed>/), nilai satu variabel eksogen diacak
antar-sampel uji, lalu dihitung kenaikan MSE uji. Tiga bagian diacak terpisah:
  riwayat     168 jam masa lalu variabel itu (yang dilihat TimeXer asli)
  masa_depan  24 jam prakiraan day-ahead variabel itu (future token / ekor jendela extend)
  keduanya    riwayat + masa depan dari sampel lain yang sama (seluruh jendela 192 jam)
Pengacakan dilakukan di skala yang dilihat model (setelah normalisasi per sampel dari riwayat), sehingga
mengacak riwayat tidak ikut mengubah skala future token, dan sebaliknya.

Dijalankan oleh notebook Tahap2_Permutation_Importance.ipynb dari folder repo TimeXer:
  python -u perm_importance.py --out_root "<folder Hasil Tahap 2>" --modes extend cross --repeats 5
  python -u perm_importance.py --out_root ... --markets NP --seeds 2021 --max_samples 64   # uji kecil di CPU
Keluaran: <out_root>/perm_importance/<run_id>.csv (satu baris per variabel x bagian x ulangan).
Run yang CSV-nya sudah ada dilewati, jadi aman dijalankan ulang setelah sesi putus.
"""
import argparse, glob, json, os, subprocess, sys, time
import numpy as np
import pandas as pd
import torch
from tahap2_runner import build_args, save_json, atomic_write, gpu_name, now

BAGIAN = ['riwayat', 'masa_depan', 'keduanya']


def collect_test(exp, max_samples):
    """Seluruh data uji (urutan tetap, sama dengan exp.test) sebagai tensor CPU."""
    _, tl = exp._get_data(flag='test')
    parts, n = [], 0
    for b in tl:
        parts.append([t.float() for t in b]); n += b[0].shape[0]
        if max_samples and n >= max_samples:
            break
    bx, by, bxm, bym = [torch.cat(z)[:max_samples or None] for z in zip(*parts)]
    return bx, by, bxm, bym


def norm_stats(bx, use_norm):
    """Mean dan std per sampel per kolom, persis seperti Model.forecast (dihitung dari riwayat saja)."""
    if not use_norm:
        return torch.zeros_like(bx[:, :1]), torch.ones_like(bx[:, :1])
    m = bx.mean(1, keepdim=True)
    s = torch.sqrt(torch.var(bx - m, dim=1, keepdim=True, unbiased=False) + 1e-5)
    return m, s


def permute(bx, by, m, s, j, bagian, idx, P):
    """Salinan (bx, by) dengan variabel eksogen j diacak memakai indeks sampel idx, di skala ternormalisasi."""
    bx, by = bx.clone(), by.clone()
    mj, sj = m[:, :, j], s[:, :, j]                  # [N, 1]
    fut = by[:, -P:, j]                               # prakiraan horizon, skala data
    fut_n = (fut - mj) / sj                           # skala yang dilihat model
    if bagian == 'riwayat':
        bx[:, :, j] = bx[idx, :, j]                   # model akan menormalisasi dengan statistik sampel idx
        by[:, -P:, j] = fut_n * sj[idx] + mj[idx]     # jaga future token tetap sama setelah normalisasi baru
    elif bagian == 'masa_depan':
        by[:, -P:, j] = fut_n[idx] * sj + mj          # future token milik sampel idx, riwayat tetap
    else:  # keduanya: seluruh jendela variabel j dari sampel idx
        bx[:, :, j] = bx[idx, :, j]; by[:, -P:, j] = by[idx, -P:, j]
    return bx, by


@torch.no_grad()
def mse_mae(exp, args, bx, by, bxm, bym, bs):
    se = ae = n = 0.0
    for i in range(0, len(bx), bs):
        x, y, xm, ym = [t[i:i + bs].to(exp.device) for t in (bx, by, bxm, bym)]
        out = exp.model(x, xm, exp._build_dec_inp(y), ym)[:, -args.pred_len:, -1:]
        d = (out - y[:, -args.pred_len:, -1:]).double()
        se += d.pow(2).sum().item(); ae += d.abs().sum().item(); n += d.numel()
    return se / n, ae / n


def one_run(run_dir, market, mode, seed, cli, commit):
    from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
    cli.num_workers, cli.train_epochs = cli.workers, 10
    args = build_args(market, mode, cli)
    args.batch_size = cli.batch  # hanya ukuran loader uji; model tidak bergantung pada ukuran batch
    exp = Exp_Long_Term_Forecast(args)
    exp.model.load_state_dict(torch.load(os.path.join(run_dir, 'best.pth'), map_location=exp.device))
    exp.model.eval()
    cols = [c.strip() for c in pd.read_csv(f'./dataset/EPF/{market}.csv', nrows=0).columns
            if c.strip() not in ('date', 'OT')]  # urutan sama dengan Dataset_Custom: date, eksogen..., target
    bx, by, bxm, bym = collect_test(exp, cli.max_samples)
    assert bx.shape[-1] == len(cols) + 1, (bx.shape, cols)
    m, s = norm_stats(bx, args.use_norm)
    t0 = time.time()
    base = mse_mae(exp, args, bx, by, bxm, bym, cli.batch)
    ref = (json.load(open(os.path.join(run_dir, 'metrics.json'))).get('test_mse')
           if os.path.exists(os.path.join(run_dir, 'metrics.json')) else None)
    print(f'>>> {os.path.basename(run_dir)} | N uji {len(bx)} | MSE dasar {base[0]:.5f} '
          f'(metrics.json {ref if ref is None else round(ref, 5)}) | eksogen {cols}')
    bagian = ['riwayat'] if mode == 'none' else BAGIAN  # TimeXer asli tidak memakai masa depan
    rows = []
    for r in range(cli.repeats):
        g = torch.Generator().manual_seed(cli.perm_seed + r)  # indeks sama untuk semua run satu pasar: berpasangan
        idx = torch.randperm(len(bx), generator=g)
        for j, var in enumerate(cols):
            for b in bagian:
                px, py = permute(bx, by, m, s, j, b, idx, args.pred_len)
                mse, mae = mse_mae(exp, args, px, py, bxm, bym, cli.batch)
                rows.append(dict(run_id=os.path.basename(run_dir), market=market, mode=mode, seed=seed,
                                 variabel=var, kolom=j, bagian=b, ulangan=r, mse_dasar=base[0], mae_dasar=base[1],
                                 mse_acak=mse, mae_acak=mae, delta_mse=mse - base[0],
                                 naik_mse_persen=100 * (mse / base[0] - 1), test_mse_metrics_json=ref,
                                 n_uji=len(bx), commit=commit, gpu=gpu_name()))
    df = pd.DataFrame(rows)
    print(df.groupby(['variabel', 'bagian']).naik_mse_persen.mean().round(2).to_string(), f'\n({time.time() - t0:.0f} s)')
    return df


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out_root', required=True)
    p.add_argument('--markets', nargs='+', default=['NP', 'PJM', 'BE', 'FR', 'DE'])
    p.add_argument('--modes', nargs='+', default=['extend', 'cross'])
    p.add_argument('--seeds', nargs='+', type=int, default=[2021, 2022, 2023])
    p.add_argument('--repeats', type=int, default=5); p.add_argument('--perm_seed', type=int, default=1000)
    p.add_argument('--batch', type=int, default=256); p.add_argument('--workers', type=int, default=2)
    p.add_argument('--max_samples', type=int, default=0, help='uji kecil saja: batasi jumlah sampel uji')
    p.add_argument('--redo', action='store_true', help='hitung ulang walau CSV sudah ada')
    p.add_argument('--set', action='append', default=[], help='uji kecil saja: override argumen run.py, k=v')
    cli = p.parse_args()
    assert not set(cli.modes) & {'cross_shuffle'}, 'cross_shuffle mengacak antar-sampel dalam batch; tidak didukung'
    commit = subprocess.run('git rev-parse --short HEAD', shell=True, capture_output=True, text=True).stdout.strip()
    out_dir = os.path.join(cli.out_root, 'perm_importance'); os.makedirs(out_dir, exist_ok=True)
    todo = [(mk, mo, sd) for mk in cli.markets for mo in cli.modes for sd in cli.seeds]
    for mk, mo, sd in todo:
        run_id = f'{mk}_{mo}_s{sd}'
        run_dir, out = os.path.join(cli.out_root, 'runs', run_id), os.path.join(out_dir, f'{run_id}.csv')
        if not os.path.exists(os.path.join(run_dir, 'best.pth')):
            print(f'{run_id}: best.pth tidak ada, dilewati'); continue
        if os.path.exists(out) and not cli.redo:
            print(f'{run_id}: sudah dihitung, dilewati'); continue
        torch.manual_seed(0)  # inisialisasi model sebelum load_state_dict tidak berpengaruh, tetapi dibuat tetap
        df = one_run(run_dir, mk, mo, sd, cli, commit)
        atomic_write(out, lambda pth: df.to_csv(pth, index=False))
    save_json(os.path.join(out_dir, 'info.json'), dict(commit=commit, gpu=gpu_name(), repeats=cli.repeats,
                                                      perm_seed=cli.perm_seed, max_samples=cli.max_samples,
                                                      torch=torch.__version__, selesai_utc=now()))
    return 0


if __name__ == '__main__':
    sys.exit(main())
