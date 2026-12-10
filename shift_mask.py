"""
shift_mask.py - Uji ketahanan Tahap 3: prakiraan eksogen masa depan yang bergeser atau hilang, tanpa latih ulang.

Memuat best.pth tiap run Tahap 2 (<out_root>/runs/<PASAR>_<mode>_s<seed>/) lalu mengevaluasi data uji dengan
prakiraan horizon (24 jam) yang diubah. Riwayat 168 jam dan target tidak diubah.
  geser  k jam : prakiraan untuk jam t+h diganti nilai jam t+h-k (prakiraan "telat"/tidak selaras), diambil dari
                 deret eksogen riwayat+horizon yang sama. k = 24 berarti memakai nilai 24 jam terakhir riwayat.
  masking p    : sebagian p jam horizon (acak per sampel, sama untuk semua variabel eksogen) dianggap hilang dan
                 diisi rerata riwayat sampel itu (= 0 setelah normalisasi model). p = 1 berarti prakiraan hilang total.
  token_off    : khusus cross_gd, future token dimatikan lewat gate (model.future_off), sama dengan metrics.json.
none tidak memakai masa depan, jadi hanya dihitung MSE dasarnya sebagai garis acuan. extend_g2/extend_g4 (ablation
jumlah global token, Tahap 3) ikut dihitung bila best.pth-nya sudah ada.

Dijalankan oleh notebook Tahap3_Run_EPF.ipynb (sel 7) dari folder repo TimeXer:
  python -u shift_mask.py --out_root "<folder Hasil Tahap 2>"
  python -u shift_mask.py --out_root <tmp> --markets NP --seeds 2021 --max_samples 64 --set d_model=32   # uji CPU
Keluaran: <out_root>/geser_masking/<run_id>.csv (satu baris per skenario x tingkat x ulangan). Run yang CSV-nya
sudah ada dilewati, jadi aman dijalankan ulang setelah sesi Colab putus.
"""
import argparse, os, subprocess, sys, time
import pandas as pd
import torch
from tahap2_runner import build_args, save_json, atomic_write, gpu_name, now
from perm_importance import collect_test, mse_mae

SHIFTS = [0, 1, 3, 6, 12, 24]
MASKS = [0.0, 0.25, 0.5, 0.75, 1.0]


def shifted(bx, by, k, P):
    """by dengan kolom eksogen horizon diganti deret eksogen yang digeser k jam ke belakang."""
    by = by.clone()
    ex = torch.cat([bx[:, :, :-1], by[:, -P:, :-1]], 1)  # [N, L+P, n_ex]
    L = bx.shape[1]
    by[:, -P:, :-1] = ex[:, L - k:L - k + P]
    return by


def masked(bx, by, p, P, g):
    """by dengan round(p*P) jam horizon per sampel diisi rerata riwayat sampel itu."""
    by = by.clone()
    n_mask = round(p * P)
    if n_mask == 0:
        return by
    hours = torch.rand(len(bx), P, generator=g).argsort(1)[:, :n_mask]          # jam yang hilang per sampel
    m = torch.zeros(len(bx), P, dtype=torch.bool); m[torch.arange(len(bx))[:, None], hours] = True
    mean = bx[:, :, :-1].mean(1, keepdim=True).expand(-1, P, -1)               # rerata riwayat per sampel/kolom
    fut = by[:, -P:, :-1]
    fut[m] = mean[m]
    return by


def one_run(run_dir, market, mode, seed, cli, commit):
    from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
    cli.num_workers, cli.train_epochs = cli.workers, 10
    args = build_args(market, mode, cli)
    args.batch_size = cli.batch  # hanya ukuran loader uji
    exp = Exp_Long_Term_Forecast(args)
    exp.model.load_state_dict(torch.load(os.path.join(run_dir, 'best.pth'), map_location=exp.device))
    exp.model.eval()
    bx, by, bxm, bym = collect_test(exp, cli.max_samples)
    P = args.pred_len
    t0 = time.time()
    run_id = os.path.basename(run_dir)
    base = dict(run_id=run_id, market=market, mode=mode, seed=seed, n_uji=len(bx), commit=commit, gpu=gpu_name())
    ev = lambda y: mse_mae(exp, args, bx, y, bxm, bym, cli.batch)
    mse0, mae0 = ev(by)
    rows = [dict(base, skenario='dasar', tingkat=0, ulangan=0, mse=mse0, mae=mae0)]
    if mode != 'none':
        for k in SHIFTS:
            mse, mae = ev(shifted(bx, by, k, P))
            rows.append(dict(base, skenario='geser', tingkat=k, ulangan=0, mse=mse, mae=mae))
        for r in range(cli.repeats):
            g = torch.Generator().manual_seed(cli.mask_seed + r)  # pola masking sama untuk semua run satu pasar
            for p in MASKS:
                mse, mae = ev(masked(bx, by, p, P, g))
                rows.append(dict(base, skenario='masking', tingkat=p, ulangan=r, mse=mse, mae=mae))
        if getattr(exp.model, 'future_gate', 0):
            exp.model.future_off = True
            mse, mae = ev(by)
            exp.model.future_off = False
            rows.append(dict(base, skenario='token_off', tingkat=1, ulangan=0, mse=mse, mae=mae))
    df = pd.DataFrame(rows)
    df['naik_mse_persen'] = 100 * (df.mse / mse0 - 1)
    print(f'>>> {run_id} | N uji {len(bx)} | MSE dasar {mse0:.5f} ({time.time() - t0:.0f} s)')
    print(df.groupby(['skenario', 'tingkat']).naik_mse_persen.mean().round(2).to_string())
    return df


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out_root', required=True)
    p.add_argument('--markets', nargs='+', default=['NP', 'PJM', 'BE', 'FR', 'DE'])
    p.add_argument('--modes', nargs='+', default=['none', 'extend', 'cross', 'cross_gd', 'extend_g2', 'extend_g4'])
    p.add_argument('--seeds', nargs='+', type=int, default=[2021, 2022, 2023])
    p.add_argument('--repeats', type=int, default=3); p.add_argument('--mask_seed', type=int, default=2000)
    p.add_argument('--batch', type=int, default=256); p.add_argument('--workers', type=int, default=2)
    p.add_argument('--max_samples', type=int, default=0, help='uji kecil saja: batasi jumlah sampel uji')
    p.add_argument('--redo', action='store_true', help='hitung ulang walau CSV sudah ada')
    p.add_argument('--set', action='append', default=[], help='uji kecil saja: override argumen run.py, k=v')
    cli = p.parse_args()
    assert 'cross_shuffle' not in cli.modes, 'cross_shuffle mengacak antar-sampel dalam batch; tidak didukung'
    commit = subprocess.run('git rev-parse --short HEAD', shell=True, capture_output=True, text=True).stdout.strip()
    out_dir = os.path.join(cli.out_root, 'geser_masking'); os.makedirs(out_dir, exist_ok=True)
    for mk in cli.markets:
        for mo in cli.modes:
            for sd in cli.seeds:
                run_id = f'{mk}_{mo}_s{sd}'
                run_dir, out = os.path.join(cli.out_root, 'runs', run_id), os.path.join(out_dir, f'{run_id}.csv')
                if not os.path.exists(os.path.join(run_dir, 'best.pth')):
                    continue  # mis. cross_gd hanya ada di NP, none seed 2022/2023 belum ada
                if os.path.exists(out) and not cli.redo:
                    print(f'{run_id}: sudah dihitung, dilewati'); continue
                torch.manual_seed(0)
                df = one_run(run_dir, mk, mo, sd, cli, commit)
                atomic_write(out, lambda pth: df.to_csv(pth, index=False))
    save_json(os.path.join(out_dir, 'info.json'), dict(commit=commit, gpu=gpu_name(), repeats=cli.repeats,
                                                      mask_seed=cli.mask_seed, shifts=SHIFTS, masks=MASKS,
                                                      max_samples=cli.max_samples, torch=torch.__version__,
                                                      selesai_utc=now()))
    return 0


if __name__ == '__main__':
    sys.exit(main())
