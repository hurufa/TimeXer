"""
tahap2_runner.py - Satu run TimeXer Tahap 2 yang bisa dilanjutkan setelah sesi Colab putus.

Dipanggil oleh notebook Tahap2_Run_EPF.ipynb dari folder repo TimeXer (branch feat/future-exo):
  python -u tahap2_runner.py --market NP --mode extend --seed 2021 --out_root "<folder Hasil Tahap 2>" --owner rizky
  python -u tahap2_runner.py --market NP --mode extend --seed 2021 --out_root ... --benchmark_iters 300   # ukur runtime saja

Isi <out_root>/runs/<PASAR>_<mode>_s<seed>/ :
  last.pth      state lengkap tiap akhir epoch (model, optimizer, early stopping, RNG); dihapus setelah selesai
  best.pth      bobot terbaik menurut MSE validasi (dipakai untuk uji)
  pred.npy, true.npy, metrics.json, log.txt
  SELESAI.json  penanda selesai: run yang punya file ini dilewati
  KUNCI.json    run sedang dipegang satu sesi; diabaikan bila detak terakhirnya > STALE_MIN menit

Kode exp/ dan models/ TimeXer tidak diubah. Loop latih di bawah menyalin Exp_Long_Term_Forecast.train
dengan tiga beda: (1) state disimpan per epoch dan dilanjutkan, (2) seed bisa diatur (run.py mengunci 2021),
(3) test loss per epoch tidak dihitung (hanya log, tidak memengaruhi model; menghemat waktu).
Kode keluar: 0 selesai, 10 sudah selesai sebelumnya, 11 sedang dipegang sesi lain.
"""
import argparse, hashlib, json, os, random, shutil, socket, subprocess, sys, threading, time, uuid
from datetime import datetime, timezone
import numpy as np
import torch

# Konfigurasi paper per pasar (scripts/forecast_exogenous/EPF/TimeXer.sh); d_ff 2048 = default run.py
MARKETS = {'NP': dict(e_layers=3, d_ff=512, batch_size=4), 'PJM': dict(e_layers=3, d_ff=2048, batch_size=16),
           'BE': dict(e_layers=2, d_ff=512, batch_size=16), 'FR': dict(e_layers=2, d_ff=2048, batch_size=16),
           'DE': dict(e_layers=1, d_ff=2048, batch_size=4)}
# Nama mode di notebook -> argumen run.py. cross_g/cross_gd = usulan no. 7 (gate) dan 8 (future-token dropout);
# extend_g2/extend_g4 = ablation jumlah global token (Tahap 3)
FUTURE_DROP = 0.3  # dipilih tanpa tuning; catat sebagai penyimpangan bila diubah
MODES = {'none': [], 'extend': [], 'cross': [], 'cross_shuffle': [],
         'cross_g': ['--future_exo', 'cross', '--future_gate', '1'],
         'cross_gd': ['--future_exo', 'cross', '--future_gate', '1', '--future_drop', str(FUTURE_DROP)],
         # Tahap 3, ablation celah C: usulan utama extend dengan 2 atau 4 global token (asli 1)
         'extend_g2': ['--future_exo', 'extend', '--n_global', '2'],
         'extend_g4': ['--future_exo', 'extend', '--n_global', '4'],
         # Tahap 3 revisi (umpan balik dosen), isolasi sumber perbaikan: kalender saja, prakiraan saja, tukar hari
         'extend_cal': ['--future_exo', 'extend', '--future_part', 'cal'],
         'extend_nocal': ['--future_exo', 'extend', '--future_part', 'fc'],
         'extend_swap': ['--future_exo', 'extend', '--future_part', 'swap']}
STALE_MIN, BEAT_SEC = 6, 90  # kunci dianggap basi setelah ~4 detak terlewat


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def build_args(market, mode, cli):
    """Ambil parser asli run.py (default identik), lalu isi argumen protokol EPF."""
    src = open('run.py').read()
    cut = src.index('args = parser.parse_args()')
    argv = ['--task_name', 'long_term_forecast', '--is_training', '1', '--model_id', f'{market}_168_24',
            '--model', 'TimeXer', '--data', 'custom', '--root_path', './dataset/EPF/', '--data_path', f'{market}.csv',
            '--features', 'MS', '--seq_len', '168', '--pred_len', '24', '--enc_in', '3', '--dec_in', '3', '--c_out', '1',
            '--des', f'Timexer-MS_fe-{mode}', '--patch_len', '24', '--d_model', '512', '--itr', '1',
            '--num_workers', str(cli.num_workers), '--train_epochs', str(cli.train_epochs)]
    argv += MODES[mode] or ['--future_exo', mode]
    for k, v in MARKETS[market].items():
        argv += [f'--{k}', str(v)]
    for kv in cli.set:  # hanya untuk uji kecil, mis. --set d_model=32
        k, v = kv.split('=', 1); argv += [f'--{k}', v]
    g = {'__name__': '__main__'}
    old = sys.argv; sys.argv = ['run.py'] + argv
    try:
        exec(src[:cut] + 'args = parser.parse_args()\n', g)  # baris terakhir masih di dalam blok if __main__
    finally:
        sys.argv = old
    args = g['args']
    args.use_gpu = torch.cuda.is_available()
    return args


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def rng_state():
    return dict(py=random.getstate(), np=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def set_rng_state(s):
    # torch.load(last.pth, map_location=cuda) ikut memindah state RNG ke GPU, padahal set_rng_state wajib
    # menerima ByteTensor di CPU (galat "RNG state must be a torch.ByteTensor"). Karena itu selalu .cpu().
    random.setstate(s['py']); np.random.set_state(s['np']); torch.set_rng_state(s['torch'].cpu())
    if s['cuda'] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([t.cpu() for t in s['cuda']])


def atomic_write(path, writer):
    """Tulis ke file sementara lalu ganti nama, agar file di Drive tidak pernah setengah jadi."""
    tmp = f'{path}.tmp-{uuid.uuid4().hex[:6]}'
    writer(tmp)
    with open(tmp, 'rb') as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)


def save_json(path, obj):
    atomic_write(path, lambda p: json.dump(obj, open(p, 'w'), indent=2, default=str))


def load_json(path):
    try:
        return json.load(open(path))
    except Exception:
        return None


def gpu_name():
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'


def env_info():
    import pandas, einops
    commit = subprocess.run('git rev-parse --short HEAD', shell=True, capture_output=True, text=True).stdout.strip()
    smi = subprocess.run('nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader',
                         shell=True, capture_output=True, text=True).stdout.strip()
    return dict(commit=commit, runner_sha256=hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12],
                python=sys.version.split()[0], torch=torch.__version__, numpy=np.__version__,
                pandas=pandas.__version__, einops=einops.__version__, gpu=gpu_name(), nvidia_smi=smi or None)


# ---------- kunci run (mencegah dua sesi mengerjakan run yang sama) ----------
class Lock:
    def __init__(self, run_dir, owner):
        self.path, self.me = os.path.join(run_dir, 'KUNCI.json'), dict(owner=owner, session=uuid.uuid4().hex[:8],
                                                                      host=socket.gethostname())
        self.stop = threading.Event()

    def held_by_other(self):
        k = load_json(self.path)
        if not k or k.get('session') == self.me['session']:
            return None
        age = time.time() - k.get('beat', 0)
        return k if age < STALE_MIN * 60 else None

    def acquire(self):
        if self.held_by_other():
            return False
        self._beat()
        time.sleep(15)  # beri waktu sinkron Drive, lalu pastikan kunci masih milik sesi ini
        k = load_json(self.path)
        if k and k.get('session') != self.me['session']:
            return False
        threading.Thread(target=self._loop, daemon=True).start()
        return True

    def _beat(self):
        save_json(self.path, dict(self.me, beat=time.time(), beat_utc=now()))

    def _loop(self):
        while not self.stop.wait(BEAT_SEC):
            try:
                self._beat()
            except Exception as e:
                print('peringatan: gagal memperbarui kunci:', e)

    def release(self):
        self.stop.set()
        try:
            os.remove(self.path)
        except FileNotFoundError:
            pass


# ---------- latih dengan resume per epoch ----------
def train_resumable(exp, args, run_dir, local_dir, meta):
    from utils.tools import EarlyStopping, adjust_learning_rate
    assert not args.use_amp and not args.output_attention, 'loop ini hanya untuk konfigurasi paper (tanpa AMP)'
    last, best = os.path.join(run_dir, 'last.pth'), os.path.join(run_dir, 'best.pth')
    train_data, train_loader = exp._get_data(flag='train')
    vali_data, vali_loader = exp._get_data(flag='val')
    if args.eval_test_each_epoch:
        test_data, test_loader = exp._get_data(flag='test')
    opt, crit = exp._select_optimizer(), exp._select_criterion()
    es = EarlyStopping(patience=args.patience, verbose=True)
    start, hist, train_done = 0, [], False

    if os.path.exists(last):
        st = torch.load(last, map_location=exp.device, weights_only=False)
        exp.model.load_state_dict(st['model']); opt.load_state_dict(st['optim'])
        es.best_score, es.counter, es.val_loss_min, es.early_stop = st['es']
        start, hist, train_done = st['epoch'], st['history'], st['train_done']
        set_rng_state(st['rng'])
        print(f'>>> LANJUT dari last.pth: {start} epoch sudah selesai, train_done={train_done}')

    for epoch in range(start, args.train_epochs):
        if train_done:
            break
        exp.model.train(); t0 = time.time(); losses = []
        for i, (bx, by, bxm, bym) in enumerate(train_loader):
            if args.max_iters and i >= args.max_iters:
                break
            opt.zero_grad()
            bx, by = bx.float().to(exp.device), by.float().to(exp.device)
            bxm, bym = bxm.float().to(exp.device), bym.float().to(exp.device)
            out = exp.model(bx, bxm, exp._build_dec_inp(by), bym)
            out, by = out[:, -args.pred_len:, -1:], by[:, -args.pred_len:, -1:]  # features MS
            loss = crit(out, by); losses.append(loss.item())
            loss.backward(); opt.step()
            if (i + 1) % 500 == 0:
                print(f'\titers: {i + 1}/{len(train_loader)}, epoch: {epoch + 1} | loss: {loss.item():.7f} | '
                      f'{(time.time() - t0) / (i + 1):.4f}s/iter')
        t_train = time.time() - t0
        t1 = time.time(); vali_loss = float(exp.vali(vali_data, vali_loader, crit)); t_vali = time.time() - t1
        msg = f'Epoch: {epoch + 1} cost time: {t_train:.1f} | Train Loss: {np.average(losses):.7f} Vali Loss: {vali_loss:.7f}'
        if args.eval_test_each_epoch:
            msg += f' Test Loss: {float(exp.vali(test_data, test_loader, crit)):.7f}'
        print(msg)
        es(vali_loss, exp.model, local_dir)  # simpan checkpoint.pth lokal bila membaik
        if es.counter == 0:
            atomic_write(best, lambda p: shutil.copyfile(os.path.join(local_dir, 'checkpoint.pth'), p))
        hist.append(dict(epoch=epoch + 1, train_loss=float(np.average(losses)), vali_loss=vali_loss,
                         sec_train=round(t_train, 1), sec_vali=round(t_vali, 1), gpu=meta['gpu']))
        train_done = es.early_stop or epoch + 1 == args.train_epochs
        if es.early_stop:
            print('Early stopping')
        else:
            adjust_learning_rate(opt, epoch + 1, args)
        st = dict(model=exp.model.state_dict(), optim=opt.state_dict(), epoch=epoch + 1, history=hist,
                  es=(es.best_score, es.counter, es.val_loss_min, es.early_stop), train_done=train_done,
                  rng=rng_state())
        atomic_write(last, lambda p: torch.save(st, p))
        if os.environ.get('TAHAP2_UJI_PUTUS_SETELAH_EPOCH') == str(epoch + 1):
            print('>>> uji: mensimulasikan sesi putus'); sys.stdout.flush(); os._exit(1)

    if not os.path.exists(best):  # jaga-jaga: train_done tanpa best (seharusnya tidak terjadi)
        raise RuntimeError('best.pth tidak ditemukan')
    exp.model.load_state_dict(torch.load(best, map_location=exp.device))
    return hist


def eval_test(exp, args, future_off):
    """MSE/MAE uji (skala ternormalisasi, sama dengan exp.test) dengan future token aktif atau dimatikan."""
    _, tl = exp._get_data(flag='test'); exp.model.eval(); exp.model.future_off = future_off; se = ae = n = 0
    with torch.no_grad():
        for bx, by, bxm, bym in tl:
            bx, by, bxm, bym = [t.float().to(exp.device) for t in (bx, by, bxm, bym)]
            out = exp.model(bx, bxm, exp._build_dec_inp(by), bym)[:, -args.pred_len:, -1:]
            d = out - by[:, -args.pred_len:, -1:]; se += d.pow(2).sum().item(); ae += d.abs().sum().item(); n += d.numel()
    exp.model.future_off = False
    return dict(mse=se / n, mae=ae / n)


def benchmark(exp, args, n_iters, out_root, market, mode):
    """Ukur detik/iterasi latih dan validasi, lalu perkirakan waktu per epoch dan per run (10 epoch)."""
    _, tl = exp._get_data(flag='train'); _, vl = exp._get_data(flag='val')
    opt, crit = exp._select_optimizer(), exp._select_criterion()
    exp.model.train(); warm = 20; t0 = None
    for i, (bx, by, bxm, bym) in enumerate(tl):
        if i == warm:
            torch.cuda.synchronize() if torch.cuda.is_available() else None; t0 = time.time()
        if i >= warm + n_iters:
            break
        bx, by, bxm, bym = [t.float().to(exp.device) for t in (bx, by, bxm, bym)]
        opt.zero_grad()
        out = exp.model(bx, bxm, exp._build_dec_inp(by), bym)
        loss = crit(out[:, -args.pred_len:, -1:], by[:, -args.pred_len:, -1:]); loss.backward(); opt.step()
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    s_tr = (time.time() - t0) / n_iters
    exp.model.eval(); t0 = time.time(); nv = 0
    with torch.no_grad():
        for i, (bx, by, bxm, bym) in enumerate(vl):
            if i >= 100:
                break
            bx, by, bxm, bym = [t.float().to(exp.device) for t in (bx, by, bxm, bym)]
            exp.model(bx, bxm, exp._build_dec_inp(by), bym); nv += 1
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    s_va = (time.time() - t0) / max(nv, 1)
    ep = s_tr * len(tl) + s_va * len(vl)
    r = dict(market=market, mode=mode, gpu=gpu_name(), batch_size=args.batch_size, iters_per_epoch=len(tl),
             sec_per_iter=round(s_tr, 4), est_min_per_epoch=round(ep / 60, 1),
             est_min_per_run_10ep=round(ep * args.train_epochs / 60, 1), measured_utc=now())
    os.makedirs(os.path.join(out_root, 'benchmark'), exist_ok=True)
    save_json(os.path.join(out_root, 'benchmark', f'{market}_{mode}_{r["gpu"].replace(" ", "_")}.json'), r)
    print(json.dumps(r))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--market', required=True, choices=list(MARKETS)); p.add_argument('--mode', required=True, choices=list(MODES))
    p.add_argument('--seed', type=int, required=True); p.add_argument('--out_root', required=True)
    p.add_argument('--owner', default='?'); p.add_argument('--train_epochs', type=int, default=10)
    p.add_argument('--num_workers', type=int, default=2); p.add_argument('--benchmark_iters', type=int, default=0)
    p.add_argument('--eval_test_each_epoch', type=int, default=0)
    p.add_argument('--max_iters', type=int, default=0, help='uji kecil saja: batasi iterasi per epoch')
    p.add_argument('--set', action='append', default=[], help='uji kecil saja: override argumen run.py, k=v')
    cli = p.parse_args()
    run_id = f'{cli.market}_{cli.mode}_s{cli.seed}'
    args = build_args(cli.market, cli.mode, cli)
    args.eval_test_each_epoch, args.max_iters = cli.eval_test_each_epoch, cli.max_iters

    if cli.benchmark_iters:
        seed_all(cli.seed); benchmark(__import__('exp.exp_long_term_forecasting', fromlist=['x']).Exp_Long_Term_Forecast(args),
                                      args, cli.benchmark_iters, cli.out_root, cli.market, cli.mode)
        return 0

    run_dir = os.path.join(cli.out_root, 'runs', run_id); os.makedirs(run_dir, exist_ok=True)
    if os.path.exists(os.path.join(run_dir, 'SELESAI.json')):
        print(f'{run_id}: sudah selesai, dilewati'); return 10
    lock = Lock(run_dir, cli.owner)
    if not lock.acquire():
        print(f'{run_id}: sedang dikerjakan sesi lain ({load_json(lock.path)}), dilewati'); return 11
    try:
        meta = dict(run_id=run_id, market=cli.market, mode=cli.mode, seed=cli.seed, **env_info())
        attempts = (load_json(os.path.join(run_dir, 'attempts.json')) or []) + [
            dict(owner=cli.owner, start_utc=now(), gpu=meta['gpu'], host=socket.gethostname())]
        save_json(os.path.join(run_dir, 'attempts.json'), attempts)
        print(f'>>> {run_id} | percobaan ke-{len(attempts)} | {cli.owner} | {meta["gpu"]} | commit {meta["commit"]}')

        from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
        seed_all(cli.seed)  # sebelum model dibangun, sama seperti run.py
        exp = Exp_Long_Term_Forecast(args)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        setting = f'{run_id}_' + args.des
        local_dir = os.path.join('./checkpoints', setting); os.makedirs(local_dir, exist_ok=True)
        t0 = time.time()
        hist = train_resumable(exp, args, run_dir, local_dir, meta)
        t1 = time.time(); exp.test(setting); t_test = time.time() - t1
        extra = {}
        if getattr(exp.model, 'future_gate', 0):  # nilai gate + skenario prakiraan masa depan tidak tersedia
            extra['gate_tanh_per_layer'] = torch.tanh(exp.model.fut_gates.detach()).cpu().tolist()
            extra['test_full'], extra['test_future_off'] = eval_test(exp, args, False), eval_test(exp, args, True)
            print(f">>> gate {extra['gate_tanh_per_layer']} | uji tanpa masa depan {extra['test_future_off']}")

        res = os.path.join('./results', setting)
        for f in ('pred.npy', 'true.npy'):
            atomic_write(os.path.join(run_dir, f), lambda p, f=f: shutil.copyfile(os.path.join(res, f), p))
        mae, mse, rmse, mape, mspe = np.load(os.path.join(res, 'metrics.npy')).tolist()
        vali = [h['vali_loss'] for h in hist]
        metrics = dict(meta, owner=cli.owner, test_mse=mse, test_mae=mae, test_rmse=rmse, test_mape=mape, test_mspe=mspe,
                       vali_mse_best=min(vali), epoch_best=vali.index(min(vali)) + 1, epochs_run=len(hist),
                       sec_train_total=round(sum(h['sec_train'] for h in hist), 1),
                       sec_per_epoch=round(np.mean([h['sec_train'] for h in hist]), 1), sec_test=round(t_test, 1),
                       gpus_used=sorted({h['gpu'] for h in hist}), attempts=len(attempts),
                       max_mem_alloc_MiB_last_attempt=round(torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else None,
                       n_params=sum(p.numel() for p in exp.model.parameters()),
                       args={k: v for k, v in vars(args).items() if isinstance(v, (int, float, str, bool))},
                       history=hist, finished_utc=now(), **extra)
        save_json(os.path.join(run_dir, 'metrics.json'), metrics)
        save_json(os.path.join(run_dir, 'SELESAI.json'), dict(run_id=run_id, owner=cli.owner, finished_utc=now(),
                                                              test_mse=mse, vali_mse_best=min(vali)))
        os.remove(os.path.join(run_dir, 'last.pth'))  # state latih tidak diperlukan lagi; best.pth disimpan
        print(f'>>> {run_id} SELESAI | vali MSE terbaik {min(vali):.5f} | uji MSE {mse:.4f} MAE {mae:.4f} | '
              f'{(time.time() - t0) / 60:.1f} menit di percobaan ini')
        return 0
    finally:
        lock.release()


if __name__ == '__main__':
    sys.exit(main())
