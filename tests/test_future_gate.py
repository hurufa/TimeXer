# Uji unit --future_gate/--future_drop: varian lama tidak berubah (vs commit 842dce7), gate=0 setara none di awal,
# tanpa kebocoran target, dropout hanya aktif saat latih, future_off memutus pengaruh eksogen masa depan.
# Jalankan dari root repo: git show 842dce7:models/TimeXer.py > /tmp/TimeXer_842dce7.py && python tests/test_future_gate.py /tmp/TimeXer_842dce7.py
import sys, types, importlib.util, torch
sys.path.insert(0, '.')
from models.TimeXer import Model as New
spec = importlib.util.spec_from_file_location('old', sys.argv[1]); old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
def cfg(fe, g=0, p=0.0):
    return types.SimpleNamespace(task_name='long_term_forecast', features='MS', seq_len=168, pred_len=24, label_len=48,
        use_norm=1, patch_len=24, enc_in=3, d_model=64, d_ff=64, n_heads=4, e_layers=2, factor=1, dropout=0.1,
        activation='gelu', embed='timeF', freq='h', future_exo=fe, future_gate=g, future_drop=p)
B=8; torch.manual_seed(0)
x=torch.randn(B,168,3); xm=torch.randn(B,168,4); y=torch.randn(B,72,3); ym=torch.randn(B,72,4)
def dec(y):
    d=torch.zeros_like(y[:,-24:,:]); d[:,:,:-1]=y[:,-24:,:-1]; return torch.cat([y[:,:48,:],d],1)
ok=True
def check(name, cond):
    global ok; ok &= bool(cond); print(f"{'OK ' if cond else 'GAGAL'} {name}")
# 1. varian lama identik dengan versi sebelumnya (bobot dan keluaran)
for fe in ['none','extend','cross','cross_shuffle']:
    torch.manual_seed(1); a=old.Model(cfg(fe)).eval(); torch.manual_seed(1); b=New(cfg(fe)).eval()
    check(f'{fe}: keluaran sama dengan 842dce7', torch.equal(a(x,xm,dec(y),ym), b(x,xm,dec(y),ym)))
# 2. gate: inisialisasi modul lain identik dengan cross, gate mulai 0 -> keluaran = none (tanpa masa depan)
torch.manual_seed(1); c=New(cfg('cross')).eval(); torch.manual_seed(1); g=New(cfg('cross',1,0.3)).eval()
torch.manual_seed(1); n=New(cfg('none')).eval()
sc, sg = c.state_dict(), g.state_dict()
check('bobot gate identik dengan cross kecuali fut_gates', set(sg)-set(sc)=={'fut_gates'} and all(torch.equal(sc[k],sg[k]) for k in sc))
check('tambahan parameter = e_layers', sum(p.numel() for p in g.parameters())-sum(p.numel() for p in c.parameters())==2)
out=g(x,xm,dec(y),ym)
check('gate=0: keluaran sama dengan none', torch.allclose(out, n(x,xm,dec(y),ym), atol=1e-6))
with torch.no_grad(): g.fut_gates.fill_(0.7)
out=g(x,xm,dec(y),ym)
y2=y.clone(); y2[:,-24:,-1]+=100
check('tidak bocor target horizon', torch.equal(out, g(x,xm,dec(y2),ym)))
y3=y.clone(); y3[:,-24:,:-1]+=1
check('peka eksogen masa depan saat gate != 0', (g(x,xm,dec(y3),ym)-out).abs().max()>1e-3)
g.future_off=True
check('future_off: eksogen masa depan tidak berpengaruh', torch.equal(g(x,xm,dec(y),ym), g(x,xm,dec(y3),ym)))
g.future_off=False
# 3. dropout: eval deterministik; train p=1 => tidak peka masa depan
check('eval deterministik', torch.equal(g(x,xm,dec(y),ym), g(x,xm,dec(y),ym)))
torch.manual_seed(1); d=New(cfg('cross',1,1.0)); d.load_state_dict(g.state_dict()); d.train()
torch.manual_seed(5); o1=d(x,xm,dec(y),ym); torch.manual_seed(5); o2=d(x,xm,dec(y3),ym)
check('latih p=1: future token selalu dibuang', torch.equal(o1,o2))
# 4. gradien sampai ke gate dan cabang masa depan
g.train(); g(x,xm,dec(y),ym).pow(2).mean().backward()
check('gradien gate dan fut_embedding tidak nol', g.fut_gates.grad.abs().sum()>0 and g.fut_embedding.value_embedding.weight.grad.abs().sum()>0)
# 5. konfigurasi salah ditolak
for bad in [cfg('extend',1), cfg('cross',0,0.3)]:
    try: New(bad); check(f'ditolak: {bad.future_exo} g={bad.future_gate} p={bad.future_drop}', False)
    except AssertionError: check(f'ditolak: {bad.future_exo} g={bad.future_gate} p={bad.future_drop}', True)
print('SEMUA LULUS' if ok else 'ADA YANG GAGAL'); sys.exit(0 if ok else 1)
