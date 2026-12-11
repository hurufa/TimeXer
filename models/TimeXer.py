import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import DataEmbedding_inverted, PositionalEmbedding
import numpy as np


class FlattenHead(nn.Module):
    def __init__(self, n_vars, nf, target_window, head_dropout=0):
        super().__init__()
        self.n_vars = n_vars
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):  # x: [bs x nvars x d_model x patch_num]
        x = self.flatten(x)
        x = self.linear(x)
        x = self.dropout(x)
        return x


class EnEmbedding(nn.Module):
    def __init__(self, n_vars, d_model, patch_len, dropout, n_global=1):
        super(EnEmbedding, self).__init__()
        # Patching
        self.patch_len = patch_len

        self.value_embedding = nn.Linear(patch_len, d_model, bias=False)
        self.glb_token = nn.Parameter(torch.randn(1, n_vars, n_global, d_model))  # celah C: n_global token (asli 1)
        self.position_embedding = PositionalEmbedding(d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # do patching
        n_vars = x.shape[1]
        glb = self.glb_token.repeat((x.shape[0], 1, 1, 1))

        x = x.unfold(dimension=-1, size=self.patch_len, step=self.patch_len)
        x = torch.reshape(x, (x.shape[0] * x.shape[1], x.shape[2], x.shape[3]))
        # Input encoding
        x = self.value_embedding(x) + self.position_embedding(x)
        x = torch.reshape(x, (-1, n_vars, x.shape[-2], x.shape[-1]))
        x = torch.cat([x, glb], dim=2)
        x = torch.reshape(x, (x.shape[0] * x.shape[1], x.shape[2], x.shape[3]))
        return self.dropout(x), n_vars


class Encoder(nn.Module):
    def __init__(self, layers, norm_layer=None, projection=None):
        super(Encoder, self).__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = norm_layer
        self.projection = projection

    def forward(self, x, cross, x_mask=None, cross_mask=None, tau=None, delta=None, fut=None, fut_gates=None,
                fut_keep=None):
        for i, layer in enumerate(self.layers):
            g = None if fut is None else fut_gates[i]
            x = layer(x, cross, x_mask=x_mask, cross_mask=cross_mask, tau=tau, delta=delta, fut=fut, fut_gate=g,
                      fut_keep=fut_keep)

        if self.norm is not None:
            x = self.norm(x)

        if self.projection is not None:
            x = self.projection(x)
        return x


class EncoderLayer(nn.Module):
    def __init__(self, self_attention, cross_attention, d_model, d_ff=None,
                 dropout=0.1, activation="relu", n_global=1):
        super(EncoderLayer, self).__init__()
        self.G = n_global  # jumlah global token di ujung deret token endogen (celah C)
        d_ff = d_ff or 4 * d_model
        self.self_attention = self_attention
        self.cross_attention = cross_attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x, cross, x_mask=None, cross_mask=None, tau=None, delta=None, fut=None, fut_gate=None,
                fut_keep=None):
        B, L, D = cross.shape
        x = x + self.dropout(self.self_attention(
            x, x, x,
            attn_mask=x_mask,
            tau=tau, delta=None
        )[0])
        x = self.norm1(x)

        G = self.G
        x_glb_ori = x[:, -G:, :]  # [B*n_vars, G, D]; G = 1 identik dengan x[:, -1, :].unsqueeze(1)
        x_glb = torch.reshape(x_glb_ori, (B, -1, D))
        x_glb_attn = self.dropout(self.cross_attention(
            x_glb, cross, cross,
            attn_mask=cross_mask,
            tau=tau, delta=delta
        )[0])
        x_glb_attn = torch.reshape(x_glb_attn, (-1, G, D))
        x_glb = x_glb_ori + x_glb_attn
        if fut is not None:
            # Celah B, cabang future token bergerbang: softmax terpisah dari token riwayat (bobot cross_attention
            # dipakai bersama), dikali tanh(gate) per layer dan fut_keep per sampel (0 = future token dibuang).
            f = self.dropout(self.cross_attention(x_glb.reshape(B, -1, D), fut, fut, attn_mask=None,
                                                  tau=tau, delta=delta)[0])
            f = f.reshape(-1, G, D)
            x_glb = x_glb + torch.tanh(fut_gate) * fut_keep.view(-1, 1, 1) * f
        x_glb = self.norm2(x_glb)

        y = x = torch.cat([x[:, :-G, :], x_glb], dim=1)

        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))

        return self.norm3(x + y)


class Model(nn.Module):

    def __init__(self, configs):
        super(Model, self).__init__()
        self.task_name = configs.task_name
        self.features = configs.features
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.use_norm = configs.use_norm
        self.patch_len = configs.patch_len
        self.patch_num = int(configs.seq_len // configs.patch_len)
        self.n_vars = 1 if configs.features == 'MS' else configs.enc_in
        # Embedding
        self.n_global = int(getattr(configs, 'n_global', 1))
        self.en_embedding = EnEmbedding(self.n_vars, configs.d_model, self.patch_len, configs.dropout, self.n_global)

        self.ex_embedding = DataEmbedding_inverted(configs.seq_len, configs.d_model, configs.embed, configs.freq,
                                                   configs.dropout)

        # Encoder-only architecture
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                      output_attention=False),
                        configs.d_model, configs.n_heads),
                    AttentionLayer(
                        FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                      output_attention=False),
                        configs.d_model, configs.n_heads),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation,
                    n_global=self.n_global,
                )
                for l in range(configs.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model)
        )
        self.head_nf = configs.d_model * (self.patch_num + self.n_global)
        self.head = FlattenHead(configs.enc_in, self.head_nf, configs.pred_len,
                                head_dropout=configs.dropout)

        # Celah B: eksogen masa depan (prakiraan day-ahead untuk horizon). Modul dibuat paling
        # akhir agar inisialisasi modul lain identik dengan TimeXer asli untuk seed yang sama.
        self.future_exo = getattr(configs, 'future_exo', 'none')
        if self.future_exo != 'none':
            assert configs.features == 'MS', '--future_exo hanya untuk features MS (target kolom terakhir)'
        if self.future_exo == 'extend':
            # pembanding sederhana: jendela eksogen 168+24 lewat satu proyeksi bersama
            self.ex_embedding = DataEmbedding_inverted(configs.seq_len + configs.pred_len, configs.d_model,
                                                       configs.embed, configs.freq, configs.dropout)
        elif self.future_exo in ('cross', 'cross_shuffle'):
            # usulan: token eksogen masa depan dengan proyeksi sendiri, ikut cross-attention
            self.fut_embedding = DataEmbedding_inverted(configs.pred_len, configs.d_model,
                                                        configs.embed, configs.freq, configs.dropout)
        # Usulan lanjutan (no. 7 dan 8): gate per layer (mulai 0, jadi awal latih = TimeXer tanpa masa depan)
        # dan future-token dropout dengan peluang future_drop saat latih. Hanya untuk cross.
        self.future_gate = int(getattr(configs, 'future_gate', 0))
        self.future_drop = float(getattr(configs, 'future_drop', 0.0))
        self.future_off = False  # True saat evaluasi skenario "prakiraan masa depan tidak tersedia"
        # Tahap 3, isolasi sumber perbaikan (hanya extend). 'swap' ditangani di Dataset_Custom.
        self.future_part = getattr(configs, 'future_part', 'both')
        assert self.future_part == 'both' or self.future_exo == 'extend', '--future_part hanya untuk --future_exo extend'
        assert self.future_drop == 0 or self.future_gate, '--future_drop butuh --future_gate 1'
        if self.future_gate:
            assert self.future_exo == 'cross' and self.n_vars == 1, '--future_gate hanya untuk --future_exo cross (MS)'
            self.fut_gates = nn.Parameter(torch.zeros(configs.e_layers))

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        if self.use_norm:
            # Normalization from Non-stationary Transformer
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc /= stdev

        _, _, N = x_enc.shape

        en_embed, n_vars = self.en_embedding(x_enc[:, :, -1].unsqueeze(-1).permute(0, 2, 1))
        if self.future_exo == 'none':
            ex_embed = self.ex_embedding(x_enc[:, :, :-1], x_mark_enc)
        else:
            fut = x_dec[:, -self.pred_len:, :-1]          # eksogen horizon (target tidak ikut)
            fut_mark = x_mark_dec[:, -self.pred_len:, :]  # fitur kalender horizon
            if self.use_norm:  # skala sama dengan eksogen riwayat
                fut = (fut - means[:, :, :-1]) / stdev[:, :, :-1]
            if self.future_exo == 'cross_shuffle':
                # kontrol: nilai eksogen milik sampel lain dalam batch (parameter sama, informasi salah)
                fut = torch.roll(fut, shifts=1, dims=0)
            if self.future_part == 'cal':    # kalender saja: prakiraan = rerata riwayat (0 setelah normalisasi)
                fut = torch.zeros_like(fut)
            elif self.future_part == 'fc':   # prakiraan saja: kalender horizon dinolkan
                fut_mark = torch.zeros_like(fut_mark)
            if self.future_exo == 'extend':
                ex_embed = self.ex_embedding(torch.cat([x_enc[:, :, :-1], fut], 1),
                                             torch.cat([x_mark_enc, fut_mark], 1))
            elif self.future_gate:
                B = x_enc.shape[0]
                keep = torch.ones(B, device=x_enc.device)
                if self.training and self.future_drop > 0:
                    keep = (torch.rand(B, device=x_enc.device) >= self.future_drop).float()
                if self.future_off:
                    keep = torch.zeros(B, device=x_enc.device)
                enc_out = self.encoder(en_embed, self.ex_embedding(x_enc[:, :, :-1], x_mark_enc),
                                       fut=self.fut_embedding(fut, fut_mark), fut_gates=self.fut_gates, fut_keep=keep)
                return self._head(enc_out, n_vars, means if self.use_norm else None, stdev if self.use_norm else None)
            else:
                ex_embed = torch.cat([self.ex_embedding(x_enc[:, :, :-1], x_mark_enc),
                                      self.fut_embedding(fut, fut_mark)], 1)

        enc_out = self.encoder(en_embed, ex_embed)
        return self._head(enc_out, n_vars, means if self.use_norm else None, stdev if self.use_norm else None)

    def _head(self, enc_out, n_vars, means, stdev):
        enc_out = torch.reshape(
            enc_out, (-1, n_vars, enc_out.shape[-2], enc_out.shape[-1]))
        # z: [bs x nvars x d_model x patch_num]
        enc_out = enc_out.permute(0, 1, 3, 2)

        dec_out = self.head(enc_out)  # z: [bs x nvars x target_window]
        dec_out = dec_out.permute(0, 2, 1)

        if self.use_norm:
            # De-Normalization from Non-stationary Transformer
            dec_out = dec_out * (stdev[:, 0, -1:].unsqueeze(1).repeat(1, self.pred_len, 1))
            dec_out = dec_out + (means[:, 0, -1:].unsqueeze(1).repeat(1, self.pred_len, 1))

        return dec_out


    def forecast_multi(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        if self.use_norm:
            # Normalization from Non-stationary Transformer
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc /= stdev

        _, _, N = x_enc.shape

        en_embed, n_vars = self.en_embedding(x_enc.permute(0, 2, 1))
        ex_embed = self.ex_embedding(x_enc, x_mark_enc)

        enc_out = self.encoder(en_embed, ex_embed)
        enc_out = torch.reshape(
            enc_out, (-1, n_vars, enc_out.shape[-2], enc_out.shape[-1]))
        # z: [bs x nvars x d_model x patch_num]
        enc_out = enc_out.permute(0, 1, 3, 2)

        dec_out = self.head(enc_out)  # z: [bs x nvars x target_window]
        dec_out = dec_out.permute(0, 2, 1)

        if self.use_norm:
            # De-Normalization from Non-stationary Transformer
            dec_out = dec_out * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
            dec_out = dec_out + (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))

        return dec_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            if self.features == 'M':
                dec_out = self.forecast_multi(x_enc, x_mark_enc, x_dec, x_mark_dec)
                return dec_out[:, -self.pred_len:, :]  # [B, L, D]
            else:
                dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
                return dec_out[:, -self.pred_len:, :]  # [B, L, D]
        else:
            return None