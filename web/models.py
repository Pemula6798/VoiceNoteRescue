"""Model untuk web VoiceNote Rescue.

Kode di file ini SAMA dengan kode di notebook voicenote_rescue_training.ipynb
(Wiener filter, Wave-U-Net, CRN, DCCRN, dan inferensi overlap-add), supaya
checkpoint hasil training di notebook bisa langsung dimuat oleh web.
Wiener filter hanya butuh numpy; PyTorch baru di-import saat model deep learning dipilih.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

EPS = 1e-12


def rms_db(x):
    return float(10 * np.log10(np.mean(x**2) + EPS))


def level_gain(x, target_dbfs):
    return float(10 ** ((target_dbfs - rms_db(x)) / 20))


# ============================================================ Wiener filter (numpy)
def _hann(n: int) -> np.ndarray:
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)  # periodic


def stft_np(x: np.ndarray, n_fft: int = 512, hop: int = 128) -> np.ndarray:
    w = _hann(n_fft)
    pad = n_fft // 2
    xp = np.pad(x.astype(np.float64), (pad, pad))
    n_frames = 1 + (len(xp) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = xp[idx] * w[None, :]
    return np.fft.rfft(frames, axis=1)  # (T, F)


def istft_np(spec: np.ndarray, length: int, n_fft: int = 512, hop: int = 128) -> np.ndarray:
    w = _hann(n_fft)
    pad = n_fft // 2
    frames = np.fft.irfft(spec, n=n_fft, axis=1) * w[None, :]
    n_frames = spec.shape[0]
    out_len = (n_frames - 1) * hop + n_fft
    y = np.zeros(out_len)
    norm = np.zeros(out_len)
    for t in range(n_frames):
        y[t * hop : t * hop + n_fft] += frames[t]
        norm[t * hop : t * hop + n_fft] += w**2
    y = np.where(norm > 1e-8, y / np.maximum(norm, 1e-8), 0.0)
    return y[pad : pad + length]


def wiener_enhance(
    x: np.ndarray,
    n_fft: int = 512,
    hop: int = 128,
    alpha: float = 0.98,
    gain_floor: float = 0.1,
    noise_quantile: float = 0.15,
) -> np.ndarray:
    """Bersihkan satu sinyal mono (float, 16 kHz). Mengembalikan float32 dengan panjang sama."""
    x = np.asarray(x, dtype=np.float64)
    spec = stft_np(x, n_fft, hop)
    power = np.abs(spec) ** 2
    frame_energy = power.sum(axis=1)
    n_noise = max(1, int(round(noise_quantile * len(frame_energy))))
    quiet = np.argsort(frame_energy, kind="stable")[:n_noise]
    noise = power[quiet].mean(axis=0) + 1e-10

    gains = np.empty_like(power)
    prev_clean = np.zeros(power.shape[1])
    for t in range(power.shape[0]):
        post = power[t] / noise
        ml = np.maximum(post - 1.0, 0.0)
        xi = ml if t == 0 else alpha * (prev_clean / noise) + (1 - alpha) * ml
        g = np.maximum(xi / (1.0 + xi), gain_floor)
        gains[t] = g
        prev_clean = g**2 * power[t]
    return istft_np(spec * gains, len(x), n_fft, hop).astype(np.float32)


class WienerFilter:
    """Pembungkus agar Wiener bisa dipanggil seperti model lain di evaluasi."""

    name = "wiener"

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return wiener_enhance(x, **self.kwargs)

# ============================================================ model deep learning (PyTorch)
def _torch_models():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class WaveUNet(nn.Module):
        def __init__(self, num_layers: int = 10, base_channels: int = 24, down_kernel: int = 15, up_kernel: int = 5):
            super().__init__()
            self.L = num_layers
            C = base_channels
            self.down = nn.ModuleList()
            in_ch = 1
            for i in range(num_layers):
                out = C * (i + 1)
                self.down.append(nn.Sequential(nn.Conv1d(in_ch, out, down_kernel, padding=down_kernel // 2), nn.LeakyReLU(0.2)))
                in_ch = out
            self.bottleneck = nn.Sequential(
                nn.Conv1d(in_ch, C * (num_layers + 1), down_kernel, padding=down_kernel // 2), nn.LeakyReLU(0.2)
            )
            self.up = nn.ModuleList()
            ch = C * (num_layers + 1)
            for i in reversed(range(num_layers)):
                skip = C * (i + 1)
                self.up.append(nn.Sequential(nn.Conv1d(ch + skip, skip, up_kernel, padding=up_kernel // 2), nn.LeakyReLU(0.2)))
                ch = skip
            self.out = nn.Conv1d(ch + 1, 1, kernel_size=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """x: (B, T) -> (B, T)"""
            T = x.shape[-1]
            m = 2**self.L
            pad = (m - T % m) % m
            h = F.pad(x.unsqueeze(1), (0, pad))
            inp = h
            skips = []
            for blk in self.down:
                h = blk(h)
                skips.append(h)
                h = h[:, :, ::2]  # decimation
            h = self.bottleneck(h)
            for blk, s in zip(self.up, reversed(skips)):
                h = F.interpolate(h, size=s.shape[-1], mode="linear", align_corners=False)
                h = blk(torch.cat([h, s], dim=1))
            y = torch.tanh(self.out(torch.cat([h, inp], dim=1)))
            return y[:, 0, :T]


    class CRN(nn.Module):
        def __init__(
            self,
            n_fft: int = 320,
            hop: int = 160,
            channels: list[int] | tuple[int, ...] = (16, 32, 64, 128, 256),
            lstm_hidden: int = 1024,
            lstm_layers: int = 2,
            output: str = "mask",
        ):
            super().__init__()
            assert output in ("mask", "mapping")
            self.n_fft, self.hop, self.output = n_fft, hop, output
            self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
            n_bins = n_fft // 2 + 1
            freqs = [n_bins]
            for _ in channels:
                freqs.append((freqs[-1] - 3) // 2 + 1)
            self.freqs = freqs

            self.enc = nn.ModuleList()
            in_ch = 1
            for c in channels:
                self.enc.append(nn.ModuleDict({
                    "conv": nn.Conv2d(in_ch, c, kernel_size=(2, 3), stride=(1, 2)),
                    "bn": nn.BatchNorm2d(c),
                }))
                in_ch = c

            feat = channels[-1] * freqs[-1]
            self.lstm = nn.LSTM(feat, lstm_hidden, num_layers=lstm_layers, batch_first=True)
            self.proj = nn.Identity() if lstm_hidden == feat else nn.Linear(lstm_hidden, feat)

            self.dec = nn.ModuleList()
            rev = list(channels)[::-1]
            for j, c in enumerate(rev):
                out_c = rev[j + 1] if j + 1 < len(rev) else 1
                f_in, f_target = freqs[-1 - j], freqs[-2 - j]
                out_pad = f_target - ((f_in - 1) * 2 + 3)
                assert out_pad in (0, 1), "Ukuran frekuensi decoder tidak cocok"
                last = j == len(rev) - 1
                self.dec.append(nn.ModuleDict({
                    "conv": nn.ConvTranspose2d(2 * c, out_c, kernel_size=(2, 3), stride=(1, 2), output_padding=(0, out_pad)),
                    "bn": nn.Identity() if last else nn.BatchNorm2d(out_c),
                }))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """x: (B, T) -> (B, T)"""
            length = x.shape[-1]
            spec = torch.stft(x, self.n_fft, self.hop, window=self.window, center=True, return_complex=True)  # (B,F,N)
            mag = spec.abs()
            h = torch.log1p(mag).transpose(1, 2).unsqueeze(1)  # (B,1,N,F)
            n_frames = h.shape[2]

            skips = []
            for blk in self.enc:
                h = F.pad(h, (0, 0, 1, 0))  # kausal: tambah 1 frame di masa lalu
                h = F.elu(blk["bn"](blk["conv"](h)))
                skips.append(h)

            B, C, N, Fq = h.shape
            r = h.permute(0, 2, 1, 3).reshape(B, N, C * Fq)
            r, _ = self.lstm(r)
            r = self.proj(r)
            h = r.reshape(B, N, C, Fq).permute(0, 2, 1, 3)

            for j, blk in enumerate(self.dec):
                h = blk["conv"](torch.cat([h, skips[-1 - j]], dim=1))
                h = h[:, :, :n_frames, :]  # buang frame tambahan (kausal)
                if j < len(self.dec) - 1:
                    h = F.elu(blk["bn"](h))

            out = h.squeeze(1).transpose(1, 2).float()  # (B,F,N); float32 juga saat AMP
            if self.output == "mask":
                est = spec * torch.sigmoid(out)  # mask real pada magnitudo, fase tetap fase noisy
            else:
                est = torch.polar(F.softplus(out), torch.angle(spec))
            return torch.istft(est, self.n_fft, self.hop, window=self.window, center=True, length=length)


    def ccat(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Concat dua tensor kompleks (format [real, imag] di dim 1) dengan benar."""
        ar, ai = a.chunk(2, dim=1)
        br, bi = b.chunk(2, dim=1)
        return torch.cat([ar, br, ai, bi], dim=1)


    class ComplexConv2d(nn.Module):
        def __init__(self, in_c: int, out_c: int, kernel=(5, 2), stride=(2, 1), padding=(2, 0)):
            super().__init__()
            self.re = nn.Conv2d(in_c, out_c, kernel, stride, padding)
            self.im = nn.Conv2d(in_c, out_c, kernel, stride, padding)

        def forward(self, x):  # x: (B, 2*in_c, F, T)
            x = F.pad(x, (1, 0))  # kausal di sumbu waktu (kernel waktu = 2)
            xr, xi = x.chunk(2, dim=1)
            return torch.cat([self.re(xr) - self.im(xi), self.re(xi) + self.im(xr)], dim=1)


    class ComplexConvTranspose2d(nn.Module):
        def __init__(self, in_c: int, out_c: int, kernel=(5, 2), stride=(2, 1), padding=(2, 0), output_padding=(1, 0)):
            super().__init__()
            self.re = nn.ConvTranspose2d(in_c, out_c, kernel, stride, padding, output_padding)
            self.im = nn.ConvTranspose2d(in_c, out_c, kernel, stride, padding, output_padding)

        def forward(self, x):
            xr, xi = x.chunk(2, dim=1)
            y = torch.cat([self.re(xr) - self.im(xi), self.re(xi) + self.im(xr)], dim=1)
            return y[..., :-1]  # buang frame waktu tambahan (kausal)


    class ComplexLSTM(nn.Module):
        def __init__(self, input_size: int, hidden: int, num_layers: int, proj: int):
            super().__init__()
            self.layers = nn.ModuleList()
            size = input_size
            for _ in range(num_layers):
                self.layers.append(nn.ModuleDict({
                    "re": nn.LSTM(size, hidden, batch_first=True),
                    "im": nn.LSTM(size, hidden, batch_first=True),
                }))
                size = hidden
            self.proj_re = nn.Linear(hidden, proj)
            self.proj_im = nn.Linear(hidden, proj)

        def forward(self, xr, xi):  # (B, T, D)
            for l in self.layers:
                rr, _ = l["re"](xr)
                ii, _ = l["im"](xi)
                ri, _ = l["im"](xr)
                ir, _ = l["re"](xi)
                xr, xi = rr - ii, ir + ri
            return self.proj_re(xr), self.proj_im(xi)


    class DCCRN(nn.Module):
        def __init__(
            self,
            n_fft: int = 512,
            win_length: int = 400,
            hop: int = 100,
            channels: list[int] | tuple[int, ...] = (16, 32, 64, 128, 256, 256),
            rnn_units: int = 256,
            rnn_layers: int = 2,
        ):
            super().__init__()
            self.n_fft, self.win, self.hop = n_fft, win_length, hop
            self.register_buffer("window", torch.hann_window(win_length).sqrt(), persistent=False)
            cc = [c // 2 for c in channels]  # jumlah kanal kompleks
            n_freq = n_fft // 2  # tanpa bin DC
            assert n_freq % (2 ** len(cc)) == 0, "n_fft/2 harus habis dibagi 2^jumlah_lapisan"

            self.enc = nn.ModuleList()
            in_c = 1
            for c in cc:
                self.enc.append(nn.ModuleDict({"conv": ComplexConv2d(in_c, c), "bn": nn.BatchNorm2d(2 * c), "act": nn.PReLU()}))
                in_c = c

            f_last = n_freq // (2 ** len(cc))
            feat = cc[-1] * f_last
            self.rnn = ComplexLSTM(feat, rnn_units // 2, rnn_layers, proj=feat)

            self.dec = nn.ModuleList()
            rev = cc[::-1]
            for j, c in enumerate(rev):
                out_c = rev[j + 1] if j + 1 < len(rev) else 1
                last = j == len(rev) - 1
                self.dec.append(nn.ModuleDict({
                    "conv": ComplexConvTranspose2d(2 * c, out_c),
                    "bn": nn.Identity() if last else nn.BatchNorm2d(2 * out_c),
                    "act": nn.Identity() if last else nn.PReLU(),
                }))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """x: (B, T) -> (B, T)"""
            length = x.shape[-1]
            spec = torch.stft(x, self.n_fft, self.hop, self.win, window=self.window, center=True, return_complex=True)
            spec = spec[:, 1:]  # buang DC -> (B, 256, N)
            h = torch.stack([spec.real, spec.imag], dim=1)  # (B, 2, F, N)

            skips = []
            for blk in self.enc:
                h = blk["act"](blk["bn"](blk["conv"](h)))
                skips.append(h)

            B, C2, Fq, N = h.shape
            hr, hi = h.chunk(2, dim=1)  # (B, C, F, N)
            hr = hr.permute(0, 3, 1, 2).reshape(B, N, -1)
            hi = hi.permute(0, 3, 1, 2).reshape(B, N, -1)
            hr, hi = self.rnn(hr, hi)
            hr = hr.reshape(B, N, C2 // 2, Fq).permute(0, 2, 3, 1)
            hi = hi.reshape(B, N, C2 // 2, Fq).permute(0, 2, 3, 1)
            h = torch.cat([hr, hi], dim=1)

            for j, blk in enumerate(self.dec):
                h = blk["act"](blk["bn"](blk["conv"](ccat(h, skips[-1 - j]))))

            mr, mi = h[:, 0].float(), h[:, 1].float()  # (B, F, N); float32 juga saat AMP
            mag = torch.sqrt(mr**2 + mi**2 + 1e-8)
            m = torch.complex(mr, mi) * (torch.tanh(mag) / mag)
            est = spec * m
            dc = torch.zeros_like(est[:, :1])
            est = torch.cat([dc, est], dim=1)  # kembalikan bin DC (nol)
            return torch.istft(est, self.n_fft, self.hop, self.win, window=self.window, center=True, length=length)

    return {"wave_unet": WaveUNet, "crn": CRN, "dccrn": DCCRN}


_MODELS = None


def build_model(arch, **kwargs):
    global _MODELS
    if _MODELS is None:
        _MODELS = _torch_models()
    return _MODELS[arch](**kwargs)


# ============================================================ inferensi
def _window(n: int) -> np.ndarray:
    # Hann tanpa nilai nol di ujung agar normalisasi overlap-add aman
    return (0.5 - 0.5 * np.cos(2 * np.pi * (np.arange(n) + 0.5) / n)).astype(np.float32)


class Enhancer:
    def __init__(self, model, device: str = "cpu", sr: int = 16000, chunk_seconds: float = 3.0,
                 overlap: float = 0.5, batch_size: int = 8, level_dbfs: float = -25.0):
        self.model = model.to(device).eval()
        self.device = device
        self.sr = sr
        self.chunk = int(round(chunk_seconds * sr))
        self.hop = max(1, int(round(self.chunk * (1 - overlap))))
        self.batch_size = batch_size
        self.level_dbfs = level_dbfs

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str = "cpu", **kw) -> "Enhancer":
        import torch

        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
        model = build_model(ckpt["arch"], **ckpt["model_kwargs"])
        model.load_state_dict(ckpt["state_dict"])
        inf = ckpt.get("config", {}).get("inference", {})
        kw.setdefault("chunk_seconds", inf.get("chunk_seconds", 3.0))
        kw.setdefault("overlap", inf.get("overlap", 0.5))
        kw.setdefault("level_dbfs", ckpt.get("config", {}).get("level_norm_dbfs", -25.0))
        kw.setdefault("sr", ckpt.get("config", {}).get("sample_rate", 16000))
        enh = cls(model, device=device, **kw)
        enh.meta = {k: ckpt.get(k) for k in ("arch", "scenario", "epoch", "seed", "val")}
        return enh

    def _run(self, batch: np.ndarray) -> np.ndarray:
        import torch

        with torch.no_grad():
            x = torch.from_numpy(batch).to(self.device)
            return self.model(x).float().cpu().numpy()

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        n = len(x)
        if n == 0:
            return x
        g = level_gain(x, self.level_dbfs)
        xn = x * g
        if n <= self.chunk:
            y = self._run(np.pad(xn, (0, self.chunk - n))[None])[0, :n]
            return (y / g).astype(np.float32)

        n_chunks = int(np.ceil((n - self.chunk) / self.hop)) + 1
        total = (n_chunks - 1) * self.hop + self.chunk
        xp = np.pad(xn, (0, total - n))
        starts = [i * self.hop for i in range(n_chunks)]
        w = _window(self.chunk)
        out = np.zeros(total, np.float32)
        norm = np.zeros(total, np.float32)
        for b in range(0, n_chunks, self.batch_size):
            ss = starts[b : b + self.batch_size]
            ys = self._run(np.stack([xp[s : s + self.chunk] for s in ss]))
            for s, y in zip(ss, ys):
                out[s : s + self.chunk] += y * w
                norm[s : s + self.chunk] += w
        y = out[:n] / np.maximum(norm[:n], 1e-6)
        return (y / g).astype(np.float32)
