"""Vision and voice building blocks (no external dependencies)."""
import math
import struct
import zlib

import torch

from krishna.brain import vision as V
from krishna.brain import voice as A
from krishna.config import ModelConfig


def _png(path, img):                                     # write an RGB PNG using filter type 2 (Up) for row 1+
    h, w, _ = img.shape
    raw = b""
    prev = bytes(w * 3)
    for y in range(h):
        row = bytes(img[y].flatten().tolist())
        if y == 0:
            raw += b"\x00" + row
        else:
            raw += b"\x02" + bytes((row[i] - prev[i]) & 255 for i in range(len(row)))
        prev = row
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)  # noqa: E731
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def test_png_and_ppm_decoding(tmp_path):
    img = torch.randint(0, 256, (5, 4, 3), dtype=torch.uint8)
    _png(tmp_path / "x.png", img)
    t = V.read_png(tmp_path / "x.png")
    assert torch.allclose(t, img.permute(2, 0, 1).float() / 255, atol=1e-6)
    (tmp_path / "x.ppm").write_bytes(b"P6\n4 5\n255\n" + bytes(img.flatten().tolist()))
    assert torch.allclose(V.read_pnm(tmp_path / "x.ppm"), t, atol=1e-6)


def test_vit_cnn_projector_and_clip_alignment_learns():
    torch.manual_seed(0)
    vit, cnn = V.ViTEncoder(32, 8, 64, 2), V.CNNEncoder(64)
    x = torch.rand(6, 3, 32, 32)
    assert vit(x).shape == (6, 17, 64) and cnn(x).shape[0] == 6
    proj = V.VisualProjector(64, 48, k=4)
    assert proj(vit(x)).shape == (6, 4, 48)
    txt = torch.nn.Embedding(6, 64)
    opt = torch.optim.Adam(list(vit.parameters()) + list(txt.parameters()), lr=1e-3)
    first = None
    for _ in range(60):
        loss = V.clip_loss(vit(x)[:, 0], txt(torch.arange(6)))
        first = first or float(loss)
        opt.zero_grad(); loss.backward(); opt.step()
    assert float(loss) < 0.5 * first


def test_multimodal_prefix_only_conditions_text():
    from krishna.model.friendlm import FriendLM
    torch.manual_seed(0)
    m = FriendLM(ModelConfig("t", vocab_size=100, n_layers=2, d_model=48, n_heads=4, n_kv_heads=2, max_seq_len=64,
                             use_lstm_memory=False)).eval()
    idx = torch.randint(0, 100, (2, 10))
    v1, v2 = torch.randn(2, 4, 48), torch.randn(2, 4, 48)
    with torch.no_grad():
        a, b = V.multimodal_logits(m, v1, idx), V.multimodal_logits(m, v2, idx)
    assert a.shape == (2, 10, 100) and not torch.allclose(a, b)          # the image changes the text logits


def test_wav_roundtrip_logmel_and_vad(tmp_path):
    sr = 16000
    t = torch.arange(sr * 2) / sr
    x = torch.zeros(sr * 2)
    x[int(0.5 * sr):int(1.2 * sr)] = 0.5 * torch.sin(2 * math.pi * 440 * t[int(0.5 * sr):int(1.2 * sr)])
    x += 0.001 * torch.randn_like(x)
    A.write_wav(tmp_path / "a.wav", x, sr)
    y, sr2 = A.read_wav(tmp_path / "a.wav")
    assert sr2 == sr and torch.allclose(x, y, atol=1e-3)
    mel = A.log_mel(y)
    assert mel.shape[0] == 80
    segs = A.EnergyVAD(sr).segments(y)
    assert len(segs) == 1 and abs(segs[0][0] / sr - 0.5) < 0.05 and abs(segs[0][1] / sr - 1.2) < 0.25


def test_speech_encoder_ctc_trains():
    torch.manual_seed(0)
    enc = A.SpeechEncoder(n_mels=20, d=32, layers=1, vocab=6)
    mel = torch.randn(2, 20, 40)
    tgt, lens = torch.tensor([1, 2, 3, 2, 4]), torch.tensor([3, 2])
    opt = torch.optim.Adam(enc.parameters(), lr=3e-3)
    first = None
    for _ in range(40):
        loss = enc.ctc_loss(mel, tgt, lens)
        first = first or float(loss)
        opt.zero_grad(); loss.backward(); opt.step()
    assert float(loss) < first


def test_transcribe_is_honest_without_backend():
    if not A.available_components()["faster_whisper"]:
        assert "error" in A.transcribe("missing.wav")
