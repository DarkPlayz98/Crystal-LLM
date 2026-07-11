from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
import time
from collections import Counter
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None


# ============================================================
# Tokenizer
# ============================================================

TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]


@dataclass
class SimpleTokenizer:
    token_to_id: Dict[str, int]
    id_to_token: Dict[int, str]

    @property
    def pad_id(self) -> int:
        return self.token_to_id["<pad>"]

    @property
    def bos_id(self) -> int:
        return self.token_to_id["<bos>"]

    @property
    def eos_id(self) -> int:
        return self.token_to_id["<eos>"]

    @property
    def unk_id(self) -> int:
        return self.token_to_id["<unk>"]

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        ids = [self.token_to_id.get(tok, self.unk_id) for tok in TOKEN_RE.findall(text)]
        if add_special_tokens:
            return [self.bos_id] + ids + [self.eos_id]
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        toks = [self.id_to_token.get(int(i), "<unk>") for i in ids]
        toks = [t for t in toks if t not in SPECIAL_TOKENS]
        out: List[str] = []
        for tok in toks:
            if not out:
                out.append(tok)
            elif re.fullmatch(r"[^\w\s]", tok):
                out[-1] += tok
            else:
                out.append(" " + tok)
        return "".join(out).strip()

    def save(self, path: str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {"token_to_id": self.token_to_id}
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str) -> "SimpleTokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        token_to_id = {k: int(v) for k, v in payload["token_to_id"].items()}
        id_to_token = {v: k for k, v in token_to_id.items()}
        return cls(token_to_id=token_to_id, id_to_token=id_to_token)


def read_texts(data_dir: str) -> List[str]:
    paths = sorted(Path(data_dir).rglob("*.txt"))
    if not paths:
        raise FileNotFoundError(f"No .txt files found in {data_dir}")
    texts: List[str] = []
    for p in paths:
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            if txt.strip():
                texts.append(txt)
        except Exception:
            continue
    if not texts:
        raise ValueError("Training corpus is empty")
    return texts


def train_tokenizer(data_dir: str, vocab_size: int, tokenizer_path: str) -> SimpleTokenizer:
    texts = read_texts(data_dir)
    counter = Counter()
    for txt in texts:
        counter.update(TOKEN_RE.findall(txt))
    most_common = [tok for tok, _ in counter.most_common(max(0, vocab_size - len(SPECIAL_TOKENS)))]
    vocab = SPECIAL_TOKENS + most_common
    token_to_id = {tok: i for i, tok in enumerate(vocab)}
    id_to_token = {i: tok for tok, i in token_to_id.items()}
    tok = SimpleTokenizer(token_to_id=token_to_id, id_to_token=id_to_token)
    tok.save(tokenizer_path)
    print(f"Saved tokenizer to {tokenizer_path}")
    return tok


# ============================================================
# Dataset
# ============================================================

class LMTextDataset(torch.utils.data.Dataset):
    def __init__(self, token_ids: Sequence[int], block_size: int):
        self.data = torch.tensor(list(token_ids), dtype=torch.long)
        self.block_size = block_size
        if len(self.data) < block_size + 2:
            raise ValueError("Not enough tokens for the selected block size")

    def __len__(self) -> int:
        return len(self.data) - self.block_size - 1

    def __getitem__(self, idx: int):
        x = self.data[idx : idx + self.block_size]
        y = self.data[idx + 1 : idx + self.block_size + 1]
        return x, y


def split_data(token_ids: Sequence[int], ratio: float = 0.9) -> Tuple[List[int], List[int]]:
    split = int(len(token_ids) * ratio)
    return list(token_ids[:split]), list(token_ids[split:])


# ============================================================
# Model blocks
# ============================================================

@dataclass
class ModelConfig:
    vocab_size: int
    max_seq_len: int = 128
    d_model: int = 128
    n_layers: int = 2
    n_heads: int = 4
    n_kv_heads: int = 2
    d_ff: int = 384
    dropout: float = 0.1

    @property
    def head_dim(self) -> int:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        return self.d_model // self.n_heads


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(norm + self.eps)
        return x * self.scale


def rope_cache(seq_len: int, head_dim: int, device: torch.device, dtype: torch.dtype, base: int = 10000):
    if head_dim % 2 != 0:
        raise ValueError("RoPE head_dim must be even")
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.einsum("i,j->ij", positions, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return (x * cos) + (rotate_half(x) * sin)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_model, d_ff, bias=False)
        self.w3 = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.w1(x)) * self.w2(x)
        x = self.drop(x)
        return self.w3(x)


@dataclass
class KVCache:
    k: Optional[torch.Tensor] = None
    v: Optional[torch.Tensor] = None


class GQAAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, dropout: float = 0.0):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if n_heads % n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.repeat = n_heads // n_kv_heads

        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: Optional[KVCache] = None,
    ) -> Tuple[torch.Tensor, KVCache]:
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)  # [B,H,T,D]
        k = self.k_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)  # [B,HKV,T,D]
        v = self.v_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos[:, :t, :].unsqueeze(1), sin[:, :t, :].unsqueeze(1))
        k = apply_rope(k, cos[:, :t, :].unsqueeze(1), sin[:, :t, :].unsqueeze(1))

        if cache is not None and cache.k is not None:
            k = torch.cat([cache.k, k], dim=2)
            v = torch.cat([cache.v, v], dim=2)

        new_cache = KVCache(k=k, v=v)

        if self.n_kv_heads != self.n_heads:
            k = k.repeat_interleave(self.repeat, dim=1)
            v = v.repeat_interleave(self.repeat, dim=1)

        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        q_len = att.size(-2)
        k_len = att.size(-1)
        if q_len == k_len:
            mask = torch.tril(torch.ones(q_len, k_len, device=att.device, dtype=torch.bool))
            att = att.masked_fill(~mask, float("-inf"))
        else:
            # During cached generation, the query is only the newest token(s).
            q_pos = torch.arange(k_len - q_len, k_len, device=att.device)
            k_pos = torch.arange(k_len, device=att.device)
            mask = k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)
            att = att.masked_fill(~mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        att = F.softmax(att, dim=-1)
        att = self.dropout(att)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(b, t, self.d_model)
        y = self.out_proj(y)
        return y, new_cache


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model)
        self.ffn_norm = RMSNorm(cfg.d_model)
        self.attn = GQAAttention(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, dropout=cfg.dropout)
        self.ffn = SwiGLU(cfg.d_model, cfg.d_ff, dropout=cfg.dropout)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, cache: Optional[KVCache] = None):
        attn_out, new_cache = self.attn(self.attn_norm(x), cos=cos, sin=sin, cache=cache)
        x = x + attn_out
        x = x + self.ffn(self.ffn_norm(x))
        return x, new_cache


class CrystalLLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None):
        b, t = idx.shape
        if t > self.cfg.max_seq_len:
            raise ValueError("Sequence too long")

        device = idx.device
        cos, sin = rope_cache(self.cfg.max_seq_len, self.cfg.head_dim, device=device, dtype=self.tok_emb.weight.dtype)
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)

        x = self.drop(self.tok_emb(idx))
        caches: List[Optional[KVCache]] = [None] * len(self.blocks)
        for i, block in enumerate(self.blocks):
            x, caches[i] = block(x, cos, sin, cache=None)
        x = self.norm(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
    ) -> torch.Tensor:
        self.eval()
        device = idx.device
        caches: List[Optional[KVCache]] = [None] * len(self.blocks)

        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.max_seq_len :]
            b, t = idx_cond.shape
            cos, sin = rope_cache(self.cfg.max_seq_len, self.cfg.head_dim, device=device, dtype=self.tok_emb.weight.dtype)
            cos = cos.unsqueeze(0)
            sin = sin.unsqueeze(0)

            x = self.drop(self.tok_emb(idx_cond))
            new_caches: List[Optional[KVCache]] = []
            for i, block in enumerate(self.blocks):
                x, cache = block(x, cos, sin, cache=caches[i])
                new_caches.append(cache)
            caches = new_caches

            x = self.norm(x)
            logits = self.lm_head(x)[:, -1, :] / max(temperature, 1e-6)

            if top_k is not None and top_k > 0:
                vals, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits = torch.where(logits < vals[:, [-1]], torch.full_like(logits, float("-inf")), logits)

            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)

        return idx


# ============================================================
# Metrics / plots
# ============================================================

class MetricsLogger:
    def __init__(self, csv_path: str):
        self.csv_path = Path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.fields = ["step", "train_loss", "val_loss", "lr", "tokens_per_sec", "seconds"]
        if not self.csv_path.exists():
            with self.csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self.fields)
                writer.writeheader()

    def log(self, row: Dict):
        with self.csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.fields)
            writer.writerow({k: row.get(k, "") for k in self.fields})


def plot_metrics(csv_path: str, out_png: str) -> None:
    if plt is None:
        return
    p = Path(csv_path)
    if not p.exists():
        return
    rows = []
    with p.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return

    steps, train_loss, val_loss, lr = [], [], [], []
    for r in rows:
        try:
            steps.append(int(float(r["step"])))
            train_loss.append(float(r["train_loss"]))
            val_loss.append(float(r["val_loss"])) if r["val_loss"] else val_loss.append(None)
            lr.append(float(r["lr"]))
        except Exception:
            continue

    fig, ax1 = plt.subplots()
    ax1.plot(steps, train_loss, label="train_loss")
    if any(v is not None for v in val_loss):
        ax1.plot(steps, val_loss, label="val_loss")
    ax1.set_xlabel("step")
    ax1.set_ylabel("loss")
    ax1.legend(loc="upper left")

    ax2 = ax1.twinx()
    ax2.plot(steps, lr, linestyle="--", label="lr")
    ax2.set_ylabel("lr")

    fig.tight_layout()
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


# ============================================================
# Training / evaluation helpers
# ============================================================

MODEL_SIZES = {
    "tiny": dict(n_layers=2, d_model=128, n_heads=4, n_kv_heads=2, d_ff=384, max_seq_len=128),
    "small": dict(n_layers=4, d_model=256, n_heads=8, n_kv_heads=2, d_ff=768, max_seq_len=256),
    "base": dict(n_layers=6, d_model=384, n_heads=6, n_kv_heads=2, d_ff=1024, max_seq_len=256),
}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cosine_lr(step: int, max_steps: int, warmup_steps: int, base_lr: float) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    return 0.5 * base_lr * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def estimate_loss(model: nn.Module, loader: torch.utils.data.DataLoader, device: str, max_batches: int = 10) -> float:
    model.eval()
    losses: List[float] = []
    for i, (x, y) in enumerate(loader):
        if i >= max_batches:
            break
        x = x.to(device)
        y = y.to(device)
        _, loss = model(x, y)
        losses.append(float(loss.item()))
    model.train()
    return sum(losses) / max(1, len(losses))


def save_checkpoint(path: str, model: nn.Module, optimizer: torch.optim.Optimizer, step: int, cfg: dict, tokenizer_path: str, metrics_path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "step": step,
            "config": cfg,
            "tokenizer_path": tokenizer_path,
            "metrics_path": metrics_path,
        },
        path,
    )


def load_checkpoint(path: str, model: nn.Module, optimizer: Optional[torch.optim.Optimizer] = None):
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model_state"], strict=True)
    if optimizer is not None and "optimizer_state" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    return ckpt


# ============================================================
# High-level generation
# ============================================================

@torch.no_grad()
def generate_text(
    tokenizer_path: str,
    checkpoint_path: str,
    prompt: str,
    max_new_tokens: int = 100,
    temperature: float = 0.9,
    top_k: int = 40,
) -> str:
    tokenizer = SimpleTokenizer.load(tokenizer_path)
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    cfg = ModelConfig(**ckpt["config"])
    model = CrystalLLM(cfg)
    model.load_state_dict(ckpt["model_state"], strict=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()

    ids = tokenizer.encode(prompt, add_special_tokens=False)
    if not ids:
        ids = [tokenizer.bos_id]
    x = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(x, max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k)
    return tokenizer.decode(out[0].tolist())


def sample_texts(tokenizer_path: str, checkpoint_path: str, prompts: Sequence[str], out_path: str, max_new_tokens: int = 60, temperature: float = 0.9, top_k: int = 40):
    lines = [f"checkpoint: {checkpoint_path}"]
    for prompt in prompts:
        try:
            text = generate_text(tokenizer_path, checkpoint_path, prompt, max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k)
        except Exception as e:
            text = f"[generation failed: {e}]"
        lines += ["", f">>> {prompt}", text]
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved samples to {out_path}")


# ============================================================
# Training
# ============================================================

@dataclass
class TrainConfig:
    preset: str = "tiny"
    vocab_size: int = 8000
    batch_size: int = 8
    max_steps: int = 200
    eval_interval: int = 50
    eval_steps: int = 10
    lr: float = 3e-4
    weight_decay: float = 0.1
    warmup_steps: int = 20
    grad_clip: float = 1.0
    dropout: float = 0.1
    seed: int = 42


def run_training(
    data_dir: str,
    tokenizer_path: str,
    out_dir: str,
    cfg: TrainConfig,
    resume: bool = True,
) -> None:
    seed_everything(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    texts = read_texts(data_dir)
    tokenizer = SimpleTokenizer.load(tokenizer_path)
    token_ids: List[int] = []
    for txt in texts:
        token_ids.extend(tokenizer.encode(txt, add_special_tokens=False))

    train_ids, val_ids = split_data(token_ids)
    model_cfg_size = MODEL_SIZES[cfg.preset]
    model_cfg = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        max_seq_len=model_cfg_size["max_seq_len"],
        d_model=model_cfg_size["d_model"],
        n_layers=model_cfg_size["n_layers"],
        n_heads=model_cfg_size["n_heads"],
        n_kv_heads=model_cfg_size["n_kv_heads"],
        d_ff=model_cfg_size["d_ff"],
        dropout=cfg.dropout,
    )

    train_ds = LMTextDataset(train_ids, block_size=model_cfg.max_seq_len)
    val_ds = LMTextDataset(val_ids, block_size=model_cfg.max_seq_len)
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=True)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, drop_last=True)

    model = CrystalLLM(model_cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=(device == "cuda"))
    logger = MetricsLogger(str(out / "metrics.csv"))

    last_ckpt = out / "last.pt"
    start_step = 0
    if resume and last_ckpt.exists():
        ckpt = load_checkpoint(str(last_ckpt), model, optimizer)
        start_step = int(ckpt.get("step", 0)) + 1
        print(f"Resumed from step {start_step}")

    best_val = float("inf")
    train_iter = iter(train_loader)
    pbar = tqdm(total=cfg.max_steps, initial=start_step, desc="train")
    t0 = time.time()

    for step in range(start_step, cfg.max_steps):
        try:
            x, y = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            x, y = next(train_iter)

        x = x.to(device)
        y = y.to(device)

        lr = cosine_lr(step, cfg.max_steps, cfg.warmup_steps, cfg.lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=(device == "cuda")):
            _, loss = model(x, y)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        elapsed = time.time() - t0
        tok_per_sec = float(x.numel()) / max(elapsed, 1e-6)

        val_loss_val = ""
        if step % cfg.eval_interval == 0 or step == cfg.max_steps - 1:
            val_loss = estimate_loss(model, val_loader, device, max_batches=cfg.eval_steps)
            val_loss_val = val_loss
            print(f"step={step} train_loss={loss.item():.4f} val_loss={val_loss:.4f} lr={lr:.2e}")
            save_checkpoint(str(last_ckpt), model, optimizer, step, asdict(model_cfg), tokenizer_path, str(out / "metrics.csv"))
            if val_loss < best_val:
                best_val = val_loss
                save_checkpoint(str(out / "best.pt"), model, optimizer, step, asdict(model_cfg), tokenizer_path, str(out / "metrics.csv"))
            sample_texts(
                tokenizer_path=tokenizer_path,
                checkpoint_path=str(last_ckpt),
                prompts=["Hello", "Write a short note about AI", "CrystalLLM"],
                out_path=str(out / "samples.txt"),
                max_new_tokens=60,
                temperature=0.9,
                top_k=40,
            )
            plot_metrics(str(out / "metrics.csv"), str(out / "loss.png"))

        logger.log(
            {
                "step": step,
                "train_loss": float(loss.item()),
                "val_loss": val_loss_val if val_loss_val != "" else "",
                "lr": lr,
                "tokens_per_sec": tok_per_sec,
                "seconds": elapsed,
            }
        )

        pbar.update(1)
        pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{lr:.2e}")

    pbar.close()
    save_checkpoint(str(last_ckpt), model, optimizer, cfg.max_steps - 1, asdict(model_cfg), tokenizer_path, str(out / "metrics.csv"))
    plot_metrics(str(out / "metrics.csv"), str(out / "loss.png"))
    print(f"Done. Artifacts in {out_dir}")


# ============================================================
# CLI
# ============================================================

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="CrystalLLM single-file backend")
    p.add_argument("--mode", choices=["tokenizer", "train", "generate", "test"], required=True)
    p.add_argument("--data_dir", type=str, default="./data")
    p.add_argument("--tokenizer_path", type=str, default="./artifacts/tokenizer.json")
    p.add_argument("--out_dir", type=str, default="./checkpoints")
    p.add_argument("--vocab_size", type=int, default=8000)
    p.add_argument("--preset", type=str, default="tiny", choices=list(MODEL_SIZES.keys()))
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--max_steps", type=int, default=200)
    p.add_argument("--eval_interval", type=int, default=50)
    p.add_argument("--eval_steps", type=int, default=10)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--warmup_steps", type=int, default=20)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--checkpoint", type=str, default="./checkpoints/last.pt")
    p.add_argument("--prompt", type=str, default="Hello")
    p.add_argument("--max_new_tokens", type=int, default=100)
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--top_k", type=int, default=40)
    return p


def main() -> None:
    args = build_arg_parser().parse_args()

    if args.mode == "tokenizer":
        train_tokenizer(args.data_dir, args.vocab_size, args.tokenizer_path)
        return

    if args.mode == "train":
        if not Path(args.tokenizer_path).exists():
            raise FileNotFoundError(f"Tokenizer not found: {args.tokenizer_path}")
        cfg = TrainConfig(
            preset=args.preset,
            vocab_size=args.vocab_size,
            batch_size=args.batch_size,
            max_steps=args.max_steps,
            eval_interval=args.eval_interval,
            eval_steps=args.eval_steps,
            lr=args.lr,
            weight_decay=args.weight_decay,
            warmup_steps=args.warmup_steps,
            grad_clip=args.grad_clip,
            dropout=args.dropout,
            seed=args.seed,
        )
        run_training(args.data_dir, args.tokenizer_path, args.out_dir, cfg, resume=args.resume)
        return

    if args.mode == "generate":
        if not Path(args.checkpoint).exists():
            raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
        text = generate_text(
            tokenizer_path=args.tokenizer_path,
            checkpoint_path=args.checkpoint,
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )
        print(text)
        return

    if args.mode == "test":
        if not Path(args.checkpoint).exists():
            raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
        sample_texts(
            tokenizer_path=args.tokenizer_path,
            checkpoint_path=args.checkpoint,
            prompts=["Hello", "Explain CrystalLLM", "Write a tiny poem"],
            out_path=str(Path(args.out_dir) / "samples.txt"),
            max_new_tokens=60,
            temperature=0.9,
            top_k=40,
        )
        return


if __name__ == "__main__":
    main()
