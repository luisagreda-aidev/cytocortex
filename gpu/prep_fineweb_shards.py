"""
Level-0 CPU Pre-Tokenizer for FineWeb-Edu (or local text corpora) -> Fast Memory-Mapped uint16 Shards (.bin).

Run on CPU ($0 GPU cost!) locally or on a $0.05/hr CPU pod BEFORE renting a GPU so zero
GPU minutes are wasted downloading or tokenizing data.

Output format:
  - Headerless little-endian `uint16` raw token arrays (`train_0000.bin`, ..., `val_0000.bin`)
    plus `manifest.json` (vocab_size, tokenizer, total_tokens, shard list, SHA-256).
  - Supports streaming `HuggingFaceFW/fineweb-edu` (`sample-10BT`) with `tiktoken` GPT-2 BPE
    (50,257 tokens, EOT=50256), OR local `.txt` files, OR deterministic synthetic shards for tests.
  - Optional `--hf-dataset-repo <user/repo>` uploads the pre-tokenized shards directly to a
    private Hugging Face Dataset repo (reads `HF_TOKEN` from environment only).

Examples:
  # 1. Stream 1B tokens of FineWeb-Edu on CPU into ./shards_1b and upload to private HF Dataset:
  python gpu/prep_fineweb_shards.py --source fineweb-edu --target-tokens 1000000000 \
      --out-dir ./shards_1b --hf-dataset-repo luisagreda/cytocortex-fineweb-1b

  # 2. Local quick synthetic smoke shards (for CPU unit/resume testing in 1 second):
  python gpu/prep_fineweb_shards.py --source synthetic --target-tokens 200000 \
      --vocab-size 2048 --out-dir ./shards_smoke
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Iterator, List

import numpy as np


def _write_shard(path: Path, tokens: np.ndarray) -> dict:
    arr = np.asarray(tokens, dtype=np.uint16)
    arr.tofile(path)
    h = hashlib.sha256(arr.tobytes()).hexdigest()[:16]
    return {"file": path.name, "tokens": int(arr.size), "bytes": int(arr.nbytes), "sha256_16": h}


def _iter_fineweb_tokens(subset: str, target_tokens: int) -> Iterator[np.ndarray]:
    try:
        import tiktoken
        from datasets import load_dataset
    except ImportError as e:
        raise RuntimeError(
            "Streaming FineWeb-Edu requires `pip install tiktoken datasets`. "
            "On RunPod CPU/GPU pods run: pip install -q tiktoken datasets huggingface_hub"
        ) from e

    enc = tiktoken.get_encoding("gpt2")
    eot = enc._special_tokens["<|endoftext|>"]
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name=subset, split="train", streaming=True)
    buf: List[int] = []
    emitted = 0
    for doc in ds:
        txt = doc.get("text", "")
        if not txt:
            continue
        ids = enc.encode_ordinary(txt)
        ids.append(eot)
        buf.extend(ids)
        if len(buf) >= 2_000_000:
            chunk = np.array(buf, dtype=np.uint16)
            buf.clear()
            emitted += chunk.size
            yield chunk
            if emitted >= target_tokens:
                break
    if buf and emitted < target_tokens:
        yield np.array(buf, dtype=np.uint16)


def _iter_local_txt_tokens(txt_path: Path, vocab_size: int) -> Iterator[np.ndarray]:
    try:
        import tiktoken
        enc = tiktoken.get_encoding("gpt2")
        eot = enc._special_tokens["<|endoftext|>"]
        use_tik = True
    except Exception:
        use_tik = False

    raw = txt_path.read_text(encoding="utf-8", errors="ignore")
    if use_tik and vocab_size >= 50257:
        ids = enc.encode_ordinary(raw) + [eot]
        yield np.array(ids, dtype=np.uint16)
    else:
        b = np.frombuffer(raw.encode("utf-8"), dtype=np.uint8).astype(np.uint16)
        yield np.minimum(b, vocab_size - 1)


def build_shards(
    source: str,
    out_dir: Path,
    target_tokens: int,
    val_tokens: int,
    shard_size: int = 50_000_000,
    subset: str = "sample-10BT",
    vocab_size: int = 50304,
    input_file: str = "",
    seed: int = 42,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    if source == "synthetic":
        rng = np.random.default_rng(seed)
        # Structured repeating + Zipf-like synthetic stream (non-trivial learnable entropy!)
        n_val = min(val_tokens, max(4096, target_tokens // 10))
        n_tr = max(8192, target_tokens - n_val)
        def _make_structured(n: int) -> np.ndarray:
            # Mix local motif patterns + Zipf tokens so loss measurably drops during smoke tests
            base = (rng.zipf(1.35, size=n) % (vocab_size - 16)).astype(np.uint16) + 16
            for i in range(0, n - 8, 16):
                k = int(base[i]) % 64
                base[i + 1] = (k + 100) % vocab_size
                base[i + 2] = (k + 200) % vocab_size
                base[i + 3] = (k + 300) % vocab_size
            return base
        val_info = _write_shard(out_dir / "val_0000.bin", _make_structured(n_val))
        tr_info = _write_shard(out_dir / "train_0000.bin", _make_structured(n_tr))
        manifest = {
            "source": "synthetic",
            "tokenizer": "synthetic_structured",
            "vocab_size": vocab_size,
            "val_shards": [val_info],
            "train_shards": [tr_info],
            "total_train_tokens": tr_info["tokens"],
            "total_val_tokens": val_info["tokens"],
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest

    if source == "fineweb-edu":
        stream = _iter_fineweb_tokens(subset, target_tokens + val_tokens)
        tok_name = "gpt2_tiktoken_50257"
    elif source == "local-txt":
        if not input_file or not Path(input_file).exists():
            raise FileNotFoundError(f"Missing --input-file: {input_file}")
        stream = _iter_local_txt_tokens(Path(input_file), vocab_size)
        tok_name = "gpt2_or_bytes"
    else:
        raise ValueError(f"Unknown --source: {source}")

    val_buf: List[np.ndarray] = []
    val_cnt = 0
    tr_buf: List[np.ndarray] = []
    tr_cnt = 0
    tr_total = 0
    val_shards, train_shards = [], []
    shard_idx = 0

    for chunk in stream:
        pos = 0
        if val_cnt < val_tokens:
            need = min(val_tokens - val_cnt, chunk.size)
            val_buf.append(chunk[:need])
            val_cnt += need
            pos = need
            if val_cnt >= val_tokens and not val_shards:
                val_arr = np.concatenate(val_buf)
                val_shards.append(_write_shard(out_dir / "val_0000.bin", val_arr))
                val_buf.clear()
                print(f"[SHARD] Wrote val_0000.bin ({val_arr.size:,} tokens)", flush=True)
        if pos < chunk.size:
            rem = chunk[pos:]
            tr_buf.append(rem)
            tr_cnt += rem.size
            tr_total += rem.size
            while tr_cnt >= shard_size:
                merged = np.concatenate(tr_buf)
                take, leftover = merged[:shard_size], merged[shard_size:]
                info = _write_shard(out_dir / f"train_{shard_idx:04d}.bin", take)
                train_shards.append(info)
                print(f"[SHARD] Wrote {info['file']} ({info['tokens']:,} tok | total={tr_total/1e6:.1f}M)", flush=True)
                shard_idx += 1
                tr_buf = [leftover] if leftover.size > 0 else []
                tr_cnt = leftover.size
        if tr_total >= target_tokens:
            break

    if val_buf and not val_shards:
        val_arr = np.concatenate(val_buf)
        val_shards.append(_write_shard(out_dir / "val_0000.bin", val_arr))
    if tr_buf:
        merged = np.concatenate(tr_buf)
        if merged.size > 0:
            info = _write_shard(out_dir / f"train_{shard_idx:04d}.bin", merged)
            train_shards.append(info)

    manifest = {
        "source": source,
        "subset": subset if source == "fineweb-edu" else None,
        "tokenizer": tok_name,
        "vocab_size": vocab_size,
        "val_shards": val_shards,
        "train_shards": train_shards,
        "total_train_tokens": sum(s["tokens"] for s in train_shards),
        "total_val_tokens": sum(s["tokens"] for s in val_shards),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def upload_shards_to_hf(out_dir: Path, hf_dataset_repo: str) -> None:
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise RuntimeError("HF_TOKEN environment variable is required to upload shards to Hugging Face Hub.")
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    api.create_repo(repo_id=hf_dataset_repo, repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(folder_path=str(out_dir), repo_id=hf_dataset_repo, repo_type="dataset")
    print(f"[HF OK] Uploaded shards from {out_dir} -> hf://datasets/{hf_dataset_repo}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["fineweb-edu", "local-txt", "synthetic"], default="fineweb-edu")
    ap.add_argument("--subset", type=str, default="sample-10BT")
    ap.add_argument("--input-file", type=str, default="")
    ap.add_argument("--target-tokens", type=int, default=1_000_000_000)
    ap.add_argument("--val-tokens", type=int, default=2_000_000)
    ap.add_argument("--shard-size", type=int, default=50_000_000)
    ap.add_argument("--vocab-size", type=int, default=50304)
    ap.add_argument("--out-dir", type=str, default="./shards_fineweb")
    ap.add_argument("--hf-dataset-repo", type=str, default="", help="Optional private HF Dataset repo to push shards")
    args = ap.parse_args()

    manifest = build_shards(
        source=args.source,
        out_dir=Path(args.out_dir),
        target_tokens=args.target_tokens,
        val_tokens=args.val_tokens,
        shard_size=args.shard_size,
        subset=args.subset,
        vocab_size=args.vocab_size,
        input_file=args.input_file,
    )
    print(json.dumps(manifest, indent=2), flush=True)
    if args.hf_dataset_repo:
        upload_shards_to_hf(Path(args.out_dir), args.hf_dataset_repo)


if __name__ == "__main__":
    main()
