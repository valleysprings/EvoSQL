"""Merge a PEFT LoRA adapter into a base HuggingFace causal LM."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer


DTYPES = {
    "auto": "auto",
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge a LoRA adapter into a base HF model.")
    parser.add_argument("--base-model", required=True, help="Base HF model path.")
    parser.add_argument("--lora-adapter", required=True, help="PEFT adapter directory.")
    parser.add_argument("--output-dir", required=True, help="Directory for the merged HF model.")
    parser.add_argument("--dtype", default="bfloat16", choices=sorted(DTYPES), help="Load/save model dtype.")
    parser.add_argument("--device-map", default=None, help="Transformers device_map. Defaults to auto when CUDA exists.")
    parser.add_argument("--max-shard-size", default="5GB", help="Shard size passed to save_pretrained.")
    parser.add_argument("--trust-remote-code", action="store_true", default=True)
    parser.add_argument("--no-trust-remote-code", dest="trust_remote_code", action="store_false")
    parser.add_argument("--overwrite", action="store_true", help="Remove output directory before writing.")
    parser.add_argument("--no-tokenizer", action="store_true", help="Do not copy tokenizer/processor files.")
    return parser.parse_args()


def _ensure_dir(path: Path, overwrite: bool) -> None:
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"Output directory already exists: {path}. Pass --overwrite to replace it.")
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def _save_tokenizer_and_processor(base_model: str, output_dir: Path, trust_remote_code: bool) -> None:
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=trust_remote_code)
    tokenizer.save_pretrained(output_dir)
    try:
        processor = AutoProcessor.from_pretrained(base_model, trust_remote_code=trust_remote_code)
    except Exception:
        return
    processor.save_pretrained(output_dir)


def main() -> None:
    args = parse_args()
    base_model = str(Path(args.base_model))
    adapter_path = Path(args.lora_adapter)
    output_dir = Path(args.output_dir)

    if not adapter_path.is_dir():
        raise FileNotFoundError(f"LoRA adapter directory not found: {adapter_path}")
    if not (adapter_path / "adapter_config.json").is_file():
        raise FileNotFoundError(f"adapter_config.json not found under: {adapter_path}")

    _ensure_dir(output_dir, overwrite=args.overwrite)

    torch_dtype = DTYPES[args.dtype]
    device_map = args.device_map
    if device_map is None:
        device_map = "auto" if torch.cuda.is_available() else "cpu"

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch_dtype,
        device_map=device_map,
        trust_remote_code=args.trust_remote_code,
        low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=False)
    model = model.merge_and_unload()
    model.save_pretrained(output_dir, safe_serialization=True, max_shard_size=args.max_shard_size)

    if not args.no_tokenizer:
        _save_tokenizer_and_processor(base_model, output_dir, args.trust_remote_code)

    metadata = {
        "base_model": base_model,
        "lora_adapter": str(adapter_path),
        "output_dir": str(output_dir),
        "dtype": args.dtype,
        "device_map": device_map,
    }
    (output_dir / "merge_lora_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
