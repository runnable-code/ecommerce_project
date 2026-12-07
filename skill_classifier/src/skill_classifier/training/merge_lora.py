"""把 LoRA 适配器合并进基座模型，便于部署时只加载一个模型目录。"""

import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def merge(base_model: str, adapter_path: str, output_dir: str) -> None:
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.float16, trust_remote_code=True)
    model = PeftModel.from_pretrained(model, adapter_path)
    model = model.merge_and_unload()
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"合并完成: {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="合并 LoRA 适配器")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    merge(args.base_model, args.adapter, args.output_dir)


if __name__ == "__main__":
    main()
