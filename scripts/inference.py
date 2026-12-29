"""Small offline vLLM demo: batching, tensor parallelism, and request sharding."""

import argparse
import json
import time
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from template.prompt import PROMPTS
from huggingface_hub.constants import HF_HUB_CACHE
from vllm import LLM, SamplingParams


def parse_args():
    parser = argparse.ArgumentParser(description="vLLM offline batch inference demo")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/config.json")
    parser.add_argument("--tp-size", type=int, default=None,
                        help="Override model.tensor_parallel_size")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Override pipeline.batch_size")
    parser.add_argument("--num-shards", type=int, default=1,
                        help="Number of independent data-parallel workers")
    parser.add_argument("--shard-id", type=int, default=0,
                        help="Worker index, starting at 0")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.num_shards < 1 or not 0 <= args.shard_id < args.num_shards:
        raise ValueError("Require 0 <= shard-id < num-shards and num-shards >= 1")

    config = json.loads(args.config.read_text(encoding="utf-8"))
    model_config = config["model"]
    sampling_config = config["sampling"]

    tp_size = args.tp_size if args.tp_size is not None else int(
        model_config.get("tensor_parallel_size", 1)
    )
    batch_size = args.batch_size if args.batch_size is not None else int(
        config.get("pipeline", {}).get("batch_size", 4)
    )
    if tp_size < 1 or batch_size < 1:
        raise ValueError("tp-size and batch-size must be >= 1")

    prompts = PROMPTS
    if not isinstance(prompts, list) or any(not isinstance(p, str) or not p.strip() for p in prompts):
        raise ValueError("template.prompt.PROMPTS must be a list of nonempty strings")

    # Different workers receive disjoint request indices, even if texts repeat.
    assigned = [
        (index, prompt)
        for index, prompt in enumerate(prompts)
        if index % args.num_shards == args.shard_id
    ]
    print(
        f"Worker {args.shard_id}/{args.num_shards}: "
        f"{len(assigned)} of {len(prompts)} prompts; TP={tp_size}; batch={batch_size}",
        flush=True,
    )
    if not assigned:
        return

    print(f"Model source: {model_config['name']}", flush=True)
    print(f"Hugging Face Hub cache: {HF_HUB_CACHE}", flush=True)

    # One LLM instance per Python process. TP=2 splits this model across two GPUs.
    llm = LLM(
        model=model_config["name"],
        tensor_parallel_size=tp_size,
        dtype=model_config.get("dtype", "auto"),
        max_model_len=int(model_config.get("max_model_len", 4096)),
        gpu_memory_utilization=float(model_config.get("gpu_memory_utilization", 0.65)),
        enforce_eager=bool(model_config.get("enforce_eager", False)),
    )
    sampling_params = SamplingParams(
        temperature=float(sampling_config.get("temperature", 0.0)),
        max_tokens=int(sampling_config.get("max_tokens", 128)),
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / f"results_shard_{args.shard_id}_of_{args.num_shards}.jsonl"
    total_tokens = 0
    total_seconds = 0.0

    with output_path.open("w", encoding="utf-8") as fp:
        for start in range(0, len(assigned), batch_size):
            batch = assigned[start:start + batch_size]
            conversations = [[{"role": "user", "content": prompt}] for _, prompt in batch]
            t0 = time.perf_counter()
            outputs = llm.chat(conversations, sampling_params=sampling_params, use_tqdm=False)
            total_seconds += time.perf_counter() - t0

            for (index, prompt), output in zip(batch, outputs, strict=True):
                completion = output.outputs[0]
                total_tokens += len(completion.token_ids)
                result = {
                    "index": index,
                    "prompt": prompt,
                    "response": completion.text,
                    "finish_reason": completion.finish_reason,
                    "generated_tokens": len(completion.token_ids),
                }
                fp.write(json.dumps(result, ensure_ascii=False) + "\n")
                print(f"[{index}] {prompt}\n{completion.text}\n", flush=True)

    rate = total_tokens / total_seconds if total_seconds else 0.0
    print(
        f"Done: {len(assigned)} requests, {total_tokens} generated tokens, "
        f"{total_seconds:.2f} s inference, {rate:.2f} output tokens/s.\n"
        f"Saved to {output_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
