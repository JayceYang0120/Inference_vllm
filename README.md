# vLLM 批次推論

## 專案結構

```text
inference_vllm/
├── configs/
│   └── config.json
├── scripts/
│   └── inference.py
├── template/
│   ├── __init__.py
│   └── prompt.py
└── README.md
```
執行後會產生 `outputs/` 目錄，結果以 JSONL 格式儲存。

## 環境與安裝

示範主機是 Ubuntu 24.04 / glibc 2.39 / RTX 4090 24GB / NVIDIA Driver 580.173.02；已安裝 CUDA 12.9 版 vLLM 0.29.0：

```bash
uv pip install \
  --torch-backend=cu129 \
  "https://github.com/vllm-project/vllm/releases/download/v0.29.0/vllm-0.29.0%2Bcu129-cp38-abi3-manylinux_2_28_x86_64.whl"
nvidia-smi
python -c "import torch, vllm; print(torch.__version__, vllm.__version__, torch.cuda.is_available())"
```

## 主要參數

- `model.tensor_parallel_size`：單一模型使用幾張 GPU（預設 1）。
- `model.max_model_len`：單一請求的總 context 上限（輸入 + 輸出）。
- `sampling.max_tokens`：單一請求的**生成** token 數上限。
- `sampling.temperature`：抽樣隨機性；0 通常代表 greedy decoding。
- `pipeline.batch_size`：一次送入 `LLM.chat()` 的 request 數。
- `--num-shards` / `--shard-id`：將題目按原始索引平均分片，避免重複分配。

## 單卡批次推論

在 `inference_vllm/` 根目錄執行：

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/inference.py
```
或是
```bash
CUDA_VISIBLE_DEVICES=0 python scripts/inference.py --batch-size 8
CUDA_VISIBLE_DEVICES=0 python scripts/inference.py --config configs/config.json
```

## 雙卡批次推論：Tensor Parallelism（TP=2）
如果未來有兩張可用的 GPU：

```bash
CUDA_VISIBLE_DEVICES=0,1 python scripts/inference.py --tp-size 2
```

會建立**一份模型**，讓兩張 GPU 共同處理該模型的計算。

## 雙卡：兩個獨立模型副本與請求分片
如果模型放得進單張 GPU，可啟動兩個獨立 Python 程序，各使用一張 GPU、處理不同 request

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/inference.py \
  --tp-size 1 --num-shards 2 --shard-id 0 > shard0.log 2>&1 &
PID0=$!

CUDA_VISIBLE_DEVICES=1 python scripts/inference.py \
  --tp-size 1 --num-shards 2 --shard-id 1 > shard1.log 2>&1 &
PID1=$!

wait "$PID0"
STATUS0=$?
wait "$PID1"
STATUS1=$?
printf 'shard0 exit=%s, shard1 exit=%s\n' "$STATUS0" "$STATUS1"
```

兩份模型分別處理 `index % 2 == 0` 與 `index % 2 == 1`，因此不會重複分配同一筆 request。會產生 `outputs/results_shard_0_of_2.jsonl` 和 `outputs/results_shard_1_of_2.jsonl`。這是**手動分片的兩個獨立副本**，不是開啟 vLLM 內建的 DP 功能，也不是 TP=2。

## 國網中心環境設置
若用國網中心的話，注意要記得設置環境變數

```bash
# The verified Driver 550 / cu129 configuration.
export VLLM_ALLREDUCE_USE_FLASHINFER=0
export VLLM_ALLREDUCE_USE_SYMM_MEM=0
export VLLM_USE_FLASHINFER_SAMPLER=0
export TOKENIZERS_PARALLELISM=false
```