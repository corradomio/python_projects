I’ll verify the architectures against the models’ published configuration files where available, and clearly mark entries that cannot be confirmed. “Model size” will refer to total parameters; I’ll also note active parameters where relevant.

The configuration files are available for all 21 repositories. I’m checking the model cards as well because several architectures have dense layers, shared experts, or hybrid layers that a simple “experts per layer” value would otherwise misrepresent.

I’ve confirmed the main values. Two entries need special treatment: JetMoE uses expert modules in both attention and the feed-forward network, and Qwen3.5 has 40 language layers plus a separate vision encoder. I’ll footnote these rather than force them into misleading single numbers.

**Model size** means approximate **total checkpoint parameters**, not active parameters. Model names link to their current Hugging Face configuration files.

**R** = routed experts; **S** = shared experts, which are always active.

| Model | Model size | Number of layers | Experts per MoE layer | Selected experts per token, per MoE layer |
|---|---:|---:|---:|---:|
| [`deepseek-ai/DeepSeek-V2-Lite`](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite/blob/main/config.json) | ≈15.71B | 27 total; 26 MoE | 64 R + 2 S | 6 R + 2 S |
| [`baidu/ERNIE-4.5-21B-A3B-PT`](https://huggingface.co/baidu/ERNIE-4.5-21B-A3B-PT/blob/main/config.json) | ≈21.95B | 28 total; 27 MoE | 64 R + 2 S | 6 R + 2 S |
| [`allenai/FlexOlmo-7x7B-1T`](https://huggingface.co/allenai/FlexOlmo-7x7B-1T/blob/main/config.json) | ≈33.27B | 32, all MoE | 7 | **7 (all)** |
| [`RecursiveSI/flint`](https://huggingface.co/RecursiveSI/flint/blob/main/config.json) | ≈39.79B | 49 total; 47 MoE | 256 R + 1 S | 6 R + 1 S |
| [`zai-org/GLM-4.7-Flash`](https://huggingface.co/zai-org/GLM-4.7-Flash/blob/main/config.json) | ≈31.22B | 47 main; 46 MoE | 64 R + 1 S | 4 R + 1 S |
| [`openai/gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b/blob/main/config.json) | ≈20.91B | 24, all MoE | 32 | 4 |
| [`ibm-granite/granite-3.1-3b-a800m-instruct`](https://huggingface.co/ibm-granite/granite-3.1-3b-a800m-instruct/blob/main/config.json) | ≈3.30B | 32, all MoE | 40 | 8 |
| [`ibm-granite/granite-swash-3b-a600m`](https://huggingface.co/ibm-granite/granite-swash-3b-a600m/blob/main/config.json) | ≈3.02B | 28, all MoE | 48 R + 1 S | 4 R + 1 S |
| [`jetmoe/jetmoe-8b`](https://huggingface.co/jetmoe/jetmoe-8b/blob/main/config.json) | ≈8.52B | 24 blocks | 8 per MoA module + 8 per MLP-MoE module | 2 per module |
| [`poolside/laguna-XS.2`](https://huggingface.co/poolside/laguna-XS.2/blob/main/config.json) | ≈33.44B | 40 total; 39 MoE | 256 R + 1 S | 8 R + 1 S |
| [`LiquidAI/LFM2-8B-A1B`](https://huggingface.co/LiquidAI/LFM2-8B-A1B/blob/main/config.json) | ≈8.34B | 24 total; 22 MoE | 32 | 4 |
| [`JetBrains/Mellum2-12B-A2.5B-Base`](https://huggingface.co/JetBrains/Mellum2-12B-A2.5B-Base/blob/main/config.json) | ≈12.15B | 28, all MoE | 64 | 8 |
| [`openbmb/MiniCPM5-15B-A2.5B`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B/blob/main/config.json) | ≈15.00B | 28 total; 27 MoE | 160 R + 1 S | 16 R + 1 S |
| [`mistralai/Mixtral-8x7B-v0.1`](https://huggingface.co/mistralai/Mixtral-8x7B-v0.1/blob/main/config.json) | ≈46.70B | 32, all MoE | 8 | 2 |
| [`nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16/blob/main/config.json) | ≈31.58B | 52 total: 23 MoE, 23 Mamba-2, 6 attention | 128 R + 1 S | 6 R + 1 S |
| [`allenai/OLMoE-1B-7B-0924`](https://huggingface.co/allenai/OLMoE-1B-7B-0924/blob/main/config.json) | ≈6.92B | 16, all MoE | 64 | 8 |
| [`microsoft/Phi-3.5-MoE-instruct`](https://huggingface.co/microsoft/Phi-3.5-MoE-instruct/blob/main/config.json) | ≈41.87B | 32, all MoE | 16 | 2 |
| [`Qwen/Qwen1.5-MoE-A2.7B`](https://huggingface.co/Qwen/Qwen1.5-MoE-A2.7B/blob/main/config.json) | ≈14.32B | 24, all MoE | 60 R + 4 S | 4 R + 4 S |
| [`Qwen/Qwen3.5-35B-A3B`](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/config.json) | ≈35.95B | 40 language layers, all MoE; plus 27-layer vision encoder | 256 R + 1 S | 8 R + 1 S |
| [`Qwen/Qwen3-30B-A3B-Base`](https://huggingface.co/Qwen/Qwen3-30B-A3B-Base/blob/main/config.json) | ≈30.53B | 48, all MoE | 128 | 8 |
| [`sarvamai/sarvam-30b`](https://huggingface.co/sarvamai/sarvam-30b/blob/main/config.json) | ≈32.15B | 19 total; 18 MoE | 128 R + 1 S | 6 R + 1 S |

**Notes**

- Layer counts cover the main language-model hidden layers; auxiliary MTP/NextN prediction layers are excluded.
- **JetMoE** is unusual: every block contains both a Mixture-of-Attention-heads module and an MLP MoE module. Each has 8 experts and selects 2, so four expert modules are selected across the two components. [cite:26e08d2a-1]
- **Qwen1.5-MoE** officially describes its architecture as 60 routed experts with 4 selected, plus 4 always-active shared experts. [cite:3cd98b09-1]
- **FlexOlmo** follows the current repository configuration, `num_experts_per_tok = 7`; earlier revisions and library defaults may show a different value.
- Checkpoint-derived totals can differ from rounded product names—for example, Sarvam-30B contains approximately 32.15B parameters.