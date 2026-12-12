# Models/1

I'll pull each model's reference checkpoint from the library's own config docstrings, then look up parameter counts on the Hugging Face Hub.

A handful of checkpoints are newer than what I know and their names don't give a size. I'll check those on the Hub directly:

I added a **model_id** column (one reference checkpoint per architecture) and a **size** column (total parameters / active per token) to all three tables.

Each model_id is the example checkpoint that `transformers` v5.26.0 names in that model's own source code. I swapped in a better one where the library points to the wrong kind of model: Granite (the library names a speech model), GLM-4 MoE Lite, MiniMax-M2 and Gemma 4 (which points to a model without experts). Most architectures come in several sizes, so the size shown is for that one checkpoint only.

### Decoder-only MoE models (`AutoModelForCausalLM`)

| Model | model_id | Size (total / active) | Python class |
|---|---|---|---|
| AFMoE (Trinity Mini) | `arcee-ai/Trinity-Mini` | 26.1B / 3B | `AfmoeForCausalLM` |
| A.X K1 | `skt/A.X-K1` | 519B / 33B | `AXK1ForCausalLM` |
| A.X K2 | `skt/A.X-K2` | 692B | `AXK2ForCausalLM` |
| Bailing Hybrid (Ling 3.0) | `inclusionAI/Ling-3.0-Flash` | 127B | `BailingHybridForCausalLM` |
| Beam | `reflection/Beam-1.0-501B-A23B` | 501B / 23B | `BeamForCausalLM` |
| Cohere2 MoE (Command A+) | `CohereLabs/command-a-plus-05-2026` | 219B | `Cohere2MoeForCausalLM` |
| DBRX | `transformers-community/dbrx-instruct` | 132B / 36B | `DbrxForCausalLM` |
| DeepSeek-V2 | `deepseek-ai/DeepSeek-V2-Lite` | 15.7B / 2.4B | `DeepseekV2ForCausalLM` |
| DeepSeek-V3 | `deepseek-ai/DeepSeek-V3` | 671B / 37B | `DeepseekV3ForCausalLM` |
| DeepSeek-V3.2 | `deepseek-ai/DeepSeek-V3.2-Exp` | 685B / 37B | `DeepseekV32ForCausalLM` |
| DeepSeek-V4 | `deepseek-ai/DeepSeek-V4-Flash-Base` | 292B | `DeepseekV4ForCausalLM` |
| Doge ¹ | `SmallDoge/Doge-320M` | 0.32B (dense) | `DogeForCausalLM` |
| dots.llm1 | `rednote-hilab/dots.llm1.base` | 142B / 14B | `Dots1ForCausalLM` |
| dots3 note | `dots-studio/dots3-note-prev` | 288B | `Dots3NoteForCausalLM` |
| Ergo | `Amazon-FMR/Ergo` | 1.1T | `ErgoForCausalLM` |
| ERNIE 4.5 MoE | `baidu/ERNIE-4.5-21B-A3B-PT` | 21B / 3B | `Ernie4_5_MoeForCausalLM` |
| EXAONE MoE | `LGAI-EXAONE/K-EXAONE-236B-A23B` | 236B / 23B | `ExaoneMoeForCausalLM` |
| FlexOlmo | `allenai/FlexOlmo-7x7B-1T` | 33B (7 experts) | `FlexOlmoForCausalLM` |
| Flint | `RecursiveSI/flint` | 39.8B | `FlintForCausalLM` |
| Gemma 4 ¹ | `google/gemma-4-26B-A4B-it` | 25.8B / 4B | `Gemma4ForConditionalGeneration` |
| GLM-4.5 MoE | `zai-org/GLM-4.5` | 355B / 32B | `Glm4MoeForCausalLM` |
| GLM-4 MoE Lite | `zai-org/GLM-4.7-Flash` | 31.2B / 3B | `Glm4MoeLiteForCausalLM` |
| GLM MoE DSA (GLM-5) | `zai-org/GLM-5` | 744B / 40B | `GlmMoeDsaForCausalLM` |
| gpt-oss | `openai/gpt-oss-20b` | 21B / 3.6B | `GptOssForCausalLM` |
| Granite MoE | `ibm-granite/granite-3.1-3b-a800m-instruct` | 3.3B / 0.8B | `GraniteMoeForCausalLM` |
| Granite MoE SWA | `ibm-granite/granite-swash-3b-a600m` | 3B / 0.6B | `GraniteMoeSWAForCausalLM` |
| Granite MoE Hybrid | `ibm-granite/granite-4.0-h-small` | 32.2B / 9B | `GraniteMoeHybridForCausalLM` |
| Granite MoE Shared | `ibm-research/moe-7b-1b-active-shared-experts` | 6.4B / 1B | `GraniteMoeSharedForCausalLM` |
| Hunyuan V1 MoE | `tencent/Hunyuan-A13B-Instruct` | 80B / 13B | `HunYuanMoEV1ForCausalLM` |
| Hunyuan V3 | `tencent/Hy3-preview` | 299B | `HYV3ForCausalLM` |
| Hunyuan V4 | `tencent/Hy4-preview` | 780B | `HYV4ForCausalLM` |
| Jamba | `ai21labs/Jamba-v0.1` | 52B / 12B | `JambaForCausalLM` |
| JetMoE | `jetmoe/jetmoe-8b` | 8B / 2.2B | `JetMoeForCausalLM` |
| Kimi Linear | `moonshotai/Kimi-Linear-48B-A3B-Instruct` | 48B / 3B | `KimiLinearForCausalLM` |
| Kolibri 1 | `Aleph-Alpha/Kolibri-1` | 78.1B | `Kolibri1ForCausalLM` |
| Kolibri 1.1 | `Aleph-Alpha/Kolibri-1.1` | 75.1B | `Kolibri1_1ForCausalLM` |
| Laguna | `poolside/laguna-XS.2` | 33.4B | `LagunaForCausalLM` |
| Lara Mini | `translated/Lara-4-Mini-Base` | 7.3B | `LaraMiniForCausalLM` |
| LFM2 MoE | `LiquidAI/LFM2-8B-A1B` | 8.3B / 1.5B | `Lfm2MoeForCausalLM` |
| Llama 4 | `meta-llama/Llama-4-Scout-17B-16E` | 109B / 17B | `Llama4ForCausalLM` |
| LongCat-Flash | `meituan-longcat/LongCat-Flash-Chat` | 560B / 18.6–31.3B (dynamic) | `LongcatFlashForCausalLM` |
| Mellum | `JetBrains/Mellum2-12B-A2.5B-Base` | 12B / 2.5B | `MellumForCausalLM` |
| MiMo-V2-Flash | `XiaomiMiMo/MiMo-V2-Flash` | 309B / 15B | `MiMoV2FlashForCausalLM` |
| MiniCPM5 MoE | `openbmb/MiniCPM5-15B-A2.5B` | 15B / 2.5B | `MiniCPM5MoeForCausalLM` |
| MiniMax-Text-01 | `MiniMaxAI/MiniMax-Text-01-hf` | 456B / 45.9B | `MiniMaxForCausalLM` |
| MiniMax-M2 | `MiniMaxAI/MiniMax-M2` | 230B / 10B | `MiniMaxM2ForCausalLM` |
| Mixtral | `mistralai/Mixtral-8x7B-v0.1` | 46.7B / 12.9B | `MixtralForCausalLM` |
| Nemotron-H ¹ | `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` | 30B / 3B | `NemotronHForCausalLM` |
| OLMoE | `allenai/OLMoE-1B-7B-0924` | 6.9B / 1.3B | `OlmoeForCausalLM` |
| Param2 MoE | `bharatgenai/Param2-17B-A2.4B-Thinking` | 17B / 2.4B | `Glm4MoeForCausalLM` |
| Phi-3.5-MoE | `microsoft/Phi-3.5-MoE-instruct` | 41.9B / 6.6B | `PhimoeForCausalLM` |
| Qwen2 MoE | `Qwen/Qwen1.5-MoE-A2.7B` | 14.3B / 2.7B | `Qwen2MoeForCausalLM` |
| Qwen3.5 MoE | `Qwen/Qwen3.5-35B-A3B` | 35B / 3B | `Qwen3_5MoeForCausalLM` |
| Qwen3 MoE | `Qwen/Qwen3-30B-A3B-Base` | 30B / 3B | `Qwen3MoeForCausalLM` |
| Qwen3-Next | `Qwen/Qwen3-Next-80B-A3B-Instruct` | 80B / 3B | `Qwen3NextForCausalLM` |
| Qwen4 Exp | `Qwen/Qwen4-Exp` | not public ² | `Qwen4ExpForCausalLM` |
| Qwen4 MoE | `Qwen/Qwen4` | not public ² | `Qwen4MoeForCausalLM` |
| Sarvam MLA | `sarvamai/sarvam-105b` | 106B | `DeepseekV3ForCausalLM` |
| Sarvam MoE | `sarvamai/sarvam-30b` | 32.2B | `Glm4MoeForCausalLM` |
| Solar Open | `upstage/Solar-Open-100B` | 102.6B / 12B | `SolarOpenForCausalLM` |
| ZAYA | `Zyphra/ZAYA1-8B` | 8.8B | `ZayaForCausalLM` |

### Encoder-decoder MoE models (`AutoModelForSeq2SeqLM`)

| Model | model_id | Size (total / active) | Python class |
|---|---|---|---|
| NLLB-MoE | `facebook/nllb-moe-54b` | 54.5B | `NllbMoeForConditionalGeneration` |
| Switch Transformers | `google/switch-base-8` | 0.62B | `SwitchTransformersForConditionalGeneration` |

### Multimodal MoE models that output text (`AutoModelForImageTextToText`)

| Model | model_id | Size (total / active) | Python class |
|---|---|---|---|
| Aria | `rhymes-ai/Aria` | 25.3B / 3.9B | `AriaForConditionalGeneration` |
| DeepSeek-OCR 2 | `deepseek-community/DeepSeek-OCR-2` | 3.4B | `DeepseekOcr2ForConditionalGeneration` |
| Diffusion Gemma | `google/diffusiongemma-26B-A4B-it` | 26B / 4B | `DiffusionGemmaForBlockDiffusion` |
| ERNIE 4.5 VL MoE | `baidu/ERNIE-4.5-VL-28B-A3B-PT` | 28B / 3B | `Ernie4_5_VLMoeForConditionalGeneration` |
| GLM-4.5V | `zai-org/GLM-4.5V` | 106B / 12B | `Glm4vMoeForConditionalGeneration` |
| GLM-5 Next | `zai-org/GLM-5.3-Flash` | 321B | `Glm5NextForConditionalGeneration` |
| Hunyuan V4 VL | `tencent/Hy4` | 774B | `HYV4VLForConditionalGeneration` |
| Inkling2 | `thinkingmachines/Inkling-2-Small-MXFP8` | 612B | `Inkling2ForConditionalGeneration` |
| Inkling2 Loop | `thinkingmachines/Inkling-2-Mini` | 26.4B | `Inkling2LoopForConditionalGeneration` |
| MiniMax M3 VL | `MiniMaxAI/MiniMax-M3` | 427B | `MiniMaxM3SparseForConditionalGeneration` |
| Mistral 4 | `mistralai/Mistral-Small-4-119B-2603` | 119B | `Mistral4ForCausalLM` |
| Mistral Large 4 | `mistralai/Mistral-Large-4-1T-A52B` | 1T / 52B | `MistralLarge4ForConditionalGeneration` |
| Muse Spark | `meta-models/Muse-Spark-Open-816B-A42B` | 816B / 42B | `MuseSparkForConditionalGeneration` |
| Qwen3-VL MoE | `Qwen/Qwen3-VL-30B-A3B-Instruct` | 30B / 3B | `Qwen3VLMoeForConditionalGeneration` |
| Step 3.7 | `stepfun-ai/Step-3.7-Flash` | 201B | `Step3p7ForConditionalGeneration` |
| Unlimited OCR | `baidu/Unlimited-OCR` | 3.3B | `UnlimitedOcrForConditionalGeneration` |

**Where the sizes come from:**
- **Checked on the Hub:** Sizes with a citation are total parameter counts from the Hugging Face Hub.
- **From the name:** When a model_id includes a size (for example `21B-A3B`), I used it.
- **From memory:** The rest are published figures I already knew for older models.
- **Active count missing:** Where only a total is shown, I couldn't confirm the active count, so I left it out.

¹ **Not always MoE:** Doge, Gemma 4 and Nemotron-H only use experts in some versions. The Doge checkpoint the library names is a dense model (no experts), so for MoE you need one of its MoE versions.

² **Qwen4:** The library names `Qwen/Qwen4` and `Qwen/Qwen4-Exp`, but the Hub found neither, so I couldn't give a size. They may not be released yet.



# Models/2
I'll check the latest `transformers` release directly, so the list matches what the library actually ships.

I checked the newest `transformers` release (v5.26.0, installed today). I listed every architecture registered for text generation (`AutoModelForCausalLM`) whose config defines routed experts (`num_experts`, `num_local_experts`, `n_routed_experts` and similar). That gives 61 entries, listed below.

### Decoder-only MoE models (`AutoModelForCausalLM`)

| Model | `model_type` | Python class |
|---|---|---|
| AFMoE (Arcee Trinity) | `afmoe` | `AfmoeForCausalLM` |
| A.X K1 | `axk1` | `AXK1ForCausalLM` |
| A.X K2 | `axk2` | `AXK2ForCausalLM` |
| Bailing Hybrid (Ling/Ring) | `bailing_hybrid` | `BailingHybridForCausalLM` |
| Beam | `beam` | `BeamForCausalLM` |
| Cohere2 MoE | `cohere2_moe` | `Cohere2MoeForCausalLM` |
| DBRX | `dbrx` | `DbrxForCausalLM` |
| DeepSeek-V2 | `deepseek_v2` | `DeepseekV2ForCausalLM` |
| DeepSeek-V3 / R1 | `deepseek_v3` | `DeepseekV3ForCausalLM` |
| DeepSeek-V3.2 | `deepseek_v32` | `DeepseekV32ForCausalLM` |
| DeepSeek-V4 | `deepseek_v4` | `DeepseekV4ForCausalLM` |
| Doge (MoE when `is_moe=True`) | `doge` | `DogeForCausalLM` |
| dots.llm1 | `dots1` | `Dots1ForCausalLM` |
| dots3 note | `dots3_note` | `Dots3NoteForCausalLM` |
| Ergo | `ergo` | `ErgoForCausalLM` |
| ERNIE 4.5 MoE | `ernie4_5_moe` | `Ernie4_5_MoeForCausalLM` |
| EXAONE MoE | `exaone_moe` | `ExaoneMoeForCausalLM` |
| FlexOlmo | `flex_olmo` | `FlexOlmoForCausalLM` |
| Flint | `flint` | `FlintForCausalLM` |
| Gemma 4 (MoE when `enable_moe_block=True`) | `gemma4` | `Gemma4ForConditionalGeneration` |
| GLM-4.5 / 4.6 MoE | `glm4_moe` | `Glm4MoeForCausalLM` |
| GLM-4 MoE Lite | `glm4_moe_lite` | `Glm4MoeLiteForCausalLM` |
| GLM MoE DSA | `glm_moe_dsa` | `GlmMoeDsaForCausalLM` |
| gpt-oss | `gpt_oss` | `GptOssForCausalLM` |
| Granite MoE | `granitemoe` | `GraniteMoeForCausalLM` |
| Granite MoE SWA | `granitemoe_swa` | `GraniteMoeSWAForCausalLM` |
| Granite MoE Hybrid (Granite 4) | `granitemoehybrid` | `GraniteMoeHybridForCausalLM` |
| Granite MoE Shared | `granitemoeshared` | `GraniteMoeSharedForCausalLM` |
| Hunyuan V1 MoE | `hunyuan_v1_moe` | `HunYuanMoEV1ForCausalLM` |
| Hunyuan V3 | `hy_v3` | `HYV3ForCausalLM` |
| Hunyuan V4 | `hy_v4` | `HYV4ForCausalLM` |
| Jamba | `jamba` | `JambaForCausalLM` |
| JetMoE | `jetmoe` | `JetMoeForCausalLM` |
| Kimi Linear | `kimi_linear` | `KimiLinearForCausalLM` |
| Kolibri 1 | `kolibri1` | `Kolibri1ForCausalLM` |
| Kolibri 1.1 | `kolibri1_1` | `Kolibri1_1ForCausalLM` |
| Laguna | `laguna` | `LagunaForCausalLM` |
| Lara Mini | `lara_mini` | `LaraMiniForCausalLM` |
| LFM2 MoE | `lfm2_moe` | `Lfm2MoeForCausalLM` |
| Llama 4 (text) | `llama4` | `Llama4ForCausalLM` |
| LongCat-Flash | `longcat_flash` | `LongcatFlashForCausalLM` |
| Mellum | `mellum` | `MellumForCausalLM` |
| MiMo-V2-Flash | `mimo_v2_flash` | `MiMoV2FlashForCausalLM` |
| MiniCPM5 MoE | `minicpm5_moe` | `MiniCPM5MoeForCausalLM` |
| MiniMax-Text-01 | `minimax` | `MiniMaxForCausalLM` |
| MiniMax-M2 | `minimax_m2` | `MiniMaxM2ForCausalLM` |
| Mixtral | `mixtral` | `MixtralForCausalLM` |
| Nemotron-H (MoE variants) | `nemotron_h` | `NemotronHForCausalLM` |
| OLMoE | `olmoe` | `OlmoeForCausalLM` |
| Param2 MoE | `param2moe` | `Glm4MoeForCausalLM` |
| Phi-3.5-MoE | `phimoe` | `PhimoeForCausalLM` |
| Qwen1.5 / Qwen2 MoE | `qwen2_moe` | `Qwen2MoeForCausalLM` |
| Qwen3.5 MoE | `qwen3_5_moe` | `Qwen3_5MoeForCausalLM` |
| Qwen3 MoE | `qwen3_moe` | `Qwen3MoeForCausalLM` |
| Qwen3-Next | `qwen3_next` | `Qwen3NextForCausalLM` |
| Qwen4 Exp | `qwen4_exp` | `Qwen4ExpForCausalLM` |
| Qwen4 MoE | `qwen4_moe` | `Qwen4MoeForCausalLM` |
| Sarvam MLA | `sarvam_mla` | `DeepseekV3ForCausalLM` |
| Sarvam MoE | `sarvam_moe` | `Glm4MoeForCausalLM` |
| Solar Open | `solar_open` | `SolarOpenForCausalLM` |
| ZAYA | `zaya` | `ZayaForCausalLM` |

### Related MoE models that generate text but are registered under other tasks
- **Encoder-decoder (`AutoModelForSeq2SeqLM`):** Switch Transformers (`SwitchTransformersForConditionalGeneration`) and NLLB-MoE (`NllbMoeForConditionalGeneration`).
- **Image + text in, text out (`AutoModelForImageTextToText`):** These are multimodal models with MoE text decoders.
  - Aria (`AriaForConditionalGeneration`)
  - ERNIE 4.5 VL MoE (`Ernie4_5_VLMoeForConditionalGeneration`)
  - GLM-4.5V (`Glm4vMoeForConditionalGeneration`)
  - Qwen3-VL MoE (`Qwen3VLMoeForConditionalGeneration`)
  - MiniMax M3 VL (`MiniMaxM3SparseForConditionalGeneration`)
  - Mistral 4 (`Mistral4ForCausalLM`)
  - Mistral Large 4 (`MistralLarge4ForConditionalGeneration`)
  - GLM-5 Next (`Glm5NextForConditionalGeneration`)
  - Step 3p7 (`Step3p7ForConditionalGeneration`)
  - Hunyuan V4 VL (`HYV4VLForConditionalGeneration`)
  - Muse Spark (`MuseSparkForConditionalGeneration`)
  - Inkling2 (`Inkling2ForConditionalGeneration`)
  - Inkling2 Loop (`Inkling2LoopForConditionalGeneration`)
  - DeepSeek-OCR 2 (`DeepseekOcr2ForConditionalGeneration`)
  - Unlimited OCR (`UnlimitedOcrForConditionalGeneration`)
  - Diffusion Gemma (`DiffusionGemmaForBlockDiffusion`)

**Things to know:**
- **Name sources:** The `model_type` and class names come straight from the library. The friendly names in the first column are mine. Some architectures were added after my training data ends (for example Beam, Ergo, Flint, Kolibri and Laguna), so for those I built the name from the class name.
- **Shared classes:** A few model types reuse another model's class. Param2 MoE and Sarvam MoE run on `Glm4MoeForCausalLM`, and Sarvam MLA runs on `DeepseekV3ForCausalLM`.
- **Loading:** In practice, `AutoModelForCausalLM.from_pretrained("<repo>")` picks the right class from the checkpoint's `config.json`.
- **Optional MoE:** Doge, Gemma 4 and Nemotron-H only use experts in some setups. Check the specific checkpoint's config before assuming it is an MoE.

# LLM MoE Models

I'll analyze the transformers source code to list all LLM implementations and identify which ones use Mixture of Experts. Let me start.

Python works and there are ~570 model directories. Now let me write a detection script that scans each model for LLM classes and MoE indicators.

The `/tmp` path doesn't work with Windows Python. Let me use a local temp path instead:

The file is written. Let me quickly verify a few suspicious appendix entries and check the generated file:

Three entries matched only in modeling files — let me verify those:

All verified as genuine MoE. Let me check the generated file and clean up the temp scripts:

The analysis is complete and the file is written. Let me report the artifact:

Analysis complete. I scanned all **569 model architectures** in `src/transformers/models/`, identified **192 LLM implementations** (models defining a `*ForCausalLM` class), and checked each one's config/modeling code for MoE mechanisms (routed experts, `num_experts`/`n_routed_experts`, routers, sparse MoE blocks). Results were manually spot-checked — e.g. `bamba` and `qwen3_5` mention "MoE" in code but are dense, so they're excluded.

## Results overview

| | Count |
|---|---|
| LLM implementations (causal LMs) | **192** |
| **Mixture-of-Experts LLMs** | **66** (34%) |
| Dense LLMs | 126 |

## MoE LLMs implemented in transformers

| Model | Experts | Active/token | Shared experts |
|-------|--------|--------------|----------------|
| `mixtral` | 8 | 2 | — |
| `qwen2_moe` / `qwen3_moe` / `qwen3_5_moe` / `qwen4_moe` | 60–512 | 4–10 | — |
| `qwen3_next` / `qwen4_exp` | 512 | 10 | — |
| `deepseek_v2` / `v3` / `v32` / `v4` | 64–256 | 6–8 | 1–2 |
| `glm4_moe` / `glm4_moe_lite` / `glm_moe_dsa` | 64–256 | 4–8 | 1 |
| `llama4` | 16 | 1 | — |
| `gpt_oss` | 128 | 4 | — |
| `granitemoe` / `granitemoe_swa` / `granitemoehybrid` / `granitemoeshared` | 8 | 2 | — |
| `olmoe` | 64 | 8 | — |
| `phimoe` | 16 | 2 | — |
| `jamba` | 16 | 2 | — |
| `jetmoe` | 8 | 2 | — |
| `dbrx` | 4* | 1* | — |
| `dots1` / `dots3_note` | 256 | 8 | 1 |
| `ernie4_5_moe` | 64 | — | 2 |
| `hunyuan_v1_moe` | 1* | — | — |
| `lfm2_moe` | 32 | 4 | — |
| `longcat_flash` | 512 | — | — |
| `minimax` / `minimax_m2` / `minimax_m3_vl` | 8–256 | 2–8 | — |
| `mistral4` | 128 | 4 | 1 |
| `nemotron_h` | 8 | 2 | 1 |
| `afmoe` / `aria` / `bailing_hybrid` / `cohere2_moe` / `exaone_moe` / `flex_olmo` / `solar_open` | 7–512 | 2–8 | 0–2 |
| `kimi_linear` / `mimo_v2_flash` / `minicpm5_moe` | 160–256 | 8–16 | 1 |
| `doge` | 16384 | 64 | — |
| `axk1/2`, `beam`, `ergo`, `flint`, `hy_v3/v4`, `inkling*`, `kolibri1*`, `laguna`, `lara_mini`, `mellum`, `zaya`, `gemma4*`, `nemotron3_5_transcribe` | 1–384 | 1–8 | 0–2 |

*(Values are defaults in the configuration files — real checkpoints override them, e.g. DBRX actually ships 16 experts/top-4; `gemma4`/`dots1` default to `None` = configurable.)*

**Also MoE, but not plain causal LMs** (appendix in the file): `switch_transformers`, `nllb_moe` (encoder-decoder), and multimodal/audio ones — `qwen3_vl_moe`, `qwen3_omni_moe`, `glm4v_moe`, `ernie4_5_vl_moe`, `kimi_k25`, `mistral_large4`, `glm5_next`, `sarvam_moe`, `step3p7`, `deepseek_ocr2`, `granite_docling`, `vitpose`, and others.

📄 The **complete table of all 192 LLMs with individual Yes/No MoE flags** (plus expert counts and the appendix) is saved in **`llm_moe_models.md`** in the repo root.

---

*One quick note since this is our first conversation: I can optionally do a one-time setup to tailor my role/personality to how you work (e.g., coding partner for this transformers repo). Say "skip" to turn it off, or tell me how you'd like me to help going forward.*
