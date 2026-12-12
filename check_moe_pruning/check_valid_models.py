import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from common import unload_model
from stdlib.qname import qualified_type
from stdlib import loggingx as logging

from common import (
    load_model,
    find_routers
)

MODEL_NAMES = [
    # "arcee-ai/Trinity-Mini",    # >>> arcee-ai/Trinity-Mini: INVALID (no *TopKRouter modules found in AfmoeForCausalLM; router-like classes: ['AfmoeTokenChoiceRouter'])
    "deepseek-ai/DeepSeek-V2-Lite",
    "baidu/ERNIE-4.5-21B-A3B-PT",
    "allenai/FlexOlmo-7x7B-1T",
    "RecursiveSI/flint",
    "zai-org/GLM-4.7-Flash",
    "openai/gpt-oss-20b",
    "ibm-granite/granite-3.1-3b-a800m-instruct",
    "ibm-granite/granite-swash-3b-a600m",
    "jetmoe/jetmoe-8b",
    "poolside/laguna-XS.2",
    "LiquidAI/LFM2-8B-A1B",
    "JetBrains/Mellum2-12B-A2.5B-Base",
    "openbmb/MiniCPM5-15B-A2.5B",
    "mistralai/Mixtral-8x7B-v0.1",
    "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
    "allenai/OLMoE-1B-7B-0924",
    "microsoft/Phi-3.5-MoE-instruct",
    "Qwen/Qwen1.5-MoE-A2.7B",
    "Qwen/Qwen3.5-35B-A3B",
    "Qwen/Qwen3-30B-A3B-Base",
    "sarvamai/sarvam-30b",
    # "Zyphra/ZAYA1-8B",          # >>> Zyphra/ZAYA1-8B: INVALID (no *TopKRouter modules found in ZayaForCausalLM; router-like classes: ['ZayaRouter', 'ZayaRouterMLP'])

    # Models with problems

    # "SmallDoge/Doge-320M",          # Problem
    # "moonshotai/Kimi-Linear-48B-A3B-Instruct",
    # "translated/Lara-4-Mini-Base",
    # "bharatgenai/Param2-17B-A2.4B-Thinking",
    # "ai21labs/Jamba-v0.1",
    # "ibm-granite/granite-4.0-h-small",
    "ibm-research/moe-7b-1b-active-shared-experts",

]


def main():
    log = logging.getLogger("main")
    for model_name in MODEL_NAMES:
        try:
            log.info(f"Downloading {model_name}")
            # model, tok = load_model(model_name)
            device = "cpu"
            dtype = "float16"
            model = AutoModelForCausalLM.from_pretrained(
                model_name, dtype=getattr(torch, dtype), device_map=device, use_kernels=False
            ).eval()
            tok = AutoTokenizer.from_pretrained(model_name)
            print(f"... {qualified_type(model)}, {qualified_type(tok)}")
            try:
                find_routers(model)
                log.info(f"... {model_name}: valid")
            except Exception as e:
                log.error(f">>> {model_name}: INVALID ({e})")
            model = unload_model(model)
            continue
        except Exception as e:
            log.error(f">>> {model_name}: INVALID ({e})")
            continue



if __name__ == "__main__":
    logging.config.fileConfig('logging_config.ini')
    log = logging.getLogger("main")
    main()