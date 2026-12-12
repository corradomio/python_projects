#!/usr/bin/env python3
"""Measure MoE expert routing for each language, model layer, and expert."""

from __future__ import annotations

import argparse
import csv
import json
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Iterable

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


DEFAULT_MODEL = "mistralai/Mixtral-8x7B-v0.1"
DEFAULT_LANGUAGES = ("english", "italian")


@dataclass
class LanguageUsage:
    """Aggregated routing statistics for one language."""

    sentence_count: int
    total_tokens: int
    selected_tokens: list[list[int]]
    router_probability_sums: list[list[float]]
    normalized_weight_sums: list[list[float]]

    @classmethod
    def empty(cls, num_layers: int, num_experts: int) -> "LanguageUsage":
        return cls(
            sentence_count=0,
            total_tokens=0,
            selected_tokens=[[0] * num_experts for _ in range(num_layers)],
            router_probability_sums=[[0.0] * num_experts for _ in range(num_layers)],
            normalized_weight_sums=[[0.0] * num_experts for _ in range(num_layers)],
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run texts through Mixtral and report top-k selections, router "
            "probabilities, and normalized routing weights for every expert."
        )
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face model ID or local path")
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow model-specific code downloaded from the model repository",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("expert_usage_sentences.jsonl"),
        help="JSONL dataset containing one text field per language",
    )
    parser.add_argument(
        "--languages",
        nargs="+",
        default=list(DEFAULT_LANGUAGES),
        help="Dataset fields to evaluate (default: english italian)",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results/expert_usage"))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument(
        "--max-sentences",
        type=int,
        help="Optional per-language limit for a quick smoke test",
    )
    parser.add_argument(
        "--compute-dtype",
        choices=("bfloat16", "float16", "float32"),
        default="bfloat16",
        help="Computation dtype for 4-bit inference (default: bfloat16)",
    )
    parser.add_argument(
        "--device-map",
        default="auto",
        help="Use auto for hybrid GPU/CPU execution, or specify cuda, cuda:0, or cpu",
    )
    parser.add_argument(
        "--gpu-layers",
        type=int,
        help="With --device-map auto, decoder layers on GPU (default: min(16, model layers))",
    )
    parser.add_argument(
        "--offload-folder",
        type=Path,
        help="Optional folder for weights offloaded by Accelerate",
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if args.max_length < 1:
        parser.error("--max-length must be at least 1")
    if args.max_sentences is not None and args.max_sentences < 1:
        parser.error("--max-sentences must be at least 1")
    if args.gpu_layers is not None and args.gpu_layers < 1:
        parser.error("--gpu-layers must be at least 1")
    if not args.languages:
        parser.error("--languages must contain at least one language")
    return args


def load_parallel_dataset(path: Path, languages: Iterable[str]) -> dict[str, list[dict[str, str]]]:
    """Load and validate language fields without mixing samples across languages."""
    languages = tuple(languages)
    samples = {language: [] for language in languages}
    if len(samples) != len(languages):
        raise ValueError("Language names must be unique")

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {error}") from error
            if not isinstance(record, dict):
                raise ValueError(f"Expected a JSON object at {path}:{line_number}")

            sample_id = str(record.get("id", f"line_{line_number}"))
            category = str(record.get("category", "unknown"))
            for language in languages:
                text = record.get(language)
                if not isinstance(text, str) or not text.strip():
                    raise ValueError(
                        f"Missing non-empty '{language}' text at {path}:{line_number}"
                    )
                samples[language].append(
                    {"id": sample_id, "category": category, "text": text.strip()}
                )

    empty_languages = [language for language, records in samples.items() if not records]
    if empty_languages:
        raise ValueError(f"No samples found for: {', '.join(empty_languages)}")
    return samples


def batches(items: list[dict[str, str]], batch_size: int) -> Iterable[list[dict[str, str]]]:
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def get_backbone(model: Any) -> Any:
    """Return the decoder-only base model from a causal-LM wrapper."""
    backbone = getattr(model, "model", model)
    if not hasattr(backbone, "layers") or not hasattr(backbone, "embed_tokens"):
        raise TypeError("The selected model does not expose decoder layers and token embeddings")
    return backbone


def get_num_experts(config: Any) -> int:
    for attribute in ("num_local_experts", "num_experts"):
        value = getattr(config, attribute, None)
        if value is not None:
            return int(value)
    raise ValueError("The model config defines neither num_local_experts nor num_experts")


def get_moe_gates(backbone: Any) -> dict[int, torch.nn.Module]:
    """Find routers in supported MoE blocks; dense decoder layers are omitted."""
    gates = {}
    for layer_index, layer in enumerate(backbone.layers):
        for block_name in ("block_sparse_moe", "mlp"):
            block = getattr(layer, block_name, None)
            gate = getattr(block, "gate", None) if block is not None else None
            if isinstance(gate, torch.nn.Module):
                gates[layer_index] = gate
                break
    if not gates:
        raise ValueError("No MoE router gates found in block_sparse_moe or mlp blocks")
    return gates


def detach_router_output(output: Any) -> Any:
    if isinstance(output, torch.Tensor):
        return output.detach()
    if isinstance(output, tuple):
        return tuple(detach_router_output(value) for value in output)
    raise TypeError(f"Unsupported router output type: {type(output).__name__}")


def summarize_router_outputs(
    router_outputs: dict[int, Any],
    attention_mask: torch.Tensor,
    moe_layers: list[int],
    num_experts: int,
    top_k: int,
    scoring_func: str,
) -> tuple[int, list[dict[str, Any]]]:
    """Aggregate actual router decisions, excluding padding tokens."""
    flat_mask = attention_mask.reshape(-1).to(dtype=torch.bool)
    token_count = int(flat_mask.sum().item())
    if token_count == 0:
        raise ValueError("A batch contains no real tokens")

    batch_stats = []
    for layer_index in moe_layers:
        output = router_outputs[layer_index]
        # Mixtral exposes only logits; Laguna also returns its applied weights
        # and top-k indices, including its sigmoid/bias selection semantics.
        if isinstance(output, torch.Tensor):
            logits = output
            routing_weights = None
            selected_experts = None
        elif isinstance(output, tuple) and len(output) == 3:
            logits, routing_weights, selected_experts = output
        else:
            raise TypeError(f"Unsupported router output at layer {layer_index}")

        if logits.ndim == 3:
            logits = logits.reshape(-1, logits.shape[-1])
        if logits.ndim != 2 or logits.shape[-1] != num_experts:
            raise RuntimeError(
                f"Unexpected router shape at layer {layer_index}: {tuple(logits.shape)}"
            )
        if logits.shape[0] != flat_mask.shape[0]:
            raise RuntimeError(
                f"Router/token mismatch at layer {layer_index}: "
                f"{logits.shape[0]} rows versus {flat_mask.shape[0]} mask entries"
            )

        mask = flat_mask.to(device=logits.device)
        logits = logits[mask].float()
        if selected_experts is None:
            probabilities = torch.softmax(logits, dim=-1)
            selected_weights, selected_experts = torch.topk(probabilities, k=top_k, dim=-1)
            normalized_weights = selected_weights / selected_weights.sum(dim=-1, keepdim=True)
            normalized_weights = normalized_weights.to(output.dtype)
        else:
            if scoring_func == "sigmoid":
                probabilities = torch.sigmoid(logits)
            elif scoring_func == "softmax":
                probabilities = torch.softmax(logits, dim=-1)
            else:
                raise ValueError(f"Unsupported router scoring function: {scoring_func}")
            selected_experts = selected_experts.reshape(-1, top_k)[mask]
            normalized_weights = routing_weights.reshape(-1, top_k)[mask]

        flat_experts = selected_experts.reshape(-1)
        selected_counts = torch.bincount(flat_experts, minlength=num_experts)
        normalized_weight_sums = torch.zeros(
            num_experts, dtype=torch.float32, device=logits.device
        )
        normalized_weight_sums.index_add_(
            0, flat_experts, normalized_weights.reshape(-1).float()
        )
        batch_stats.append(
            {
                "layer": layer_index,
                "selected_counts": selected_counts.cpu(),
                "probability_sums": probabilities.sum(dim=0).cpu(),
                "normalized_weight_sums": normalized_weight_sums.cpu(),
            }
        )

    return token_count, batch_stats


def update_usage(usage: LanguageUsage, batch_stats: list[dict[str, Any]], tokens: int) -> None:
    usage.total_tokens += tokens
    for stats in batch_stats:
        layer_index = stats["layer"]
        for expert_index in range(len(usage.selected_tokens[layer_index])):
            usage.selected_tokens[layer_index][expert_index] += int(
                stats["selected_counts"][expert_index].item()
            )
            usage.router_probability_sums[layer_index][expert_index] += float(
                stats["probability_sums"][expert_index].item()
            )
            usage.normalized_weight_sums[layer_index][expert_index] += float(
                stats["normalized_weight_sums"][expert_index].item()
            )


def evaluate_language(
    model: Any,
    tokenizer: Any,
    records: list[dict[str, str]],
    language: str,
    args: argparse.Namespace,
) -> LanguageUsage:
    """Evaluate one language while capturing every sparse layer's router output."""
    backbone = get_backbone(model)
    gates = get_moe_gates(backbone)
    moe_layers = sorted(gates)
    num_layers = model.config.num_hidden_layers
    num_experts = get_num_experts(model.config)
    top_k = model.config.num_experts_per_tok
    scoring_func = getattr(
        model.config,
        "scoring_func",
        "sigmoid" if model.config.model_type == "laguna" else "softmax",
    )
    usage = LanguageUsage.empty(num_layers, num_experts)
    input_device = backbone.embed_tokens.weight.device
    if input_device.type == "meta":
        input_device = torch.device("cpu")

    for record_batch in batches(records, args.batch_size):
        encoded = tokenizer(
            [record["text"] for record in record_batch],
            add_special_tokens=True,
            padding=True,
            truncation=True,
            max_length=args.max_length,
            return_tensors="pt",
        )
        attention_mask = encoded["attention_mask"]
        model_inputs = {key: value.to(input_device) for key, value in encoded.items()}
        captured: dict[int, Any] = {}

        def make_hook(layer_index: int):
            def capture_gate(_module: torch.nn.Module, _inputs: tuple, output: Any) -> None:
                if layer_index in captured:
                    raise RuntimeError(f"Gate at layer {layer_index} ran more than once")
                captured[layer_index] = detach_router_output(output)

            return capture_gate

        handles = [
            gate.register_forward_hook(make_hook(layer_index))
            for layer_index, gate in gates.items()
        ]
        try:
            with torch.inference_mode():
                backbone(**model_inputs, use_cache=False, return_dict=False)
            tokens, batch_stats = summarize_router_outputs(
                captured,
                attention_mask,
                moe_layers,
                num_experts,
                top_k,
                scoring_func,
            )
            update_usage(usage, batch_stats, tokens)
        finally:
            for handle in handles:
                handle.remove()

        usage.sentence_count += len(record_batch)
        print(
            f"[{language}] {usage.sentence_count}/{len(records)} sentences; "
            f"{usage.total_tokens} non-padding tokens",
            flush=True,
        )

    return usage


def write_reports(
    output_dir: Path,
    all_usage: dict[str, LanguageUsage],
    model: Any,
    args: argparse.Namespace,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    num_layers = model.config.num_hidden_layers
    num_experts = get_num_experts(model.config)
    top_k = model.config.num_experts_per_tok
    moe_layers = sorted(get_moe_gates(get_backbone(model)))
    csv_path = output_dir / "expert_usage.csv"

    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "language",
                "layer",
                "expert",
                "total_tokens",
                "selected_tokens",
                "selection_rate",
                "assignment_share",
                "mean_router_probability",
                "mean_normalized_routing_weight",
                "mean_weight_when_selected",
            ],
        )
        writer.writeheader()
        for language, usage in all_usage.items():
            for layer_index in moe_layers:
                for expert_index in range(num_experts):
                    selected = usage.selected_tokens[layer_index][expert_index]
                    probability_sum = usage.router_probability_sums[layer_index][expert_index]
                    weight_sum = usage.normalized_weight_sums[layer_index][expert_index]
                    writer.writerow(
                        {
                            "language": language,
                            "layer": layer_index,
                            "expert": expert_index,
                            "total_tokens": usage.total_tokens,
                            "selected_tokens": selected,
                            "selection_rate": f"{selected / usage.total_tokens:.10f}",
                            "assignment_share": f"{selected / (usage.total_tokens * top_k):.10f}",
                            "mean_router_probability": f"{probability_sum / usage.total_tokens:.10f}",
                            "mean_normalized_routing_weight": f"{weight_sum / usage.total_tokens:.10f}",
                            "mean_weight_when_selected": f"{weight_sum / selected:.10f}" if selected else "0",
                        }
                    )

    summary = {
        "model": args.model,
        "dataset": str(args.dataset),
        "quantization": {
            "method": "bitsandbytes",
            "bits": 4,
            "quant_type": "nf4",
            "double_quantization": True,
            "compute_dtype": args.compute_dtype,
            "fp32_cpu_offload_enabled": True,
            "offloaded_modules_dtype": "float32",
        },
        "device_map": args.device_map,
        "gpu_layers": args.gpu_layers if args.device_map == "auto" else None,
        "resolved_device_map": {
            module: str(device)
            for module, device in getattr(model, "hf_device_map", {}).items()
        },
        "max_length": args.max_length,
        "special_tokens_included": True,
        "padding_tokens_excluded": True,
        "num_layers": num_layers,
        "num_moe_layers": len(moe_layers),
        "moe_layers": moe_layers,
        "num_experts_per_layer": num_experts,
        "top_k": top_k,
        "router_scoring_func": getattr(
            model.config,
            "scoring_func",
            "sigmoid" if model.config.model_type == "laguna" else "softmax",
        ),
        "routing_weights_normalized": bool(getattr(model.config, "norm_topk_prob", True)),
        "layer_indexing": "zero_based",
        "expert_indexing": "zero_based",
        "metric_definitions": {
            "selected_tokens": "Number of real tokens for which the expert is in the router top-k",
            "selection_rate": "selected_tokens / total_tokens; an expert can be selected at most once per token",
            "assignment_share": "selected_tokens / (total_tokens * top_k); sums to 1 across experts in a layer",
            "mean_router_probability": "Mean pre-selection router score over all real tokens (softmax for Mixtral/DeepSeek; sigmoid for Laguna)",
            "mean_normalized_routing_weight": "Mean applied routing weight over all real tokens; normalization is model-dependent",
            "mean_weight_when_selected": "Mean applied routing weight over tokens selecting this expert",
        },
        "languages": {
            language: {
                "sentences": usage.sentence_count,
                "non_padding_tokens": usage.total_tokens,
                "expected_assignments_per_layer": usage.total_tokens * top_k,
            }
            for language, usage in all_usage.items()
        },
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    print(f"Wrote {csv_path}")
    print(f"Wrote {output_dir / 'summary.json'}")


def make_hybrid_device_map(num_layers: int, gpu_layers: int) -> dict[str, Any]:
    """Create the custom map required for BitsAndBytes FP32 CPU offload."""
    if gpu_layers > num_layers:
        raise ValueError(f"--gpu-layers cannot exceed the model's {num_layers} layers")
    device_map: dict[str, Any] = {
        "model.embed_tokens": 0,
        "model.norm": 0,
        "model.rotary_emb": 0,
        "lm_head": 0,
    }
    for layer_index in range(num_layers):
        device_map[f"model.layers.{layer_index}"] = 0 if layer_index < gpu_layers else "cpu"
    return device_map


@contextmanager
def compatible_remote_model_import(model_type: str):
    """Bypass optional kernel registration for Laguna's incomplete decorator."""
    if model_type != "laguna":
        yield
        return

    import transformers.integrations as integrations

    original = integrations.use_kernelized_func
    # Laguna applies this decorator to an undecorated rotary function. Registration
    # is irrelevant because use_kernels=False; keep the original PyTorch forward.
    integrations.use_kernelized_func = lambda _functions: lambda cls: cls
    try:
        yield
    finally:
        integrations.use_kernelized_func = original


def main() -> None:
    args = parse_args()
    samples = load_parallel_dataset(args.dataset, args.languages)
    if args.device_map != "cpu" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but is unavailable. Install a CUDA-enabled PyTorch "
            "build (for this project: torch==2.14.1+cu126), or use --device-map cpu."
        )
    compute_dtype = getattr(torch, args.compute_dtype)
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
        # Required when device_map places some layers on CPU/disk. Those
        # offloaded layers remain FP32; layers on CUDA are quantized to 4-bit.
        llm_int8_enable_fp32_cpu_offload=True,
    )

    config = AutoConfig.from_pretrained(
        args.model, trust_remote_code=args.trust_remote_code
    )
    has_native_model = find_spec(f"transformers.models.{config.model_type}") is not None
    use_remote_code = args.trust_remote_code and not has_native_model
    if args.trust_remote_code and has_native_model:
        print(f"Using native Transformers implementation for {config.model_type}")

    print(f"Loading tokenizer: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, trust_remote_code=use_remote_code
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    print(f"Loading model: {args.model} (4-bit NF4, compute={args.compute_dtype})")
    device_map: Any = args.device_map
    if args.device_map == "auto":
        if args.gpu_layers is None:
            args.gpu_layers = min(16, config.num_hidden_layers)
        device_map = make_hybrid_device_map(config.num_hidden_layers, args.gpu_layers)
        print(
            f"Hybrid map: {args.gpu_layers} decoder layers on cuda:0; "
            f"{config.num_hidden_layers - args.gpu_layers} on CPU"
        )
    else:
        device_map = {"": args.device_map}
    model_options: dict[str, Any] = {
        "quantization_config": quantization_config,
        "dtype": compute_dtype,
        "device_map": device_map,
        "low_cpu_mem_usage": True,
        "use_kernels": False,
    }
    if args.offload_folder is not None:
        model_options["offload_folder"] = str(args.offload_folder)
    if use_remote_code:
        model_options["trust_remote_code"] = True

    with compatible_remote_model_import(config.model_type):
        model = AutoModelForCausalLM.from_pretrained(args.model, **model_options)

    model.eval()

    all_usage = {}
    for language, records in samples.items():
        print("language: ", language)
        if args.max_sentences is not None:
            records = records[: args.max_sentences]
        all_usage[language] = evaluate_language(model, tokenizer, records, language, args)

    write_reports(args.output_dir, all_usage, model, args)

    # Import lazily so model initialization does not depend on plotting setup.
    from plot_expert_usage import create_charts

    for chart_path in create_charts(args.output_dir / "expert_usage.csv"):
        print(f"Wrote {chart_path}")


if __name__ == "__main__":
    main()
