@echo off

set MODELS=
rem MODELS=%MODELS% deepseek-ai/DeepSeek-V2-Lite
set MODELS=%MODELS% baidu/ERNIE-4.5-21B-A3B-PT
set MODELS=%MODELS% allenai/FlexOlmo-7x7B-1T
rem MODELS=%MODELS% RecursiveSI/flint
set MODELS=%MODELS% zai-org/GLM-4.7-Flash
set MODELS=%MODELS% openai/gpt-oss-20b
set MODELS=%MODELS% ibm-granite/granite-3.1-3b-a800m-instruct
set MODELS=%MODELS% ibm-granite/granite-swash-3b-a600m
set MODELS=%MODELS% jetmoe/jetmoe-8b
rem MODELS=%MODELS% poolside/laguna-XS.2
set MODELS=%MODELS% LiquidAI/LFM2-8B-A1B
set MODELS=%MODELS% JetBrains/Mellum2-12B-A2.5B-Base
set MODELS=%MODELS% openbmb/MiniCPM5-15B-A2.5B
rem MODELS=%MODELS% mistralai/Mixtral-8x7B-v0.1
set MODELS=%MODELS% nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16
set MODELS=%MODELS% allenai/OLMoE-1B-7B-0924
set MODELS=%MODELS% microsoft/Phi-3.5-MoE-instruct
set MODELS=%MODELS% Qwen/Qwen1.5-MoE-A2.7B
set MODELS=%MODELS% Qwen/Qwen3.5-35B-A3B
set MODELS=%MODELS% Qwen/Qwen3-30B-A3B-Base
set MODELS=%MODELS% sarvamai/sarvam-30b 

for %%v in (%MODELS%) do (
    call run_model.cmd %%v
)