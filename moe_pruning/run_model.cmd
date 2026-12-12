@echo off
setlocal
set MODEL=%1
set DATASET=expert_usage_sentences.jsonl

set PARAMS=
set PARAMS=%PARAMS% --model %MODEL%
set PARAMS=%PARAMS% --trust-remote-code
set PARAMS=%PARAMS% --dataset %DATASET%
set PARAMS=%PARAMS% --languages english italian
set PARAMS=%PARAMS% --batch-size 1
set PARAMS=%PARAMS% --device-map auto
set PARAMS=%PARAMS% --output-dir "results/%MODEL%/expert_usage"

echo Model %MODEL% ...
if not exist "results/%MODEL%" mkdir /S "results/%MODEL%"

.\.venv\Scripts\python.exe evaluate_expert_usage.py %PARAMS%
endlocal
