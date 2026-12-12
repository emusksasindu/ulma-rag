# Launch Hyper (ULMA-RAG OpenAI-Compatible Local Server for OpenCode)
$ErrorActionPreference = "Stop"
Set-Location "e:\Model Training"
$env:HYPER_HOST = "127.0.0.1"
$env:HYPER_PORT = "8000"
$env:HYPER_GGUF_PATH = "C:\Users\SasinduSandakalum\.lmstudio\models\lmstudio-community\gemma-4-E4B-it-GGUF\gemma-4-E4B-it-Q4_K_M.gguf"
$env:HYPER_N_CTX = "12288"
$env:HYPER_N_GPU_LAYERS = "99"
$env:HYPER_TOP_K = "3"
$env:HYPER_LATENT_STEPS = "2"

Write-Host "Starting Hyper (Gemma-4 E4B + ULMA-RAG KV-Cache Server) on http://127.0.0.1:8000/v1 ..." -ForegroundColor Cyan
& ".\.venv\Scripts\python.exe" -m uvicorn src.server.openai_api:app --host 127.0.0.1 --port 8000
