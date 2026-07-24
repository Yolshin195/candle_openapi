# candle_openapi

Пример запуска с другой моделью, это модель нормально использует tools
```bash
cargo run --bin candle-openai-api --release -- \
  --model-id bartowski/Qwen2.5-7B-Instruct-GGUF \
  --gguf-file Qwen2.5-7B-Instruct-Q4_K_M.gguf \
  --tokenizer-id Qwen/Qwen2.5-7B-Instruct
```