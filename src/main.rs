//! ghost-llm-server
//! ====================================================================
//! Однофайловый сервер локальной LLM для кодогенерации на базе Candle.
//!
//! Что делает:
//!   1. При первом запуске скачивает квантованную модель Qwen2.5-Coder-7B-Instruct
//!      в формате GGUF (Q4_K_M) с HuggingFace Hub и кеширует её локально.
//!   2. Загружает модель в память через candle-transformers (бэкенд Metal
//!      для Apple Silicon, либо CPU, если Metal недоступен).
//!   3. Поднимает HTTP-сервер на axum, который реализует подмножество
//!      OpenAI Chat Completions API:
//!         POST /v1/chat/completions   (с поддержкой "stream": true/false)
//!         GET  /v1/models
//!         GET  /health
//!      Этот формат понимают практически все кодинговые агенты (Continue,
//!      Cursor-подобные клиенты, агенты на базе openai-python SDK и т.п.),
//!      достаточно указать им base_url = http://127.0.0.1:8080/v1
//!
//! Запуск:
//!   cargo run --release --features metal
//!   (или просто `cargo run --release`, Metal включён по умолчанию в Cargo.toml)
//!
//! Опции командной строки:
//!   --model-id <repo>     HF repo с GGUF (по умолчанию Qwen/Qwen2.5-Coder-7B-Instruct-GGUF)
//!   --gguf-file <name>    имя файла внутри репозитория (по умолчанию qwen2.5-coder-7b-instruct-q4_k_m.gguf)
//!   --tokenizer-id <repo> HF repo с tokenizer.json (по умолчанию Qwen/Qwen2.5-Coder-7B-Instruct)
//!   --host <addr>         адрес для бинда (по умолчанию 127.0.0.1)
//!   --port <port>         порт (по умолчанию 8080)
//!   --cpu                 принудительно использовать CPU вместо Metal
//!   --context-size <n>    максимальный размер контекста (по умолчанию 8192)
//! ====================================================================

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{anyhow, Context, Result};
use axum::{
    extract::State,
    http::StatusCode,
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Json,
    },
    routing::{get, post},
    Router,
};
use candle_core::quantized::gguf_file;
use candle_core::{Device, Tensor};
use candle_transformers::generation::{LogitsProcessor, Sampling};
use candle_transformers::models::quantized_qwen2::ModelWeights;
use clap::Parser;
use futures_core::Stream;
use serde::{Deserialize, Serialize};
use std::sync::Mutex;
use tokenizers::Tokenizer;
use tower_http::cors::CorsLayer;
use tower_http::trace::TraceLayer;
use tracing::{info, warn};

// ============================================================================
// CLI
// ============================================================================

#[derive(Parser, Debug, Clone)]
#[command(
    name = "ghost-llm-server",
    about = "Локальный LLM-сервер на Candle с OpenAI-совместимым API для кодинговых агентов"
)]
struct Args {
    /// HuggingFace repo id, содержащий GGUF-файл модели
    #[arg(long, default_value = "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF")]
    model_id: String,

    /// Имя GGUF-файла внутри репозитория
    #[arg(long, default_value = "qwen2.5-coder-7b-instruct-q4_k_m.gguf")]
    gguf_file: String,

    /// HuggingFace repo id, из которого берём tokenizer.json
    #[arg(long, default_value = "Qwen/Qwen2.5-Coder-7B-Instruct")]
    tokenizer_id: String,

    /// Адрес для биндинга HTTP-сервера
    #[arg(long, default_value = "127.0.0.1")]
    host: String,

    /// Порт HTTP-сервера
    #[arg(long, default_value_t = 8080)]
    port: u16,

    /// Принудительно использовать CPU (по умолчанию пробуем Metal на macOS)
    #[arg(long, default_value_t = false)]
    cpu: bool,

    /// Максимальный размер контекста в токенах
    #[arg(long, default_value_t = 8192)]
    context_size: usize,

    /// Температура сэмплирования по умолчанию (если не указана в запросе)
    #[arg(long, default_value_t = 0.2)]
    default_temperature: f64,
}

// ============================================================================
// OpenAI-совместимые типы запроса / ответа
// ============================================================================

#[derive(Debug, Deserialize, Clone)]
struct ChatMessage {
    role: String,
    #[serde(deserialize_with = "deserialize_content")]
    content: String,
}

// Вспомогательная функция для десериализации
fn deserialize_content<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::de::{self, Visitor};
    use serde_json::Value;
    use std::fmt;

    struct ContentVisitor;

    impl<'de> Visitor<'de> for ContentVisitor {
        type Value = String;

        fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
            formatter.write_str("a string, a list of strings, or a list of objects like {'type': 'text', 'text': '...'}")
        }

        // Если пришла просто строка
        fn visit_str<E>(self, value: &str) -> Result<String, E> {
            Ok(value.to_owned())
        }

        // Если пришел массив (список)
        fn visit_seq<A>(self, mut seq: A) -> Result<String, A::Error>
        where
            A: serde::de::SeqAccess<'de>,
        {
            let mut result = String::new();
            while let Some(value) = seq.next_element::<Value>()? {
                if let Some(s) = value.as_str() {
                    // Если элемент — строка
                    result.push_str(s);
                } else if let Some(obj) = value.as_object() {
                    // Если элемент — объект, ищем поля "text" или "content"
                    if let Some(text) = obj.get("text").and_then(|v| v.as_str()) {
                        result.push_str(text);
                    } else if let Some(text) = obj.get("content").and_then(|v| v.as_str()) {
                        result.push_str(text);
                    }
                }
            }
            Ok(result)
        }
    }

    deserializer.deserialize_any(ContentVisitor)
}

#[derive(Debug, Deserialize, Clone)]
struct ChatCompletionRequest {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    temperature: Option<f64>,
    #[serde(default)]
    top_p: Option<f64>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stop: Option<Vec<String>>,
    #[serde(default)]
    seed: Option<u64>,
}

#[derive(Debug, Serialize)]
struct ChatCompletionResponse {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<ChatChoice>,
    usage: Usage,
}

#[derive(Debug, Serialize)]
struct ChatChoice {
    index: u32,
    message: ChatMessageOut,
    finish_reason: String,
}

/// Отдельная структура для вывода, чтобы не конфликтовать с Deserialize на ChatMessage
#[derive(Debug, Serialize)]
struct ChatMessageOut {
    role: String,
    content: String,
}

#[derive(Debug, Serialize)]
struct Usage {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
}

#[derive(Debug, Serialize)]
struct ModelsResponse {
    object: &'static str,
    data: Vec<ModelInfo>,
}

#[derive(Debug, Serialize)]
struct ModelInfo {
    id: String,
    object: &'static str,
    owned_by: &'static str,
}

#[derive(Debug, Serialize)]
struct ErrorResponse {
    error: ErrorBody,
}

#[derive(Debug, Serialize)]
struct ErrorBody {
    message: String,
    #[serde(rename = "type")]
    error_type: String,
}

// Чанк для стримингового ответа (формат text/event-stream, как у OpenAI)
#[derive(Debug, Serialize)]
struct ChatCompletionChunk {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<ChunkChoice>,
}

#[derive(Debug, Serialize)]
struct ChunkChoice {
    index: u32,
    delta: ChunkDelta,
    finish_reason: Option<String>,
}

#[derive(Debug, Serialize)]
struct ChunkDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,
}

// ============================================================================
// Инкрементальный декодер токенов
// ============================================================================

struct TokenOutputStream {
    tokenizer: Tokenizer,
    tokens: Vec<u32>,
    prev_decoded_len: usize,
}

impl TokenOutputStream {
    fn new(tokenizer: Tokenizer) -> Self {
        Self {
            tokenizer,
            tokens: Vec::new(),
            prev_decoded_len: 0,
        }
    }

    fn next_token(&mut self, token: u32) -> Result<Option<String>> {
        self.tokens.push(token);
        let full = self
            .tokenizer
            .decode(&self.tokens, true)
            .map_err(|e| anyhow!("ошибка декодирования токенов: {e}"))?;
        if full.len() > self.prev_decoded_len && full.is_char_boundary(self.prev_decoded_len) {
            let new_text = full[self.prev_decoded_len..].to_string();
            self.prev_decoded_len = full.len();
            Ok(Some(new_text))
        } else {
            Ok(None)
        }
    }

    fn decode_all(&self) -> Result<String> {
        self.tokenizer
            .decode(&self.tokens, true)
            .map_err(|e| anyhow!("ошибка декодирования: {e}"))
    }
}

// ============================================================================
// Состояние модели
// ============================================================================

/// Хранит байты GGUF в памяти и пересобирает ModelWeights перед каждым
/// запросом — единственный надёжный способ сбросить KV-cache в candle-
/// transformers без патча внутренностей quantized_qwen2.
struct ModelState {
    gguf_bytes: Arc<Vec<u8>>,
    tokenizer: Tokenizer,
    device: Device,
    eos_token_id: u32,
    im_end_token_id: Option<u32>,
    context_size: usize,
    default_temperature: f64,
    model_label: String,
}

impl ModelState {
    /// Пересобирает свежий ModelWeights с чистым KV-cache из закешированных байт.
    fn fresh_model(&self) -> Result<ModelWeights> {
        let mut cursor = std::io::Cursor::new(self.gguf_bytes.as_slice());
        let content = gguf_file::Content::read(&mut cursor)
            .context("не удалось повторно разобрать GGUF из памяти")?;
        ModelWeights::from_gguf(content, &mut cursor, &self.device)
            .context("не удалось пересобрать ModelWeights")
    }
}

type SharedState = Arc<Mutex<ModelState>>;

// ============================================================================
// Загрузка модели
// ============================================================================

fn load_model(args: &Args) -> Result<ModelState> {
    let device = if args.cpu {
        info!("Используется CPU (принудительно через --cpu)");
        Device::Cpu
    } else {
        match Device::new_metal(0) {
            Ok(dev) => {
                info!("Используется Metal GPU (Apple Silicon)");
                dev
            }
            Err(e) => {
                warn!("Metal недоступен ({e}), переключаюсь на CPU");
                Device::Cpu
            }
        }
    };

    info!(
        "Скачиваю/проверяю кеш модели: repo={} file={}",
        args.model_id, args.gguf_file
    );
    let api = hf_hub::api::sync::Api::new().context("не удалось инициализировать HF Hub API")?;
    let repo = api.model(args.model_id.clone());
    let gguf_path: PathBuf = repo
        .get(&args.gguf_file)
        .with_context(|| format!("не удалось скачать {} из {}", args.gguf_file, args.model_id))?;

    info!("GGUF файл: {}", gguf_path.display());

    info!("Скачиваю tokenizer.json: repo={}", args.tokenizer_id);
    let tok_repo = api.model(args.tokenizer_id.clone());
    let tokenizer_path = tok_repo
        .get("tokenizer.json")
        .context("не удалось скачать tokenizer.json")?;
    let tokenizer = Tokenizer::from_file(&tokenizer_path)
        .map_err(|e| anyhow!("не удалось загрузить tokenizer: {e}"))?;

    info!("Загружаю веса модели в память (это может занять минуту)...");
    let gguf_bytes = std::fs::read(&gguf_path)
        .with_context(|| format!("не удалось прочитать {}", gguf_path.display()))?;

    // Пробный разбор для диагностики и валидации формата
    let mut probe_cursor = std::io::Cursor::new(gguf_bytes.as_slice());
    let gguf_content = gguf_file::Content::read(&mut probe_cursor)
        .map_err(|e| e.with_path(gguf_path.clone()))
        .context("не удалось разобрать GGUF-файл")?;

    let total_bytes: usize = gguf_content
        .tensor_infos
        .values()
        .map(|t| t.shape.elem_count() * t.ggml_dtype.type_size() / t.ggml_dtype.block_size())
        .sum();
    info!(
        "Тензоров: {}, приблизительный размер весов: {:.2} GB",
        gguf_content.tensor_infos.len(),
        total_bytes as f64 / 1e9
    );

    // Одна инициализация для валидации — результат не сохраняем,
    // свежий ModelWeights будет создаваться на каждый запрос через fresh_model().
    let _ = ModelWeights::from_gguf(gguf_content, &mut probe_cursor, &device)
        .context("не удалось инициализировать ModelWeights из GGUF")?;

    let eos_token_id = tokenizer
        .get_vocab(true)
        .get("<|endoftext|>")
        .copied()
        .unwrap_or(151643);
    let im_end_token_id = tokenizer.get_vocab(true).get("<|im_end|>").copied();

    info!("Модель загружена и готова принимать запросы.");

    Ok(ModelState {
        gguf_bytes: Arc::new(gguf_bytes),
        tokenizer,
        device,
        eos_token_id,
        im_end_token_id,
        context_size: args.context_size,
        default_temperature: args.default_temperature,
        model_label: args.model_id.clone(),
    })
}

// ============================================================================
// Промпт-шаблон Qwen2.5 (ChatML)
// ============================================================================

fn build_prompt(messages: &[ChatMessage]) -> String {
    let mut prompt = String::new();
    let has_system = messages.iter().any(|m| m.role == "system");
    if !has_system {
        prompt.push_str("<|im_start|>system\nYou are a helpful coding assistant.<|im_end|>\n");
    }
    for m in messages {
        prompt.push_str(&format!("<|im_start|>{}\n{}<|im_end|>\n", m.role, m.content));
    }
    prompt.push_str("<|im_start|>assistant\n");
    prompt
}

// ============================================================================
// Генерация
// ============================================================================

struct GenerationParams {
    temperature: f64,
    top_p: Option<f64>,
    max_tokens: usize,
    seed: u64,
    stop: Vec<String>,
}

/// Прогоняет промпт через модель и генерирует токены один за другим.
/// Вызывает `on_token` для каждого нового фрагмента текста.
/// Возвращает (полный_текст, кол-во_сгенерированных_токенов, причина_остановки).
fn generate(
    state: &ModelState,
    prompt: &str,
    params: GenerationParams,
    mut on_token: impl FnMut(&str),
) -> Result<(String, usize, &'static str)> {
    // Создаём свежую модель с чистым KV-cache на каждый запрос
    let mut model = state.fresh_model()?;

    let encoding = state
        .tokenizer
        .encode(prompt, true)
        .map_err(|e| anyhow!("ошибка токенизации: {e}"))?;
    let prompt_tokens = encoding.get_ids().to_vec();

    if prompt_tokens.len() >= state.context_size {
        return Err(anyhow!(
            "промпт ({} токенов) превышает размер контекста ({} токенов)",
            prompt_tokens.len(),
            state.context_size
        ));
    }

    let mut logits_processor = {
        let sampling = if params.temperature <= 0.0 {
            Sampling::ArgMax
        } else if let Some(top_p) = params.top_p {
            Sampling::TopP {
                p: top_p,
                temperature: params.temperature,
            }
        } else {
            Sampling::All {
                temperature: params.temperature,
            }
        };
        LogitsProcessor::from_sampling(params.seed, sampling)
    };

    let mut token_stream = TokenOutputStream::new(state.tokenizer.clone());
    let device = state.device.clone();

    // Прогон промпта целиком (заполняем KV-cache)
    let input = Tensor::new(prompt_tokens.as_slice(), &device)?.unsqueeze(0)?;
    let logits = model.forward(&input, 0)?;
    let logits = logits.squeeze(0)?;
    let logits = if logits.rank() == 2 {
        let (seq_len, _vocab) = logits.dims2()?;
        logits.get(seq_len - 1)?
    } else {
        logits
    };

    let mut next_token = logits_processor.sample(&logits)?;
    let mut generated_count = 0usize;
    let mut full_text = String::new();
    let mut finish_reason: &'static str = "length";

    let max_new = params.max_tokens.max(1);
    let remaining_ctx = state.context_size.saturating_sub(prompt_tokens.len());
    let max_new = max_new.min(remaining_ctx.max(1));

    let mut pos = prompt_tokens.len();

    loop {
        let is_eos = next_token == state.eos_token_id
            || state.im_end_token_id == Some(next_token);

        if is_eos {
            finish_reason = "stop";
            break;
        }

        if let Some(piece) = token_stream.next_token(next_token)? {
            full_text.push_str(&piece);
            on_token(&piece);

            // Проверка пользовательских стоп-последовательностей
            if params
                .stop
                .iter()
                .any(|s| !s.is_empty() && full_text.ends_with(s.as_str()))
            {
                finish_reason = "stop";
                for s in &params.stop {
                    if !s.is_empty() && full_text.ends_with(s.as_str()) {
                        let trimmed_len = full_text.len() - s.len();
                        full_text.truncate(trimmed_len);
                        break;
                    }
                }
                break;
            }
        }

        generated_count += 1;
        if generated_count >= max_new {
            finish_reason = "length";
            break;
        }

        let input = Tensor::new(&[next_token], &device)?.unsqueeze(0)?;
        let logits = model.forward(&input, pos)?;
        let logits = logits.squeeze(0)?;
        let logits = if logits.rank() == 2 {
            let (seq_len, _vocab) = logits.dims2()?;
            logits.get(seq_len - 1)?
        } else {
            logits
        };
        next_token = logits_processor.sample(&logits)?;
        pos += 1;
    }

    let _ = token_stream.decode_all();
    Ok((full_text, generated_count, finish_reason))
}

// ============================================================================
// HTTP handlers
// ============================================================================

fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

async fn health_handler() -> impl IntoResponse {
    Json(serde_json::json!({ "status": "ok" }))
}

async fn models_handler(State(state): State<SharedState>) -> impl IntoResponse {
    let guard = state.lock().unwrap();
    Json(ModelsResponse {
        object: "list",
        data: vec![ModelInfo {
            id: guard.model_label.clone(),
            object: "model",
            owned_by: "ghost-llm-server",
        }],
    })
}

fn error_response(status: StatusCode, message: impl Into<String>) -> axum::response::Response {
    (
        status,
        Json(ErrorResponse {
            error: ErrorBody {
                message: message.into(),
                error_type: "invalid_request_error".to_string(),
            },
        }),
    )
        .into_response()
}

fn rand_seed() -> u64 {
    use rand::RngCore;
    rand::thread_rng().next_u64()
}

/// Не-стримящийся путь: полностью генерируем ответ, затем отдаём JSON.
async fn chat_completions_handler(
    State(state): State<SharedState>,
    Json(req): Json<ChatCompletionRequest>,
) -> axum::response::Response {
    if req.messages.is_empty() {
        return error_response(StatusCode::BAD_REQUEST, "поле 'messages' не должно быть пустым");
    }

    let model_label = req
        .model
        .clone()
        .unwrap_or_else(|| "ghost-coder".to_string());

    if req.stream {
        return stream_chat_completions(state, req, model_label).await;
    }

    let prompt = build_prompt(&req.messages);

    let result = tokio::task::spawn_blocking({
        let state = state.clone();
        move || {
            // Берём guard только чтобы прочитать настройки — generate не держит guard
            let (temperature, default_temp, top_p, max_tokens, seed, stop, prompt_len_tokens) = {
                let guard = state.lock().unwrap();
                let temperature = req.temperature.unwrap_or(guard.default_temperature);
                let top_p = req.top_p;
                let max_tokens = req.max_tokens.unwrap_or(2048);
                let seed = req.seed.unwrap_or_else(rand_seed);
                let stop = req.stop.clone().unwrap_or_default();
                let prompt_len_tokens = guard
                    .tokenizer
                    .encode(prompt.as_str(), true)
                    .map(|e| e.get_ids().len())
                    .unwrap_or(0);
                (temperature, guard.default_temperature, top_p, max_tokens, seed, stop, prompt_len_tokens)
            };
            let _ = default_temp; // подавляем предупреждение

            let params = GenerationParams {
                temperature,
                top_p,
                max_tokens,
                seed,
                stop,
            };

            // generate принимает &ModelState (не &mut) — внутри сам создаёт fresh_model
            let guard = state.lock().unwrap();
            let gen_result = generate(&guard, &prompt, params, |_| {});
            gen_result.map(|(text, n_gen, reason)| (text, prompt_len_tokens, n_gen, reason))
        }
    })
    .await;

    match result {
        Ok(Ok((text, prompt_tokens, completion_tokens, finish_reason))) => {
            let response = ChatCompletionResponse {
                id: format!("chatcmpl-{}", uuid::Uuid::new_v4()),
                object: "chat.completion",
                created: unix_now(),
                model: model_label,
                choices: vec![ChatChoice {
                    index: 0,
                    message: ChatMessageOut {
                        role: "assistant".to_string(),
                        content: text,
                    },
                    finish_reason: finish_reason.to_string(),
                }],
                usage: Usage {
                    prompt_tokens,
                    completion_tokens,
                    total_tokens: prompt_tokens + completion_tokens,
                },
            };
            Json(response).into_response()
        }
        Ok(Err(e)) => {
            warn!("Ошибка генерации: {e:#}");
            error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("ошибка генерации: {e}"),
            )
        }
        Err(e) => {
            warn!("Ошибка task join: {e:#}");
            error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "внутренняя ошибка сервера",
            )
        }
    }
}

/// Стримящийся путь: SSE-чанки в формате OpenAI.
async fn stream_chat_completions(
    state: SharedState,
    req: ChatCompletionRequest,
    model_label: String,
) -> axum::response::Response {
    let prompt = build_prompt(&req.messages);
    let (tx, rx) =
        tokio::sync::mpsc::unbounded_channel::<Result<Event, std::convert::Infallible>>();

    let completion_id = format!("chatcmpl-{}", uuid::Uuid::new_v4());
    let model_for_task = model_label.clone();
    let id_for_task = completion_id.clone();

    tokio::task::spawn_blocking(move || {
        let (temperature, top_p, max_tokens, seed, stop) = {
            let guard = state.lock().unwrap();
            let temperature = req.temperature.unwrap_or(guard.default_temperature);
            (
                temperature,
                req.top_p,
                req.max_tokens.unwrap_or(2048),
                req.seed.unwrap_or_else(rand_seed),
                req.stop.clone().unwrap_or_default(),
            )
        };

        let params = GenerationParams {
            temperature,
            top_p,
            max_tokens,
            seed,
            stop,
        };

        // Первый чанк: роль assistant
        let first_chunk = ChatCompletionChunk {
            id: id_for_task.clone(),
            object: "chat.completion.chunk",
            created: unix_now(),
            model: model_for_task.clone(),
            choices: vec![ChunkChoice {
                index: 0,
                delta: ChunkDelta {
                    role: Some("assistant".to_string()),
                    content: None,
                },
                finish_reason: None,
            }],
        };
        if let Ok(json) = serde_json::to_string(&first_chunk) {
            let _ = tx.send(Ok(Event::default().data(json)));
        }

        let send_piece = |piece: &str| {
            let chunk = ChatCompletionChunk {
                id: id_for_task.clone(),
                object: "chat.completion.chunk",
                created: unix_now(),
                model: model_for_task.clone(),
                choices: vec![ChunkChoice {
                    index: 0,
                    delta: ChunkDelta {
                        role: None,
                        content: Some(piece.to_string()),
                    },
                    finish_reason: None,
                }],
            };
            if let Ok(json) = serde_json::to_string(&chunk) {
                let _ = tx.send(Ok(Event::default().data(json)));
            }
        };

        let guard = state.lock().unwrap();
        let gen_result = generate(&guard, &prompt, params, send_piece);

        let finish_reason = match gen_result {
            Ok((_, _, reason)) => reason,
            Err(e) => {
                warn!("Ошибка генерации (stream): {e:#}");
                "stop"
            }
        };

        let final_chunk = ChatCompletionChunk {
            id: id_for_task.clone(),
            object: "chat.completion.chunk",
            created: unix_now(),
            model: model_for_task.clone(),
            choices: vec![ChunkChoice {
                index: 0,
                delta: ChunkDelta {
                    role: None,
                    content: None,
                },
                finish_reason: Some(finish_reason.to_string()),
            }],
        };
        if let Ok(json) = serde_json::to_string(&final_chunk) {
            let _ = tx.send(Ok(Event::default().data(json)));
        }
        let _ = tx.send(Ok(Event::default().data("[DONE]")));
    });

    let stream: std::pin::Pin<
        Box<dyn Stream<Item = Result<Event, std::convert::Infallible>> + Send>,
    > = Box::pin(tokio_stream::wrappers::UnboundedReceiverStream::new(rx));

    Sse::new(stream)
        .keep_alive(KeepAlive::default())
        .into_response()
}

// ============================================================================
// main
// ============================================================================

use axum::{body::Bytes, http::Request, middleware::{self, Next}, response::Response};
use std::io::Read;

async fn print_request_body(req: Request<axum::body::Body>, next: Next) -> Response {
    let (parts, body) = req.into_parts();
    
    // Считываем тело
    let bytes = axum::body::to_bytes(body, usize::MAX).await.unwrap();
    
    // Логируем тело
    if let Ok(json_str) = String::from_utf8(bytes.to_vec()) {
        tracing::info!("DEBUG REQUEST BODY: {}", json_str);
    }

    // Собираем запрос обратно, чтобы передать дальше
    let req = Request::from_parts(parts, axum::body::Body::from(bytes));
    next.run(req).await
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let args = Args::parse();
    let host = args.host.clone();
    let port = args.port;

    info!("Загружаю модель: {} / {}", args.model_id, args.gguf_file);
    let model_state = tokio::task::spawn_blocking(move || load_model(&args)).await??;

    let shared: SharedState = Arc::new(Mutex::new(model_state));

    let app = Router::new()
        .route("/health", get(health_handler))
        .route("/v1/models", get(models_handler))
        .route("/v1/chat/completions", post(chat_completions_handler))
        .layer(middleware::from_fn(print_request_body))
        .layer(CorsLayer::permissive())
        .layer(TraceLayer::new_for_http())
        .with_state(shared);

    let addr = format!("{host}:{port}");
    info!("Сервер запущен на http://{addr}");
    info!(
        "Совместим с OpenAI API. Укажите кодинговому агенту base_url: http://{addr}/v1"
    );

    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .with_context(|| format!("не удалось забиндить {addr}"))?;
    axum::serve(listener, app).await?;

    Ok(())
}