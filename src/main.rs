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
//!      OpenAI Chat Completions API, включая **tool / function calling**:
//!         POST /v1/chat/completions   (с поддержкой "stream": true/false,
//!                                      "tools", "tool_choice",
//!                                      сообщений роли "tool" и
//!                                      assistant-сообщений с "tool_calls")
//!         GET  /v1/models
//!         GET  /health
//!      Этот формат понимают практически все кодинговые агенты и
//!      мульти-агентные фреймворки (Continue, OpenAI Agents SDK, AutoGen,
//!      CrewAI, LangGraph и т.п. на базе openai-python SDK) — достаточно
//!      указать им base_url = http://127.0.0.1:8080/v1
//!
//! Tool calling реализован через нативный chat-template Qwen2.5 (Hermes-
//! style function calling): определения функций сериализуются в system-
//! промпт внутри <tools>...</tools>, а модель отвечает блоками
//! <tool_call>{"name": ..., "arguments": {...}}</tool_call>, которые сервер
//! парсит и конвертирует в OpenAI-совместимый формат `tool_calls`
//! (в том числе инкрементально в SSE-стриме).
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
use axum::{http::Request, middleware::{self, Next}, response::Response};
use candle_core::quantized::gguf_file;
use candle_core::{Device, Tensor};
use candle_transformers::generation::{LogitsProcessor, Sampling};
use candle_transformers::models::quantized_qwen2::ModelWeights;
use clap::Parser;
use futures_core::Stream;
use rand::RngExt;
use serde::{Deserialize, Serialize};
use std::sync::Mutex;
use tokenizers::Tokenizer;
use tower_http::cors::CorsLayer;
use tower_http::trace::TraceLayer;
use tracing::{info, warn};
use utoipa::{OpenApi, ToSchema};
use utoipa_swagger_ui::SwaggerUi;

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

/// Универсальный десериализатор для поля "content".
/// Поддерживает: null, строку, массив строк/объектов вида
/// {"type": "text", "text": "..."} (multi-part content, как у OpenAI Vision /
/// Responses API), а также значение по умолчанию, если поле отсутствует
/// (актуально для assistant-сообщений, которые содержат только tool_calls).
fn deserialize_content_opt<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::de::Deserialize as _;
    let opt: Option<serde_json::Value> = Option::deserialize(deserializer)?;
    Ok(match opt {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::String(s)) => Some(s),
        Some(serde_json::Value::Array(arr)) => {
            let mut result = String::new();
            for item in arr {
                if let Some(s) = item.as_str() {
                    result.push_str(s);
                } else if let Some(obj) = item.as_object() {
                    if let Some(text) = obj.get("text").and_then(|v| v.as_str()) {
                        result.push_str(text);
                    } else if let Some(text) = obj.get("content").and_then(|v| v.as_str()) {
                        result.push_str(text);
                    }
                }
            }
            Some(result)
        }
        Some(other) => Some(other.to_string()),
    })
}

#[derive(Debug, Deserialize, Clone, ToSchema)]
struct ChatMessage {
    /// "system" | "user" | "assistant" | "tool"
    role: String,
    #[serde(default, deserialize_with = "deserialize_content_opt")]
    content: Option<String>,
    /// Заполняется, когда это assistant-сообщение из истории диалога,
    /// содержащее один или несколько вызовов инструментов.
    #[serde(default)]
    tool_calls: Option<Vec<ToolCall>>,
    /// Для role = "tool": id вызова, на который отвечает это сообщение.
    /// Принимается для совместимости со схемой OpenAI; сопоставление с
    /// вызовом в промпте делается по порядку сообщений, а не по id.
    #[serde(default)]
    #[allow(dead_code)]
    tool_call_id: Option<String>,
    /// Для role = "tool" / "function" (legacy): имя вызванной функции.
    #[serde(default)]
    #[allow(dead_code)]
    name: Option<String>,
}

// --- Tool / function calling: определения инструментов во входном запросе ---

#[derive(Debug, Deserialize, Clone, ToSchema)]
struct FunctionDef {
    name: String,
    #[serde(default)]
    description: Option<String>,
    /// JSON Schema, описывающая аргументы функции.
    #[serde(default)]
    #[schema(value_type = Object)]
    parameters: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize, Clone, ToSchema)]
struct ToolDef {
    #[serde(rename = "type")]
    #[allow(dead_code)]
    #[schema(example = "function")]
    tool_type: String, // "function"
    function: FunctionDef,
}

#[derive(Debug, Deserialize, Clone, ToSchema)]
struct ToolChoiceFunctionRef {
    name: String,
}

/// tool_choice может быть строкой ("none" | "auto" | "required")
/// либо объектом {"type": "function", "function": {"name": "..."}}
#[derive(Debug, Deserialize, Clone, ToSchema)]
#[serde(untagged)]
enum ToolChoice {
    Mode(String),
    Specific {
        #[serde(rename = "type")]
        #[allow(dead_code)]
        choice_type: String,
        function: ToolChoiceFunctionRef,
    },
}

// --- Tool calls: используются и во входных сообщениях (история), и в ответах ---

#[derive(Debug, Deserialize, Serialize, Clone, ToSchema)]
struct ToolCallFunctionOut {
    name: String,
    /// По спецификации OpenAI это JSON, закодированный как строка.
    arguments: String,
}

#[derive(Debug, Deserialize, Serialize, Clone, ToSchema)]
struct ToolCall {
    id: String,
    #[serde(rename = "type")]
    #[schema(example = "function")]
    call_type: String, // "function"
    function: ToolCallFunctionOut,
}

#[derive(Debug, Deserialize, Clone, ToSchema)]
struct ChatCompletionRequest {
    #[serde(default)]
    #[schema(example = "ghost-coder")]
    model: Option<String>,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    temperature: Option<f64>,
    #[serde(default)]
    top_p: Option<f64>,
    #[serde(default)]
    max_tokens: Option<usize>,
    /// Современный алиас max_tokens из Chat Completions API.
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stop: Option<Vec<String>>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    tools: Option<Vec<ToolDef>>,
    #[serde(default)]
    tool_choice: Option<ToolChoice>,
    #[serde(default)]
    #[allow(dead_code)]
    parallel_tool_calls: Option<bool>,
    // Принимаются, но пока не влияют на генерацию — чтобы клиенты,
    // которые их присылают (агентные SDK), не падали на 400.
    #[serde(default)]
    #[allow(dead_code)]
    #[schema(value_type = Object)]
    response_format: Option<serde_json::Value>,
    #[serde(default)]
    #[allow(dead_code)]
    presence_penalty: Option<f64>,
    #[serde(default)]
    #[allow(dead_code)]
    frequency_penalty: Option<f64>,
    #[serde(default)]
    #[allow(dead_code)]
    n: Option<u32>,
    #[serde(default)]
    #[allow(dead_code)]
    user: Option<String>,
}

impl ChatCompletionRequest {
    fn effective_max_tokens(&self) -> usize {
        self.max_completion_tokens
            .or(self.max_tokens)
            .unwrap_or(2048)
    }

    /// Инструменты активны, если они переданы, непусты и tool_choice != "none".
    fn tools_active(&self) -> bool {
        let has_tools = self.tools.as_ref().map(|t| !t.is_empty()).unwrap_or(false);
        let disabled = matches!(&self.tool_choice, Some(ToolChoice::Mode(m)) if m == "none");
        has_tools && !disabled
    }
}

#[derive(Debug, Serialize, ToSchema)]
struct ChatCompletionResponse {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<ChatChoice>,
    usage: Usage,
    system_fingerprint: String,
}

#[derive(Debug, Serialize, ToSchema)]
struct ChatChoice {
    index: u32,
    message: ChatMessageOut,
    finish_reason: String,
}

/// Отдельная структура для вывода, чтобы не конфликтовать с Deserialize на ChatMessage
#[derive(Debug, Serialize, ToSchema)]
struct ChatMessageOut {
    role: String,
    /// OpenAI всегда включает ключ "content" (строка либо null), даже когда
    /// ответ — это чистый tool_call, поэтому здесь нет skip_serializing_if.
    content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<ToolCall>>,
}

#[derive(Debug, Serialize, ToSchema)]
struct Usage {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
}

#[derive(Debug, Serialize, ToSchema)]
struct ModelsResponse {
    object: &'static str,
    data: Vec<ModelInfo>,
}

#[derive(Debug, Serialize, ToSchema)]
struct ModelInfo {
    id: String,
    object: &'static str,
    owned_by: &'static str,
}

#[derive(Debug, Serialize, ToSchema)]
struct ErrorResponse {
    error: ErrorBody,
}

#[derive(Debug, Serialize, ToSchema)]
struct ErrorBody {
    message: String,
    #[serde(rename = "type")]
    error_type: String,
}

// Чанк для стримингового ответа (формат text/event-stream, как у OpenAI)
#[derive(Debug, Serialize, ToSchema)]
struct ChatCompletionChunk {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<ChunkChoice>,
}

#[derive(Debug, Serialize, ToSchema)]
struct ChunkChoice {
    index: u32,
    delta: ChunkDelta,
    finish_reason: Option<String>,
}

#[derive(Debug, Serialize, Default, ToSchema)]
struct ChunkDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<ToolCallDelta>>,
}

/// Дельта вызова инструмента в стриме. Индекс позволяет клиенту собрать
/// несколько параллельных tool_calls, даже если аргументы каждого из них
/// отправлены одним куском (что допустимо спецификацией — клиенты обязаны
/// накапливать по индексу, а не полагаться на посимвольный стриминг).
#[derive(Debug, Serialize, ToSchema)]
struct ToolCallDelta {
    index: u32,
    id: String,
    #[serde(rename = "type")]
    call_type: String,
    function: ToolCallFunctionOut,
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
    
    // Инициализируем синхронный клиент hf-hub 1.0.0
    let client = hf_hub::HFClientSync::new().context("не удалось инициализировать HF Hub API")?;

    // Разделяем model_id на owner и name (например, "openai-community/gpt2" -> owner, name)
    let model_parts: Vec<&str> = args.model_id.splitn(2, '/').collect();
    let (model_owner, model_name) = if model_parts.len() == 2 {
        (model_parts[0], model_parts[1])
    } else {
        ("", model_parts[0])
    };

    let repo = client.model(model_owner, model_name);
    
    // В hf-hub 1.0 метод скачивания файла называется download_file()
    let gguf_path: PathBuf = repo
        .download_file()
        .filename(&args.gguf_file)
        .send()
        .with_context(|| format!("не удалось скачать {} из {}", args.gguf_file, args.model_id))?;

    info!("GGUF файл: {}", gguf_path.display());

    info!("Скачиваю tokenizer.json: repo={}", args.tokenizer_id);
    
    // Разделяем tokenizer_id аналогичным образом
    let tok_parts: Vec<&str> = args.tokenizer_id.splitn(2, '/').collect();
    let (tok_owner, tok_name) = if tok_parts.len() == 2 {
        (tok_parts[0], tok_parts[1])
    } else {
        ("", tok_parts[0])
    };

    let tok_repo = client.model(tok_owner, tok_name);
    let tokenizer_path = tok_repo
        .download_file()
        .filename("tokenizer.json")
        .send()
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
// Промпт-шаблон Qwen2.5 (ChatML) + tool calling (Hermes-style)
// ============================================================================

/// Сериализует список инструментов в блок <tools>...</tools>, который Qwen2.5
/// ожидает видеть в system-сообщении (повторяет официальный jinja chat
/// template модели для function calling).
fn build_tools_block(tools: &[ToolDef]) -> String {
    let mut s = String::new();
    s.push_str(
        "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    for t in tools {
        let value = serde_json::json!({
            "type": "function",
            "function": {
                "name": t.function.name,
                "description": t.function.description.clone().unwrap_or_default(),
                "parameters": t.function.parameters.clone().unwrap_or_else(
                    || serde_json::json!({"type": "object", "properties": {}})
                ),
            }
        });
        s.push_str(&value.to_string());
        s.push('\n');
    }
    s.push_str(
        "</tools>\n\nFor each function call, return a json object with function name and \
         arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n\
         {\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>",
    );
    s
}

/// Дополнительная инструкция, если tool_choice форсирует конкретный вызов
/// или требует хотя бы одного вызова инструмента.
fn tool_choice_instruction(tool_choice: Option<&ToolChoice>) -> Option<String> {
    match tool_choice {
        Some(ToolChoice::Mode(m)) if m == "required" => Some(
            "\n\nYou must call at least one of the available functions to answer the user's request."
                .to_string(),
        ),
        Some(ToolChoice::Specific { function, .. }) => Some(format!(
            "\n\nYou must call the function \"{}\" to answer this request.",
            function.name
        )),
        _ => None,
    }
}

fn build_prompt(
    messages: &[ChatMessage],
    tools: Option<&[ToolDef]>,
    tool_choice: Option<&ToolChoice>,
) -> String {
    let tool_choice_disabled = matches!(tool_choice, Some(ToolChoice::Mode(m)) if m == "none");
    let active_tools = tools.filter(|t| !t.is_empty() && !tool_choice_disabled);
    let choice_hint = tool_choice_instruction(tool_choice);

    let mut prompt = String::new();
    let has_system = messages.iter().any(|m| m.role == "system");

    if !has_system {
        let mut sys = String::from("You are a helpful coding assistant.");
        if let Some(tools) = active_tools {
            sys.push_str(&build_tools_block(tools));
        }
        if let Some(extra) = &choice_hint {
            sys.push_str(extra);
        }
        prompt.push_str(&format!("<|im_start|>system\n{sys}<|im_end|>\n"));
    }

    for m in messages {
        match m.role.as_str() {
            "system" => {
                let mut content = m.content.clone().unwrap_or_default();
                if let Some(tools) = active_tools {
                    content.push_str(&build_tools_block(tools));
                }
                if let Some(extra) = &choice_hint {
                    content.push_str(extra);
                }
                prompt.push_str(&format!("<|im_start|>system\n{content}<|im_end|>\n"));
            }
            "tool" | "function" => {
                // Результат выполнения инструмента. Qwen ожидает его как
                // сообщение пользователя, обёрнутое в <tool_response>.
                let content = m.content.clone().unwrap_or_default();
                prompt.push_str(&format!(
                    "<|im_start|>user\n<tool_response>\n{content}\n</tool_response><|im_end|>\n"
                ));
            }
            "assistant" => {
                if let Some(calls) = &m.tool_calls {
                    let mut body = String::new();
                    if let Some(text) = &m.content {
                        if !text.trim().is_empty() {
                            body.push_str(text.trim());
                            body.push('\n');
                        }
                    }
                    for call in calls {
                        let args_val: serde_json::Value =
                            serde_json::from_str(&call.function.arguments).unwrap_or_else(|_| {
                                serde_json::Value::String(call.function.arguments.clone())
                            });
                        let obj = serde_json::json!({
                            "name": call.function.name,
                            "arguments": args_val,
                        });
                        body.push_str("<tool_call>\n");
                        body.push_str(&obj.to_string());
                        body.push_str("\n</tool_call>\n");
                    }
                    prompt.push_str(&format!(
                        "<|im_start|>assistant\n{}<|im_end|>\n",
                        body.trim_end()
                    ));
                } else {
                    let content = m.content.clone().unwrap_or_default();
                    prompt.push_str(&format!("<|im_start|>assistant\n{content}<|im_end|>\n"));
                }
            }
            role => {
                let content = m.content.clone().unwrap_or_default();
                prompt.push_str(&format!("<|im_start|>{role}\n{content}<|im_end|>\n"));
            }
        }
    }
    prompt.push_str("<|im_start|>assistant\n");
    prompt
}

// ============================================================================
// Парсинг <tool_call> блоков из вывода модели
// ============================================================================

/// Разбирает сырой текст, сгенерированный моделью, на обычный текстовый
/// контент и список распознанных вызовов инструментов. Поддерживает
/// несколько последовательных <tool_call> блоков (parallel tool calls).
fn extract_tool_calls(text: &str) -> (Option<String>, Vec<ToolCall>) {
    const OPEN: &str = "<tool_call>";
    const CLOSE: &str = "</tool_call>";

    if !text.contains(OPEN) {
        let trimmed = text.trim();
        return (
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            },
            Vec::new(),
        );
    }

    let mut calls = Vec::new();
    let mut leftover_text = String::new();
    let mut rest = text;

    loop {
        match rest.find(OPEN) {
            Some(start) => {
                leftover_text.push_str(&rest[..start]);
                let after_open = &rest[start + OPEN.len()..];
                match after_open.find(CLOSE) {
                    Some(end) => {
                        let body = after_open[..end].trim();
                        if let Ok(val) = serde_json::from_str::<serde_json::Value>(body) {
                            let name = val
                                .get("name")
                                .and_then(|v| v.as_str())
                                .unwrap_or_default()
                                .to_string();
                            let args = val.get("arguments").cloned().unwrap_or(serde_json::json!({}));
                            let arguments = args.to_string();
                            calls.push(ToolCall {
                                id: format!("call_{}", uuid::Uuid::new_v4().simple()),
                                call_type: "function".to_string(),
                                function: ToolCallFunctionOut { name, arguments },
                            });
                        } else {
                            warn!("не удалось распарсить тело tool_call как JSON: {body}");
                        }
                        rest = &after_open[end + CLOSE.len()..];
                    }
                    None => {
                        // Незакрытый тег (модель оборвалась на генерации) —
                        // остаток считаем обычным текстом и завершаем разбор.
                        leftover_text.push_str(OPEN);
                        leftover_text.push_str(after_open);
                        break;
                    }
                }
            }
            None => {
                leftover_text.push_str(rest);
                break;
            }
        }
        if rest.is_empty() {
            break;
        }
    }

    let trimmed = leftover_text.trim();
    let content = if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    };
    (content, calls)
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
    let finish_reason: &'static str;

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

/// Проверка состояния сервера.
#[utoipa::path(
    get,
    path = "/health",
    tag = "health",
    responses(
        (status = 200, description = "Сервер жив и модель загружена", body = serde_json::Value)
    )
)]
async fn health_handler() -> impl IntoResponse {
    Json(serde_json::json!({ "status": "ok" }))
}

/// Список доступных моделей (OpenAI-совместимый `GET /v1/models`).
#[utoipa::path(
    get,
    path = "/v1/models",
    tag = "models",
    responses(
        (status = 200, description = "Список моделей, обслуживаемых этим сервером", body = ModelsResponse)
    )
)]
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
    rand::rng().random()
}

/// OpenAI-совместимый Chat Completions endpoint, включая tool/function calling.
///
/// Если `"stream": true`, вместо `ChatCompletionResponse` сервер отдаёт
/// `text/event-stream` из объектов `ChatCompletionChunk`, завершающийся
/// событием `data: [DONE]` — так же, как в оригинальном OpenAI API.
#[utoipa::path(
    post,
    path = "/v1/chat/completions",
    tag = "chat",
    request_body = ChatCompletionRequest,
    responses(
        (status = 200, description = "Успешная генерация (JSON при stream=false, SSE-поток ChatCompletionChunk при stream=true)", body = ChatCompletionResponse),
        (status = 400, description = "Некорректный запрос", body = ErrorResponse),
        (status = 500, description = "Ошибка генерации / внутренняя ошибка сервера", body = ErrorResponse)
    )
)]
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

    let tools_active = req.tools_active();
    let prompt = build_prompt(&req.messages, req.tools.as_deref(), req.tool_choice.as_ref());
    {
        let (shown, truncated) = truncate_for_log(&prompt, 4096);
        tracing::debug!(
            "PROMPT -> MODEL{}:\n{shown}",
            if truncated { " (обрезано)" } else { "" }
        );
    }
    let max_tokens = req.effective_max_tokens();

    let result = tokio::task::spawn_blocking({
        let state = state.clone();
        move || {
            // Берём guard только чтобы прочитать настройки — generate не держит guard
            let (temperature, top_p, seed, stop, prompt_len_tokens) = {
                let guard = state.lock().unwrap();
                let temperature = req.temperature.unwrap_or(guard.default_temperature);
                let top_p = req.top_p;
                let seed = req.seed.unwrap_or_else(rand_seed);
                let stop = req.stop.clone().unwrap_or_default();
                let prompt_len_tokens = guard
                    .tokenizer
                    .encode(prompt.as_str(), true)
                    .map(|e| e.get_ids().len())
                    .unwrap_or(0);
                (temperature, top_p, seed, stop, prompt_len_tokens)
            };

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
        Ok(Ok((text, prompt_tokens, completion_tokens, reason))) => {
            {
                let (shown, truncated) = truncate_for_log(&text, 4096);
                tracing::debug!(
                    "MODEL RAW OUTPUT (finish={reason}){}:\n{shown}",
                    if truncated { " (обрезано)" } else { "" }
                );
            }
            let (content, tool_calls) = if tools_active {
                extract_tool_calls(&text)
            } else {
                let trimmed = text.trim();
                (
                    if trimmed.is_empty() { None } else { Some(trimmed.to_string()) },
                    Vec::new(),
                )
            };

            let (finish_reason, tool_calls_opt) = if !tool_calls.is_empty() {
                ("tool_calls".to_string(), Some(tool_calls))
            } else {
                (reason.to_string(), None)
            };

            let response = ChatCompletionResponse {
                id: format!("chatcmpl-{}", uuid::Uuid::new_v4()),
                object: "chat.completion",
                created: unix_now(),
                model: model_label,
                choices: vec![ChatChoice {
                    index: 0,
                    message: ChatMessageOut {
                        role: "assistant".to_string(),
                        content,
                        tool_calls: tool_calls_opt,
                    },
                    finish_reason,
                }],
                usage: Usage {
                    prompt_tokens,
                    completion_tokens,
                    total_tokens: prompt_tokens + completion_tokens,
                },
                system_fingerprint: "ghost-llm-server".to_string(),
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

/// Стримящийся путь: SSE-чанки в формате OpenAI, с инкрементальной
/// поддержкой tool_calls. Текст стримится по частям как обычно; как только
/// в потоке появляется открывающий тег <tool_call>, дальнейшая генерация
/// буферизуется и по завершении конвертируется в один или несколько
/// tool_calls-дельт (стандартная практика: клиенты обязаны накапливать
/// tool_calls по полю index, а не полагаться на посимвольный стриминг
/// аргументов).
async fn stream_chat_completions(
    state: SharedState,
    req: ChatCompletionRequest,
    model_label: String,
) -> axum::response::Response {
    let tools_active = req.tools_active();
    let prompt = build_prompt(&req.messages, req.tools.as_deref(), req.tool_choice.as_ref());
    {
        let (shown, truncated) = truncate_for_log(&prompt, 4096);
        tracing::debug!(
            "PROMPT -> MODEL (stream){}:\n{shown}",
            if truncated { " (обрезано)" } else { "" }
        );
    }
    let max_tokens = req.effective_max_tokens();
    let (tx, rx) =
        tokio::sync::mpsc::unbounded_channel::<Result<Event, std::convert::Infallible>>();

    let completion_id = format!("chatcmpl-{}", uuid::Uuid::new_v4());
    let model_for_task = model_label.clone();
    let id_for_task = completion_id.clone();

    tokio::task::spawn_blocking(move || {
        let (temperature, top_p, seed, stop) = {
            let guard = state.lock().unwrap();
            let temperature = req.temperature.unwrap_or(guard.default_temperature);
            (
                temperature,
                req.top_p,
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
                    ..Default::default()
                },
                finish_reason: None,
            }],
        };
        if let Ok(json) = serde_json::to_string(&first_chunk) {
            let _ = tx.send(Ok(Event::default().data(json)));
        }

        let send_content_delta = |piece: &str| {
            if piece.is_empty() {
                return;
            }
            let chunk = ChatCompletionChunk {
                id: id_for_task.clone(),
                object: "chat.completion.chunk",
                created: unix_now(),
                model: model_for_task.clone(),
                choices: vec![ChunkChoice {
                    index: 0,
                    delta: ChunkDelta {
                        content: Some(piece.to_string()),
                        ..Default::default()
                    },
                    finish_reason: None,
                }],
            };
            if let Ok(json) = serde_json::to_string(&chunk) {
                let _ = tx.send(Ok(Event::default().data(json)));
            }
        };

        // Буфер для обнаружения тега <tool_call>, который может прийти
        // разбитым на несколько токенов.
        let mut pending = String::new();
        let mut in_tool_calls = false;
        const OPEN_TAG: &str = "<tool_call>";

        let send_piece = |piece: &str| {
            if !tools_active {
                send_content_delta(piece);
                return;
            }
            if in_tool_calls {
                // Уже переключились в режим накопления tool_call — весь
                // дальнейший вывод разбирается из full_text по завершении.
                return;
            }
            pending.push_str(piece);
            if let Some(idx) = pending.find(OPEN_TAG) {
                if idx > 0 {
                    let head: String = pending.drain(..idx).collect();
                    send_content_delta(&head);
                }
                in_tool_calls = true;
                pending.clear();
                return;
            }
            // Держим в буфере ровно столько символов, сколько нужно, чтобы
            // не проглотить начало тега, разбитое на границе токенов.
            let keep = OPEN_TAG.len() - 1;
            if pending.len() > keep {
                let mut cut = pending.len() - keep;
                while cut > 0 && !pending.is_char_boundary(cut) {
                    cut -= 1;
                }
                let flush: String = pending.drain(..cut).collect();
                send_content_delta(&flush);
            }
        };

        let guard = state.lock().unwrap();
        let gen_result = generate(&guard, &prompt, params, send_piece);
        drop(guard);

        if let Ok((full_text, _, reason)) = &gen_result {
            let (shown, truncated) = truncate_for_log(full_text, 4096);
            tracing::debug!(
                "MODEL RAW OUTPUT (stream, finish={reason}){}:\n{shown}",
                if truncated { " (обрезано)" } else { "" }
            );
        }

        // Если тег tool_call так и не появился — досылаем то, что держали в буфере.
        if !in_tool_calls && !pending.is_empty() {
            send_content_delta(&pending);
        }

        let (finish_reason, tool_calls) = match &gen_result {
            Ok((full_text, _, reason)) => {
                if tools_active {
                    let (_, calls) = extract_tool_calls(full_text);
                    if !calls.is_empty() {
                        ("tool_calls", calls)
                    } else {
                        (*reason, Vec::new())
                    }
                } else {
                    (*reason, Vec::new())
                }
            }
            Err(e) => {
                warn!("Ошибка генерации (stream): {e:#}");
                ("stop", Vec::new())
            }
        };

        if !tool_calls.is_empty() {
            let deltas: Vec<ToolCallDelta> = tool_calls
                .into_iter()
                .enumerate()
                .map(|(i, call)| ToolCallDelta {
                    index: i as u32,
                    id: call.id,
                    call_type: call.call_type,
                    function: call.function,
                })
                .collect();
            let chunk = ChatCompletionChunk {
                id: id_for_task.clone(),
                object: "chat.completion.chunk",
                created: unix_now(),
                model: model_for_task.clone(),
                choices: vec![ChunkChoice {
                    index: 0,
                    delta: ChunkDelta {
                        tool_calls: Some(deltas),
                        ..Default::default()
                    },
                    finish_reason: None,
                }],
            };
            if let Ok(json) = serde_json::to_string(&chunk) {
                let _ = tx.send(Ok(Event::default().data(json)));
            }
        }

        let final_chunk = ChatCompletionChunk {
            id: id_for_task.clone(),
            object: "chat.completion.chunk",
            created: unix_now(),
            model: model_for_task.clone(),
            choices: vec![ChunkChoice {
                index: 0,
                delta: ChunkDelta::default(),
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
// OpenAPI документация
// ============================================================================

/// Корневой узел OpenAPI-спецификации. Собирается автоматически из
/// `#[utoipa::path(...)]`-аннотаций на хендлерах и `#[derive(ToSchema)]`
/// на структурах запроса/ответа. Раздаётся по `/api-docs/openapi.json`,
/// а Swagger UI — по `/docs`.
#[derive(OpenApi)]
#[openapi(
    info(
        title = "ghost-llm-server",
        version = "0.1.0",
        description = "Локальный OpenAI-совместимый LLM-сервер на Candle (Qwen2.5-Coder) \
            с поддержкой tool/function calling — для кодинговых агентов и \
            мульти-агентных систем (AutoGen, CrewAI, LangGraph и т.п.)."
    ),
    paths(health_handler, models_handler, chat_completions_handler),
    components(schemas(
        ChatCompletionRequest,
        ChatMessage,
        FunctionDef,
        ToolDef,
        ToolChoice,
        ToolChoiceFunctionRef,
        ToolCall,
        ToolCallFunctionOut,
        ChatCompletionResponse,
        ChatChoice,
        ChatMessageOut,
        Usage,
        ModelsResponse,
        ModelInfo,
        ErrorResponse,
        ErrorBody,
        ChatCompletionChunk,
        ChunkChoice,
        ChunkDelta,
        ToolCallDelta
    )),
    tags(
        (name = "chat", description = "OpenAI-совместимый Chat Completions API, включая tool calling"),
        (name = "models", description = "Список моделей, обслуживаемых сервером"),
        (name = "health", description = "Проверка состояния сервера")
    )
)]
struct ApiDoc;

// ============================================================================
// middleware: print_request_and_response
// ============================================================================
async fn print_request_and_response(req: Request<axum::body::Body>, next: Next) -> Response {
    // Если debug-уровень трейсинга выключен — вообще не трогаем тела запроса
    // и ответа, просто прокидываем запрос дальше без лишней работы.
    if !tracing::enabled!(tracing::Level::DEBUG) {
        return next.run(req).await;
    }

    const MAX_LOG_BODY: usize = 4096;

    let method = req.method().clone();
    let uri = req.uri().clone();

    // --- 1. ЛОГИРОВАНИЕ ЗАПРОСА ---
    let (parts, body) = req.into_parts();
    let req_bytes = axum::body::to_bytes(body, usize::MAX).await.unwrap_or_default();
    log_body("REQUEST", &method.to_string(), &uri.to_string(), &req_bytes, MAX_LOG_BODY);

    let req = Request::from_parts(parts, axum::body::Body::from(req_bytes));
    let res = next.run(req).await;

    // --- 2. ЛОГИРОВАНИЕ ОТВЕТА ---
    // Стриминговые ответы (SSE) НЕ буферизуем — иначе клиент перестанет
    // получать чанки в реальном времени. Просто помечаем в логе, что это
    // стрим, и отдаём тело как есть, без чтения в память.
    let is_stream = res
        .headers()
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(|ct| ct.starts_with("text/event-stream"))
        .unwrap_or(false);

    if is_stream {
        tracing::debug!(
            "RESPONSE [{} {}] -> {} (text/event-stream, тело не логируется построчно чтобы не ломать стриминг)",
            method,
            uri,
            res.status()
        );
        return res;
    }

    let status = res.status();
    let (parts, body) = res.into_parts();
    let res_bytes = axum::body::to_bytes(body, usize::MAX).await.unwrap_or_default();
    log_body(
        &format!("RESPONSE [{status}]"),
        &method.to_string(),
        &uri.to_string(),
        &res_bytes,
        MAX_LOG_BODY,
    );

    Response::from_parts(parts, axum::body::Body::from(res_bytes))
}

/// Безопасно обрезает строку до max_len байт, не разрывая UTF-8 символ на
/// границе, и сообщает, была ли строка обрезана. Используется везде, где в
/// логи попадает текст произвольной длины (тела HTTP-сообщений, промпт,
/// сырой вывод модели).
fn truncate_for_log(text: &str, max_len: usize) -> (&str, bool) {
    if text.len() <= max_len {
        return (text, false);
    }
    let mut cut = max_len;
    while cut > 0 && !text.is_char_boundary(cut) {
        cut -= 1;
    }
    (&text[..cut], true)
}

/// Общий хелпер: красиво печатает JSON-тело (с отступами), режет слишком
/// длинные тела и не падает на не-UTF8/не-JSON содержимом.
fn log_body(label: &str, method: &str, uri: &str, bytes: &axum::body::Bytes, max_len: usize) {
    if bytes.is_empty() {
        tracing::debug!("{label} [{method} {uri}]: <пусто>");
        return;
    }

    let Ok(text) = std::str::from_utf8(bytes) else {
        tracing::debug!("{label} [{method} {uri}]: <бинарные данные, {} байт>", bytes.len());
        return;
    };

    let pretty = serde_json::from_str::<serde_json::Value>(text)
        .ok()
        .and_then(|v| serde_json::to_string_pretty(&v).ok())
        .unwrap_or_else(|| text.to_string());

    let (shown, truncated) = truncate_for_log(&pretty, max_len);
    if truncated {
        tracing::debug!(
            "{label} [{method} {uri}] (обрезано, {} из {} байт):\n{shown}...",
            shown.len(),
            pretty.len()
        );
    } else {
        tracing::debug!("{label} [{method} {uri}]:\n{shown}");
    }
}

// ============================================================================
// main
// ============================================================================
#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("debug")),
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
        .merge(SwaggerUi::new("/docs").url("/api-docs/openapi.json", ApiDoc::openapi()))
        .layer(middleware::from_fn(print_request_and_response))
        .layer(CorsLayer::permissive())
        .layer(TraceLayer::new_for_http())
        .with_state(shared);

    let addr = format!("{host}:{port}");
    info!("Сервер запущен на http://{addr}");
    info!(
        "Совместим с OpenAI Chat Completions API (включая tool calling). Укажите кодинговому агенту base_url: http://{addr}/v1"
    );
    info!("Swagger UI: http://{addr}/docs  |  OpenAPI JSON: http://{addr}/api-docs/openapi.json");

    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .with_context(|| format!("не удалось забиндить {addr}"))?;
    axum::serve(listener, app).await?;

    Ok(())
}