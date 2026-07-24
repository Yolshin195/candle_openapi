// tool_test_client.rs
//
// Тестовый клиент: объявляет два простых инструмента (get_weather, roll_dice),
// шлёт их серверу вместе с сообщением пользователя, слушает SSE-стрим,
// накапливает tool_calls по индексу (как и положено OpenAI-совместимому
// клиенту), реально выполняет вызов локально и отправляет результат обратно
// как сообщение role="tool" — чтобы получить финальный ответ модели.
//
// Зависимости (Cargo.toml):
//   reqwest = { version = "0.13", features = ["json", "stream"] }
//   tokio = { version = "1", features = ["full"] }
//   serde_json = "1"
//   futures-util = "0.3"
//
// Запуск: положите этот файл как src/bin/tool_test_client.rs в отдельном
// тестовом Cargo-проекте (или временно замените main.rs), затем
//   cargo run --bin tool_test_client

use futures_util::StreamExt;
use reqwest::Client;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::{self, Write};

/// Описание инструментов в формате OpenAI `tools`.
fn tool_definitions() -> Value {
    json!([
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Возвращает текущую погоду в указанном городе.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {
                            "type": "string",
                            "description": "Название города, например 'Bangkok'"
                        }
                    },
                    "required": ["city"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "roll_dice",
                "description": "Бросает кость с заданным числом граней и возвращает результат.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "sides": {
                            "type": "integer",
                            "description": "Количество граней кости (например, 6 или 20)"
                        }
                    },
                    "required": ["sides"]
                }
            }
        }
    ])
}

/// Локальное "выполнение" инструмента. В реальном проекте здесь был бы
/// настоящий HTTP-запрос к погодному API и т.п. — для теста достаточно
/// заглушки, важно проверить именно механику вызова.
fn execute_tool(name: &str, arguments_json: &str) -> String {
    let args: Value = serde_json::from_str(arguments_json).unwrap_or(json!({}));
    match name {
        "get_weather" => {
            let city = args.get("city").and_then(|v| v.as_str()).unwrap_or("неизвестный город");
            json!({ "city": city, "temperature_c": 35, "condition": "переменная облачность" })
                .to_string()
        }
        "roll_dice" => {
            let sides = args.get("sides").and_then(|v| v.as_u64()).unwrap_or(6);
            // простая псевдослучайность без внешних крейтов
            let roll = (std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .subsec_nanos() as u64
                % sides)
                + 1;
            json!({ "sides": sides, "result": roll }).to_string()
        }
        other => json!({ "error": format!("неизвестный инструмент: {other}") }).to_string(),
    }
}

/// Накопитель для одного tool_call, собираемого по чанкам дельты.
#[derive(Default, Clone)]
struct ToolCallAcc {
    id: String,
    name: String,
    arguments: String,
}

/// Отправляет messages+tools на сервер, стримит ответ, печатает текст по мере
/// поступления и параллельно накапливает tool_calls (если они есть).
/// Возвращает (собранный_текст_ответа, накопленные_tool_calls).
async fn stream_once(
    client: &Client,
    url: &str,
    messages: &Value,
) -> Result<(String, Vec<ToolCallAcc>), Box<dyn std::error::Error>> {
    let res = client
        .post(url)
        .json(&json!({
            "model": "ghost-coder",
            "messages": messages,
            "tools": tool_definitions(),
            "tool_choice": "auto",
            "stream": true,
            "temperature": 0.2
        }))
        .send()
        .await?;

    if !res.status().is_success() {
        let body = res.text().await?;
        return Err(format!("Ошибка сервера: {body}").into());
    }

    let mut stream = res.bytes_stream();
    let mut content_acc = String::new();
    // индекс -> накопленный tool_call
    let mut calls: BTreeMap<u32, ToolCallAcc> = BTreeMap::new();

    let mut buf = String::new();
    while let Some(item) = stream.next().await {
        let chunk = item?;
        buf.push_str(&String::from_utf8_lossy(&chunk));

        // SSE-события разделены "\n\n" — обрабатываем построчно, храня
        // остаток недочитанного события в буфере на случай разрыва TCP-чанка.
        while let Some(pos) = buf.find("\n\n") {
            let event: String = buf.drain(..pos + 2).collect();
            for line in event.lines() {
                let Some(data) = line.strip_prefix("data: ") else { continue };
                if data == "[DONE]" {
                    continue;
                }
                let Ok(json_val) = serde_json::from_str::<Value>(data) else { continue };
                let delta = &json_val["choices"][0]["delta"];

                if let Some(text) = delta["content"].as_str() {
                    print!("{text}");
                    io::stdout().flush()?;
                    content_acc.push_str(text);
                }

                if let Some(tc_array) = delta["tool_calls"].as_array() {
                    for tc in tc_array {
                        let index = tc["index"].as_u64().unwrap_or(0) as u32;
                        let entry = calls.entry(index).or_default();
                        if let Some(id) = tc["id"].as_str() {
                            entry.id = id.to_string();
                        }
                        if let Some(name) = tc["function"]["name"].as_str() {
                            entry.name.push_str(name);
                        }
                        if let Some(args_piece) = tc["function"]["arguments"].as_str() {
                            entry.arguments.push_str(args_piece);
                        }
                    }
                }
            }
        }
    }

    Ok((content_acc, calls.into_values().collect()))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let client = Client::new();
    let url = "http://127.0.0.1:8080/v1/chat/completions";

    println!("--- Тест tool-calling (стриминг включен) ---");
    println!("Доступные инструменты: get_weather(city), roll_dice(sides)");

    loop {
        print!("\nВы: ");
        io::stdout().flush()?;

        let mut input = String::new();
        io::stdin().read_line(&mut input)?;
        let input = input.trim();

        if input == "exit" || input == "quit" {
            break;
        }
        if input.is_empty() {
            continue;
        }

        let mut messages = json!([{ "role": "user", "content": input }]);

        print!("\nМодель: ");
        io::stdout().flush()?;
        let (_first_text, tool_calls) = stream_once(&client, url, &messages).await?;
        println!();

        if tool_calls.is_empty() {
            // Модель ответила обычным текстом — вызовов инструментов не было.
            continue;
        }

        println!("[обнаружено вызовов инструментов: {}]", tool_calls.len());

        // 1) Добавляем в историю assistant-сообщение с tool_calls (без content).
        let assistant_tool_calls: Vec<Value> = tool_calls
            .iter()
            .map(|c| {
                json!({
                    "id": c.id,
                    "type": "function",
                    "function": { "name": c.name, "arguments": c.arguments }
                })
            })
            .collect();

        messages
            .as_array_mut()
            .unwrap()
            .push(json!({ "role": "assistant", "content": null, "tool_calls": assistant_tool_calls }));

        // 2) Реально выполняем каждый инструмент и добавляем role="tool" ответ.
        for call in &tool_calls {
            println!("  -> вызов {}({})", call.name, call.arguments);
            let result = execute_tool(&call.name, &call.arguments);
            println!("  <- результат: {result}");

            messages.as_array_mut().unwrap().push(json!({
                "role": "tool",
                "tool_call_id": call.id,
                "name": call.name,
                "content": result
            }));
        }

        // 3) Просим модель сформулировать финальный ответ на основе результатов.
        print!("\nМодель (после вызова инструментов): ");
        io::stdout().flush()?;
        let (_final_text, more_calls) = stream_once(&client, url, &messages).await?;
        println!();
        if !more_calls.is_empty() {
            println!("[модель запросила ещё вызовы — цепочка вызовов не реализована в этом тесте]");
        }
    }

    Ok(())
}