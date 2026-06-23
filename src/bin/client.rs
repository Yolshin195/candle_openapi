use reqwest::Client;
use serde_json::json;
use std::io::{self, Write};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let client = Client::new();
    let url = "http://127.0.0.1:8080/v1/chat/completions";

    println!("--- Тест LLM клиента (введите 'exit' для выхода) ---");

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

        println!("Запрос отправлен, ожидаю ответа...");

        let res = client.post(url)
            .json(&json!({
                "model": "ghost-coder",
                "messages": [
                    {"role": "user", "content": input}
                ],
                "stream": false,
                "temperature": 0.7
            }))
            .send()
            .await?;

        if res.status().is_success() {
            let body: serde_json::Value = res.json().await?;
            // Извлекаем контент из структуры OpenAI ответа
            let content = body["choices"][0]["message"]["content"]
                .as_str()
                .unwrap_or("Ошибка: пустой ответ");
            
            println!("\nМодель: {}", content);
        } else {
            let error_text = res.text().await?;
            println!("\nОшибка сервера: {}", error_text);
        }
    }

    Ok(())
}