use reqwest::Client;
use serde_json::json;
use std::io::{self, Write};
use futures_util::StreamExt; // Для использования .next() на потоке

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let client = Client::new();
    let url = "http://127.0.0.1:8080/v1/chat/completions";

    println!("--- Тест LLM клиента (стриминг включен) ---");

    loop {
        print!("\nВы: ");
        io::stdout().flush()?;

        let mut input = String::new();
        io::stdin().read_line(&mut input)?;
        let input = input.trim();

        if input == "exit" || input == "quit" { break; }
        if input.is_empty() { continue; }

        let res = client.post(url)
            .json(&json!({
                "model": "ghost-coder",
                "messages": [{"role": "user", "content": input}],
                "stream": true, // Включаем стриминг
                "temperature": 0.7
            }))
            .send()
            .await?;

        if res.status().is_success() {
            println!("\nМодель: ");
            let mut stream = res.bytes_stream();
            
            // Читаем поток чанк за чанком
            while let Some(item) = stream.next().await {
                let chunk = item?;
                let text = String::from_utf8_lossy(&chunk);
                
                // SSE формат выглядит как "data: {json_chunk}\n\n"
                for line in text.lines() {
                    if let Some(data) = line.strip_prefix("data: ") {
                        if data == "[DONE]" { break; }
                        
                        // Парсим JSON каждого чанка
                        if let Ok(json) = serde_json::from_str::<serde_json::Value>(data) {
                            if let Some(content) = json["choices"][0]["delta"]["content"].as_str() {
                                print!("{}", content);
                                io::stdout().flush()?;
                            }
                        }
                    }
                }
            }
            println!(); // Перенос строки после завершения ответа
        } else {
            println!("\nОшибка сервера: {}", res.text().await?);
        }
    }
    Ok(())
}