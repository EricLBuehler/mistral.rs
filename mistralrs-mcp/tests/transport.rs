//! Transports must return the response to their own request, whatever else the server sends.

use anyhow::Result;
use mistralrs_mcp::transport::{HttpTransport, McpTransport};
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

const NOTIFICATION: &str =
    r#"{"jsonrpc":"2.0","method":"notifications/message","params":{"level":"info","data":"hi"}}"#;
const SERVER_REQUEST: &str = r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#;
const ERROR_WITHOUT_ID: &str =
    r#"{"jsonrpc":"2.0","id":null,"error":{"code":-32700,"message":"Parse error"}}"#;
/// Some servers answer `notifications/initialized` with this.
const NOTIFICATION_ERROR: &str =
    r#"{"jsonrpc":"2.0","id":null,"error":{"code":-32601,"message":"Method not found"}}"#;

fn response(id: u64) -> String {
    json!({"jsonrpc": "2.0", "id": id, "result": {"answer_to": id}}).to_string()
}

#[cfg(unix)]
mod process {
    use super::*;
    use mistralrs_mcp::transport::ProcessTransport;
    use std::time::Duration;

    const TIMEOUT: Duration = Duration::from_secs(10);

    /// Start a server that runs a shell script, with one request per `read`.
    async fn server(script: String) -> Result<ProcessTransport> {
        ProcessTransport::new("sh".into(), vec!["-c".into(), script], None, None).await
    }

    #[tokio::test]
    async fn notifications_and_server_requests_are_skipped() -> Result<()> {
        let transport = server(format!(
            "read r; echo '{NOTIFICATION}'; echo '{SERVER_REQUEST}'; echo '{}'; read r; echo '{}'; read r",
            response(1),
            response(2),
        ))
        .await?;
        for id in 1..=2 {
            let result =
                tokio::time::timeout(TIMEOUT, transport.send_request("tools/call", Value::Null))
                    .await??;
            assert_eq!(result, json!({"answer_to": id}));
        }
        transport.close().await
    }

    #[tokio::test]
    async fn out_of_order_responses_reach_their_requests() -> Result<()> {
        let transport = server(format!(
            "read r; read r; echo '{ERROR_WITHOUT_ID}'; echo '{}'; echo '{}'; read r",
            response(2),
            response(1),
        ))
        .await?;
        let (first, second) = tokio::time::timeout(TIMEOUT, async {
            tokio::join!(
                transport.send_request("tools/call", Value::Null),
                transport.send_request("tools/call", Value::Null)
            )
        })
        .await?;
        assert_eq!(first?, json!({"answer_to": 1}));
        assert_eq!(second?, json!({"answer_to": 2}));
        transport.close().await
    }

    #[tokio::test]
    async fn late_response_does_not_answer_the_next_request() -> Result<()> {
        let transport = server(format!(
            "read r; read r; echo '{}'; echo '{}'; read r",
            response(1),
            response(2),
        ))
        .await?;
        let timed_out = tokio::time::timeout(
            Duration::from_millis(50),
            transport.send_request("tools/call", Value::Null),
        )
        .await;
        assert!(timed_out.is_err());
        let result =
            tokio::time::timeout(TIMEOUT, transport.send_request("tools/call", Value::Null))
                .await??;
        assert_eq!(result, json!({"answer_to": 2}));
        transport.close().await
    }

    #[tokio::test]
    async fn output_that_is_not_json_is_skipped() -> Result<()> {
        // \351 is not valid UTF-8
        let transport = server(format!(
            "read r; echo starting; printf '\\351\\n'; echo '{}'; read r; echo '{}'; read r",
            response(1),
            response(2),
        ))
        .await?;
        for id in 1..=2 {
            let result =
                tokio::time::timeout(TIMEOUT, transport.send_request("tools/call", Value::Null))
                    .await??;
            assert_eq!(result, json!({"answer_to": id}));
        }
        transport.close().await
    }

    #[tokio::test]
    async fn error_without_id_fails_the_only_waiting_request() -> Result<()> {
        let transport =
            server(format!("read r; read r; echo '{ERROR_WITHOUT_ID}'; read r")).await?;
        // A request that timed out does not wait
        let timed_out = tokio::time::timeout(
            Duration::from_millis(50),
            transport.send_request("tools/call", Value::Null),
        )
        .await;
        assert!(timed_out.is_err());
        let result =
            tokio::time::timeout(TIMEOUT, transport.send_request("tools/call", Value::Null))
                .await?;
        assert!(result.unwrap_err().to_string().contains("Parse error"));
        transport.close().await
    }

    #[tokio::test]
    async fn error_that_answers_a_notification_is_skipped() -> Result<()> {
        let transport = server(format!(
            "read r; echo '{NOTIFICATION_ERROR}'; echo '{}'; read r",
            response(1),
        ))
        .await?;
        let result =
            tokio::time::timeout(TIMEOUT, transport.send_request("tools/list", Value::Null))
                .await??;
        assert_eq!(result, json!({"answer_to": 1}));
        transport.close().await
    }

    #[tokio::test]
    async fn server_exit_fails_the_waiting_request() -> Result<()> {
        let transport = server("read r".into()).await?;
        let result =
            tokio::time::timeout(TIMEOUT, transport.send_request("tools/call", Value::Null))
                .await?;
        assert!(result.is_err());
        Ok(())
    }
}

#[tokio::test]
async fn sse_notifications_are_skipped() -> Result<()> {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let url = format!("http://{}", listener.local_addr()?);
    let body = [NOTIFICATION, SERVER_REQUEST, &response(1)]
        .map(|message| format!("event: message\ndata: {message}\n\n"))
        .concat();
    let server = tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await?;
        assert!(stream.read(&mut [0; 4096]).await? > 0);
        let head = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
            body.len()
        );
        stream.write_all((head + &body).as_bytes()).await
    });

    let transport = HttpTransport::new(url, None, None)?;
    let result = transport.send_request("tools/call", Value::Null).await?;
    assert_eq!(result, json!({"answer_to": 1}));
    server.await??;
    Ok(())
}
