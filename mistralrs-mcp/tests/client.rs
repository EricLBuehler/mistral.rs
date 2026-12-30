//! Tool callbacks are used after the client that registered them is dropped.
#![cfg(unix)]

use std::{process::Command, time::Duration};

use anyhow::Result;
use mistralrs_mcp::{
    CalledFunction, McpClient, McpClientConfig, McpServerConfig, McpServerSource, ToolCallbackKind,
    ToolCallbackWithTool, ToolCallbacksWithTools,
};
use serde_json::json;

/// A stdio server with one tool, whose description is the process id. It keeps running after its
/// input is closed.
fn server_config() -> McpServerConfig {
    let response = |id: u64, result| json!({"jsonrpc": "2.0", "id": id, "result": result});
    let tool = json!({"name": "lookup", "description": "PID", "inputSchema": {"type": "object"}});
    let answer = json!({"content": [{"type": "text", "text": "found"}]});
    let script = format!(
        "read initialize; echo '{}'; read initialized; read list; echo '{}' | sed s/PID/$$/; read call && echo '{}'; exec sleep 60",
        response(1, json!({})),
        response(2, json!({"tools": [tool]})),
        response(3, answer),
    );
    McpServerConfig {
        id: "test".into(),
        name: "test".into(),
        source: McpServerSource::Process {
            command: "sh".into(),
            args: vec!["-c".into(), script],
            work_dir: None,
            env: None,
        },
        tool_prefix: None,
        ..Default::default()
    }
}

/// Copy the callbacks out of a client that is then dropped, as the engine does.
async fn callbacks_of_dropped_client() -> Result<ToolCallbacksWithTools> {
    let mut client = McpClient::new(McpClientConfig {
        servers: vec![server_config()],
        ..Default::default()
    });
    client.initialize().await?;
    Ok(client.get_tool_callbacks_with_tools().clone())
}

fn call(tool: &ToolCallbackWithTool) -> Result<String> {
    let ToolCallbackKind::Text(callback) = &tool.callback else {
        anyhow::bail!("expected a text callback");
    };
    let function = CalledFunction {
        name: "lookup".into(),
        arguments: "{}".into(),
    };
    callback(&function, &Default::default())
}

#[tokio::test(flavor = "multi_thread")]
async fn callbacks_outlive_the_client() -> Result<()> {
    let callbacks = callbacks_of_dropped_client().await?;
    // Give a closing connection time to stop the server
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(call(&callbacks["lookup"])?, "found");
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn server_is_killed_with_the_last_callback() -> Result<()> {
    let callbacks = callbacks_of_dropped_client().await?;
    let pid = callbacks["lookup"].tool.function.description.clone();
    let pid = pid.expect("the server sends its process id");
    let is_running = || {
        let status = Command::new("kill").args(["-0", &pid]).output()?.status;
        anyhow::Ok(status.success())
    };
    assert!(is_running()?);

    drop(callbacks);
    for _ in 0..100 {
        if !is_running()? {
            return Ok(());
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    anyhow::bail!("server {pid} is still running")
}
