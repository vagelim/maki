use std::{collections::HashMap, process::Stdio, sync::Arc, time::Duration};

use color_eyre::{
    Result,
    eyre::{Context, bail, eyre},
};
use maki_agent::{
    AgentEvent, CancelToken, DoneReason, EventSender, History, RunTotals, ToolDoneEvent,
    ToolOutput, ToolStartEvent, TurnCompleteEvent,
    permissions::{PermissionAnswer, TaggedAnswer},
    session::Resumed,
};
use maki_providers::{ContentBlock, Message, Role, TokenUsage};
use serde_json::{Value, json};
use tokio::{
    io::{AsyncBufReadExt, AsyncRead, AsyncWriteExt, BufReader},
    process::{Child, ChildStdin, Command},
    sync::mpsc::{UnboundedReceiver, unbounded_channel},
    time::timeout,
};
use tokio_util::task::AbortOnDropHandle;

use super::{agent_loop::LoopEnds, shared_queue::QueueRun};

const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(30);
const CANCEL_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_LINE_BYTES: usize = 8 * 1024 * 1024;

struct Client {
    child: Child,
    stdin: ChildStdin,
    incoming: UnboundedReceiver<Result<Value>>,
    _reader: AbortOnDropHandle<()>,
    _stderr: AbortOnDropHandle<()>,
    next_id: u64,
}

async fn read_messages(
    reader: impl AsyncRead + Unpin,
    tx: tokio::sync::mpsc::UnboundedSender<Result<Value>>,
) {
    let mut reader = BufReader::new(reader);
    loop {
        let mut bytes = Vec::new();
        let result = async {
            loop {
                let available = reader.fill_buf().await?;
                if available.is_empty() {
                    bail!("ACP agent closed stdout");
                }
                let count = available
                    .iter()
                    .position(|byte| *byte == b'\n')
                    .map_or(available.len(), |n| n + 1);
                if bytes.len() + count > MAX_LINE_BYTES {
                    bail!("ACP message exceeds size limit");
                }
                bytes.extend_from_slice(&available[..count]);
                reader.consume(count);
                if bytes.last() == Some(&b'\n') {
                    break;
                }
            }
            serde_json::from_slice(&bytes).map_err(|_| eyre!("ACP agent sent invalid JSON"))
        }
        .await;
        let failed = result.is_err();
        if tx.send(result).is_err() || failed {
            break;
        }
    }
}

impl Client {
    fn spawn() -> Result<Self> {
        let mut command = Command::new("agy");
        command.arg("acp");
        Self::spawn_command(command)
    }

    fn spawn_command(mut command: Command) -> Result<Self> {
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .context("start agy acp; install and authenticate the official agy CLI first")?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| eyre!("ACP stdin unavailable"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| eyre!("ACP stdout unavailable"))?;
        let mut stderr = child
            .stderr
            .take()
            .ok_or_else(|| eyre!("ACP stderr unavailable"))?;
        let (tx, incoming) = unbounded_channel();
        Ok(Self {
            child,
            stdin,
            incoming,
            _reader: AbortOnDropHandle::new(tokio::spawn(read_messages(stdout, tx))),
            _stderr: AbortOnDropHandle::new(tokio::spawn(async move {
                let _ = tokio::io::copy(&mut stderr, &mut tokio::io::sink()).await;
            })),
            next_id: 0,
        })
    }

    async fn send(&mut self, value: Value) -> Result<()> {
        let mut bytes = serde_json::to_vec(&value)?;
        bytes.push(b'\n');
        self.stdin
            .write_all(&bytes)
            .await
            .context("write ACP message")?;
        self.stdin.flush().await?;
        Ok(())
    }

    async fn request(&mut self, method: &str, params: Value) -> Result<u64> {
        self.next_id += 1;
        let id = self.next_id;
        self.send(json!({"jsonrpc":"2.0", "id":id, "method":method, "params":params}))
            .await?;
        Ok(id)
    }

    async fn next(&mut self) -> Result<Value> {
        self.incoming
            .recv()
            .await
            .ok_or_else(|| eyre!("ACP reader stopped"))?
    }

    async fn handshake(&mut self) -> Result<String> {
        let id = self
            .request(
                "initialize",
                json!({
                    "protocolVersion":1,
                    "clientCapabilities":{},
                    "clientInfo":{"name":"maki", "version":env!("CARGO_PKG_VERSION")}
                }),
            )
            .await?;
        let initialized = self.response(id).await?;
        if initialized["protocolVersion"] != 1 {
            bail!("ACP agent selected an unsupported protocol version");
        }
        let cwd = std::env::current_dir()?.to_string_lossy().into_owned();
        let id = self
            .request("session/new", json!({"cwd":cwd,"mcpServers":[]}))
            .await?;
        let session = self.response(id).await?;
        session["sessionId"].as_str().map(str::to_owned)
            .ok_or_else(|| eyre!("ACP session/new did not return a session ID; authenticate with the official agy CLI"))
    }

    async fn response(&mut self, id: u64) -> Result<Value> {
        loop {
            let value = self.next().await?;
            if value.get("method").is_some() {
                self.reject_request(&value).await?;
            } else if value["id"] == id {
                return response_result(value);
            } else {
                bail!("ACP response ID did not match the pending request");
            }
        }
    }

    async fn reject_request(&mut self, value: &Value) -> Result<()> {
        if let Some(id) = value.get("id") {
            self.send(json!({"jsonrpc":"2.0","id":id,"error":{"code":-32601,"message":"Unsupported ACP client method"}})).await?;
        }
        Ok(())
    }
}

fn response_result(value: Value) -> Result<Value> {
    if let Some(error) = value.get("error") {
        // Error data/messages and stderr can contain credentials. Never relay them.
        bail!(
            "ACP request failed (code {}); check authentication in the official agy CLI",
            error["code"]
        );
    }
    value
        .get("result")
        .cloned()
        .ok_or_else(|| eyre!("ACP response has no result"))
}

struct Turn {
    text: String,
    tools: HashMap<String, String>,
    tool_order: Vec<String>,
    permissions: HashMap<String, (Value, Vec<(String, String)>)>,
}

impl Turn {
    fn new() -> Self {
        Self {
            text: String::new(),
            tools: HashMap::new(),
            tool_order: Vec::new(),
            permissions: HashMap::new(),
        }
    }

    async fn message(
        &mut self,
        client: &mut Client,
        value: Value,
        session: &str,
        events: &EventSender,
    ) -> Result<()> {
        let params = &value["params"];
        match value["method"].as_str() {
            Some("session/update") if params["sessionId"] == session => {
                let update = &params["update"];
                match update["sessionUpdate"].as_str() {
                    Some("agent_message_chunk") => {
                        if update["content"]["type"] == "text" {
                            if let Some(text) = update["content"]["text"].as_str() {
                                self.text.push_str(text);
                                events.try_send(AgentEvent::TextDelta {
                                    text: text.to_owned(),
                                });
                            }
                        } else {
                            events.try_send(AgentEvent::Notice {
                                text: "ACP non-text output is not supported".into(),
                            });
                        }
                    }
                    Some("agent_thought_chunk") => {
                        if let Some(text) = update["content"]["text"].as_str() {
                            events.try_send(AgentEvent::ThinkingDelta {
                                text: text.to_owned(),
                            });
                        }
                    }
                    Some("tool_call" | "tool_call_update") => {
                        let id = update["toolCallId"]
                            .as_str()
                            .ok_or_else(|| eyre!("ACP tool update has no ID"))?
                            .to_owned();
                        let title = update["title"].as_str().unwrap_or("ACP tool").to_owned();
                        if !self.tools.contains_key(&id) {
                            self.tool_order.push(id.clone());
                            events.try_send(AgentEvent::ToolStart(Box::new(ToolStartEvent {
                                id: id.clone(),
                                tool: Arc::from("acp"),
                                summary: title.clone(),
                                render_header: None,
                                annotation: None,
                                input: None,
                                raw_input: None,
                                output: None,
                            })));
                        }
                        self.tools.entry(id.clone()).or_insert(title);
                        let output = update["content"]
                            .as_array()
                            .map(|contents| {
                                contents
                                    .iter()
                                    .filter_map(|entry| entry["content"]["text"].as_str())
                                    .collect::<Vec<_>>()
                                    .join("\n")
                            })
                            .unwrap_or_default();
                        if !output.is_empty() {
                            self.tools.insert(id.clone(), output.clone());
                            events.try_send(AgentEvent::ToolOutput {
                                id: id.clone(),
                                content: output.clone(),
                            });
                        }
                        if matches!(update["status"].as_str(), Some("completed" | "failed")) {
                            events.try_send(AgentEvent::ToolDone(Box::new(ToolDoneEvent::new(
                                id,
                                Arc::from("acp"),
                                ToolOutput::Plain(output.into()),
                                update["status"] == "failed",
                            ))));
                        }
                    }
                    _ => {}
                }
            }
            Some("session/request_permission") if params["sessionId"] == session => {
                let id = value
                    .get("id")
                    .cloned()
                    .ok_or_else(|| eyre!("ACP permission request has no ID"))?;
                let key = format!("acp:{id}");
                let options = permission_options(params)?;
                events.try_send(AgentEvent::AcpPermissionRequest {
                    id: key.clone(),
                    title: params["toolCall"]["title"]
                        .as_str()
                        .unwrap_or("ACP permission")
                        .to_owned(),
                    options: options.clone(),
                });
                self.permissions.insert(key, (id, options));
            }
            _ => client.reject_request(&value).await?,
        }
        Ok(())
    }

    async fn answer(&mut self, client: &mut Client, raw: &str, cancel: &CancelToken) -> Result<()> {
        if cancel.is_cancelled() {
            return self.cancel_permissions(client).await;
        }
        let Some(answer) = TaggedAnswer::decode(raw) else {
            return Ok(());
        };
        let Some((id, options)) = self.permissions.remove(&answer.request_id) else {
            return Ok(());
        };
        let outcome = match answer.answer {
            PermissionAnswer::DenyWithGuidance(option_id)
                if options.iter().any(|(id, _)| id == &option_id) =>
            {
                json!({"outcome":"selected", "optionId":option_id})
            }
            _ => json!({"outcome":"cancelled"}),
        };
        client
            .send(json!({"jsonrpc":"2.0", "id":id, "result":{"outcome":outcome}}))
            .await
    }

    async fn cancel_permissions(&mut self, client: &mut Client) -> Result<()> {
        for (_, (id, _)) in self.permissions.drain() {
            client
                .send(
                    json!({"jsonrpc":"2.0", "id":id,"result":{"outcome":{"outcome":"cancelled"}}}),
                )
                .await?;
        }
        Ok(())
    }
}

fn permission_options(params: &Value) -> Result<Vec<(String, String)>> {
    let options = params["options"]
        .as_array()
        .ok_or_else(|| eyre!("ACP permission request has no options"))?;
    if options.len() > 9 {
        bail!("ACP permission requests with more than nine options are unsupported");
    }
    options
        .iter()
        .map(|option| {
            Ok((
                option["optionId"]
                    .as_str()
                    .ok_or_else(|| eyre!("ACP permission option has no ID"))?
                    .to_owned(),
                option["name"]
                    .as_str()
                    .ok_or_else(|| eyre!("ACP permission option has no name"))?
                    .to_owned(),
            ))
        })
        .collect()
}

async fn prompt(
    client: &mut Client,
    session: &str,
    text: String,
    turn: &mut Turn,
    events: &EventSender,
    answers: &mut UnboundedReceiver<String>,
    cancel: &CancelToken,
) -> Result<DoneReason> {
    if cancel.is_cancelled() {
        return Ok(DoneReason::Cancelled);
    }
    let id = client
        .request(
            "session/prompt",
            json!({"sessionId":session,"prompt":[{"type":"text","text":text}]}),
        )
        .await?;
    loop {
        tokio::select! {
            biased;
            _ = cancel.race(std::future::pending::<()>()) => {
                turn.cancel_permissions(client).await?;
                client.send(json!({"jsonrpc":"2.0", "method":"session/cancel", "params":{"sessionId":session}})).await?;
                let drain = async {
                    loop {
                        let value = client.next().await?;
                        if value.get("method").is_none() && value["id"] == id {
                            return Ok::<_, color_eyre::Report>(());
                        }
                        if let Some(request_id) = value.get("id") {
                            if value["method"] == "session/request_permission" {
                                client.send(json!({"jsonrpc":"2.0","id":request_id,"result":{"outcome":{"outcome":"cancelled"}}})).await?;
                            } else {
                                client.reject_request(&value).await?;
                            }
                        }
                    }
                };
                if !matches!(timeout(CANCEL_TIMEOUT, drain).await, Ok(Ok(()))) {
                    let _ = client.child.kill().await;
                    bail!("ACP agent did not acknowledge cancellation; session stopped");
                }
                return Ok(DoneReason::Cancelled);
            }
            raw = answers.recv() => {
                if let Some(raw) = raw { turn.answer(client, &raw, cancel).await?; }
            }
            value = client.next() => {
                let value = value?;
                if value.get("method").is_none() && value["id"] == id {
                    let result = response_result(value)?;
                    return Ok(match result["stopReason"].as_str() {
                        Some("cancelled") => DoneReason::Cancelled,
                        Some("max_tokens") => DoneReason::MaxTokens,
                        _ => DoneReason::EndTurn,
                    });
                }
                turn.message(client, value, session, events).await?;
            }
        }
    }
}

pub(crate) fn validate_session(session: &crate::AppSession) -> Result<()> {
    use maki_storage::sessions::{StoredMode, StoredThinking};
    if !session.messages().is_empty()
        || session.meta.mode == Some(StoredMode::Plan)
        || session.meta.workflow
        || session.meta.fast
        || !matches!(session.meta.thinking, None | Some(StoredThinking::Off))
        || session.meta.plan_path.is_some()
    {
        bail!(
            "ACP requires an empty transcript in build mode without native plan, workflow, fast or thinking state; start a fresh session"
        );
    }
    Ok(())
}

fn validate_run(run: &QueueRun) -> Result<()> {
    let QueueRun::Messages(messages) = run else {
        bail!("ACP does not support native compaction");
    };
    for queued in messages {
        let input = &queued.input;
        if !input.images.is_empty()
            || input.prompt.is_some()
            || !input.preamble.is_empty()
            || input.workflow
            || input.fast
            || input.thinking != maki_providers::ThinkingConfig::Off
            || !input.earlier.is_empty()
            || input.mode != maki_agent::AgentMode::Build
        {
            bail!(
                "ACP supports plain text in build mode only; images, MCP prompts, preambles, workflow, fast, thinking and plan controls are unsupported"
            );
        }
    }
    Ok(())
}

pub(super) async fn run(resumed: Resumed, ends: LoopEnds) {
    run_connected(resumed, ends, None).await;
}

async fn run_connected(
    resumed: Resumed,
    mut ends: LoopEnds,
    mut connection: Option<(Client, String)>,
) {
    let mut history = History::restored(resumed.history).with_mirror(ends.shared_history);
    let mut failure = (!history.is_empty())
        .then(|| "ACP requires a fresh empty transcript; remote resume is unsupported".to_owned());
    loop {
        tokio::select! {
            _ = ends.cancels.teardown().race(std::future::pending::<()>()) => break,
            notification = ends.notify_rx.recv() => if notification.is_none() { break; },
        }
        while let Some(mut run) = ends.queue.pop_run() {
            let Some(run_id) = run.drop_cancelled(ends.cancels.min_run_id()) else {
                continue;
            };
            let events = EventSender::new(ends.agent_tx.clone(), run_id);
            let live = ends.cancels.start(run_id);
            let mut remote_attempted = false;
            let result = async {
                validate_run(&run)?;
                if let Some(ref failure) = failure {
                    bail!("ACP session stopped: {failure}");
                }
                let QueueRun::Messages(messages) = run else {
                    bail!("ACP does not support native compaction");
                };
                let mut text = Vec::new();
                for queued in messages {
                    if !queued.displayed {
                        events.try_send(AgentEvent::QueueItemConsumed {
                            text: queued.text,
                            images: queued.input.images.clone(),
                        });
                    }
                    let input = queued.input;
                    history.push(Message::user(input.message.clone()));
                    text.push(input.message);
                }
                remote_attempted = true;
                if connection.is_none() {
                    let mut client = Client::spawn()?;
                    let session = live
                        .token()
                        .race(timeout(HANDSHAKE_TIMEOUT, client.handshake()))
                        .await
                        .map_err(|_| eyre!("ACP startup cancelled"))???;
                    connection = Some((client, session));
                }
                while ends.answer_rx.try_recv().is_ok() {}
                let (client, session) = connection
                    .as_mut()
                    .ok_or_else(|| eyre!("ACP not connected"))?;
                let mut turn = Turn::new();
                let result = prompt(
                    client,
                    session,
                    text.join("\n\n"),
                    &mut turn,
                    &events,
                    &mut ends.answer_rx,
                    live.token(),
                )
                .await;
                turn.cancel_permissions(client).await?;
                let mut message = Message::user(turn.text);
                message.role = Role::Assistant;
                // Tool activity is retained as readable transcript text, never replayed as native tool calls.
                for id in &turn.tool_order {
                    if let Some(detail) = turn.tools.get(id) {
                        message.content.push(ContentBlock::Text {
                            text: format!("\n[ACP tool {id}: {detail}]"),
                        });
                    }
                }
                if !message.content.is_empty() {
                    history.push(message.clone());
                    events.try_send(AgentEvent::TurnComplete(Box::new(TurnCompleteEvent {
                        message,
                        usage: TokenUsage::default(),
                        model: "acp/agy".into(),
                        cost: None,
                        subsidised_list_cost: None,
                        context_size: None,
                        context_window: 0,
                    })));
                }
                result
            }
            .await;
            match result {
                Ok(reason) => events.try_send(AgentEvent::Done {
                    usage: TokenUsage::default(),
                    cost: None,
                    list_cost: None,
                    context_size: 0,
                    context_window: 0,
                    num_turns: 1,
                    reason,
                }),
                Err(error) => {
                    if remote_attempted {
                        failure = Some(error.to_string());
                        connection = None;
                    }
                    events.try_send(AgentEvent::Error {
                        message: error.to_string(),
                        auth: false,
                        totals: RunTotals::default(),
                    });
                }
            }
            ends.queue
                .publish_if_empty(|| events.try_send(AgentEvent::QueueDrained));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{permission_options, read_messages, response_result};
    use serde_json::json;
    use tokio::{io::AsyncWriteExt, sync::mpsc::unbounded_channel};

    #[tokio::test]
    async fn reader_preserves_interleaved_requests_and_response_ids() {
        let (mut writer, reader) = tokio::io::duplex(4096);
        let (tx, mut rx) = unbounded_channel();
        let task = tokio::spawn(read_messages(reader, tx));
        writer.write_all(b"{\"id\":\"permission-1\",\"method\":\"session/request_permission\"}\n{\"id\":7,\"result\":{}}\n").await.unwrap();
        assert_eq!(rx.recv().await.unwrap().unwrap()["id"], "permission-1");
        assert_eq!(rx.recv().await.unwrap().unwrap()["id"], 7);
        drop(writer);
        assert!(rx.recv().await.unwrap().is_err());
        task.await.unwrap();
    }

    #[tokio::test]
    async fn mock_agent_streams_while_permission_pending_and_preserves_rejection() {
        use super::{Client, Turn, prompt};
        use maki_agent::{
            AgentEvent, CancelToken, EventSender,
            permissions::{PermissionAnswer, TaggedAnswer},
        };
        use tokio::process::Command;
        let mut command = Command::new("python3");
        command.arg("-u").arg("-c").arg(r#"
import json,sys
prompt=json.loads(sys.stdin.readline())
def send(v):
 print(json.dumps(dict(jsonrpc='2.0', **v)), flush=True)
send(dict(id='ask',method='session/request_permission',params=dict(sessionId='s',toolCall=dict(title='Write file'),options=[dict(optionId='no',name='Reject',kind='reject_once')])))
send(dict(method='session/update',params=dict(sessionId='s',update=dict(sessionUpdate='agent_message_chunk',content=dict(type='text',text='still streaming')))))
answer=json.loads(sys.stdin.readline())
assert answer['result']['outcome']==dict(outcome='selected',optionId='no')
send(dict(id=prompt['id'],result=dict(stopReason='end_turn')))
"#);
        let mut client = Client::spawn_command(command).unwrap();
        let (tx, mut rx) = unbounded_channel();
        let events = EventSender::new(tx, 1);
        let (answer_tx, mut answers) = unbounded_channel();
        let (_trigger, cancel) = CancelToken::new();
        let mut turn = Turn::new();
        let run = prompt(
            &mut client,
            "s",
            "test".into(),
            &mut turn,
            &events,
            &mut answers,
            &cancel,
        );
        let ui = async {
            let permission = rx.recv().await.unwrap();
            let AgentEvent::AcpPermissionRequest { id, .. } = permission.event else {
                panic!("expected permission");
            };
            let streamed = rx.recv().await.unwrap();
            assert!(matches!(streamed.event, AgentEvent::TextDelta { .. }));
            answer_tx
                .send(
                    TaggedAnswer::new(id, PermissionAnswer::DenyWithGuidance("no".into())).encode(),
                )
                .unwrap();
        };
        let (result, ()) = tokio::join!(run, ui);
        result.unwrap();
        assert_eq!(turn.text, "still streaming");
    }

    #[tokio::test]
    async fn mock_agent_receives_cancellation_notification() {
        use super::{Client, Turn, prompt};
        use maki_agent::{CancelToken, DoneReason, EventSender};
        use tokio::process::Command;
        let mut command = Command::new("python3");
        command.arg("-u").arg("-c").arg(r#"
import json,sys
print(json.dumps(dict(jsonrpc='2.0',method='ready')),flush=True)
prompt=json.loads(sys.stdin.readline())
print(json.dumps(dict(jsonrpc='2.0',method='session/update',params=dict(sessionId='s',update=dict(sessionUpdate='agent_message_chunk',content=dict(type='text',text='ready'))))),flush=True)
assert json.loads(sys.stdin.readline())['method']=='session/cancel'
print(json.dumps(dict(jsonrpc='2.0',id=prompt['id'],result=dict(stopReason='cancelled'))),flush=True)
"#);
        let mut client = Client::spawn_command(command).unwrap();
        let (tx, mut rx) = unbounded_channel();
        let events = EventSender::new(tx, 1);
        let (_answer_tx, mut answers) = unbounded_channel();
        let (trigger, cancel) = CancelToken::new();
        client.incoming.recv().await.unwrap().unwrap();
        let mut turn = Turn::new();
        let run = prompt(
            &mut client,
            "s",
            "test".into(),
            &mut turn,
            &events,
            &mut answers,
            &cancel,
        );
        let cancel_after_send = async {
            rx.recv().await.unwrap();
            drop(trigger);
        };
        let (result, ()) = tokio::join!(run, cancel_after_send);
        assert_eq!(result.unwrap(), DoneReason::Cancelled);
    }

    #[tokio::test]
    async fn cancelled_prompt_does_not_write_request() {
        use super::{Client, Turn, prompt};
        use maki_agent::{CancelToken, DoneReason, EventSender};
        use tokio::process::Command;
        let mut command = Command::new("python3");
        command
            .arg("-u")
            .arg("-c")
            .arg("import sys; assert sys.stdin.read() == ''");
        let mut client = Client::spawn_command(command).unwrap();
        let (tx, _rx) = unbounded_channel();
        let (_answer_tx, mut answers) = unbounded_channel();
        let (trigger, cancel) = CancelToken::new();
        drop(trigger);
        assert_eq!(
            prompt(
                &mut client,
                "s",
                "test".into(),
                &mut Turn::new(),
                &EventSender::new(tx, 1),
                &mut answers,
                &cancel
            )
            .await
            .unwrap(),
            DoneReason::Cancelled
        );
        drop(client.stdin);
        assert!(client.child.wait().await.unwrap().success());
    }

    #[tokio::test]
    async fn cancelled_permission_never_selects_ready_allow_answer() {
        use super::{Client, Turn};
        use maki_agent::{
            CancelToken,
            permissions::{PermissionAnswer, TaggedAnswer},
        };
        use tokio::process::Command;
        let mut command = Command::new("python3");
        command.arg("-u").arg("-c").arg(
            r#"
import json,sys
answer=json.loads(sys.stdin.readline())
assert answer['id']=='ask'
assert answer['result']['outcome']==dict(outcome='cancelled')
assert sys.stdin.read()==''
"#,
        );
        let mut client = Client::spawn_command(command).unwrap();
        let mut turn = Turn::new();
        turn.permissions.insert(
            "acp:ask".into(),
            (json!("ask"), vec![("allow".into(), "Allow".into())]),
        );
        let (trigger, cancel) = CancelToken::new();
        drop(trigger);
        let raw = TaggedAnswer::new(
            "acp:ask",
            PermissionAnswer::DenyWithGuidance("allow".into()),
        )
        .encode();
        turn.answer(&mut client, &raw, &cancel).await.unwrap();
        assert!(turn.permissions.is_empty());
        drop(client.stdin);
        assert!(client.child.wait().await.unwrap().success());
    }

    #[tokio::test]
    async fn unsupported_input_preserves_connection_and_history() {
        use super::{Client, run_connected};
        use crate::agent::{
            agent_loop::LoopEnds,
            run_cancels::RunCancels,
            shared_queue::{self, QueueItem, QueuedInput},
        };
        use arc_swap::ArcSwap;
        use maki_agent::{
            AgentEvent, AgentInput, CancelMap, HistorySnapshot, SessionMailbox, session::Resumed,
        };
        use std::sync::Arc;
        use tokio::process::Command;
        let mut command = Command::new("python3");
        command.arg("-u").arg("-c").arg(
            r#"
import json,sys
prompt=json.loads(sys.stdin.readline())
assert prompt['params']['prompt'][0]['text']=='valid'
print(json.dumps(dict(jsonrpc='2.0',id=prompt['id'],result=dict(stopReason='end_turn'))),flush=True)
"#,
        );
        let client = Client::spawn_command(command).unwrap();
        let (sender, queue, notify_rx) = shared_queue::queue();
        let (agent_tx, mut events) = unbounded_channel();
        let (_answers, answer_rx) = unbounded_channel();
        let history = Arc::new(ArcSwap::from_pointee(HistorySnapshot::default()));
        let resumed = Resumed::fresh();
        let ends = LoopEnds {
            shared_history: Arc::clone(&history),
            agent_tx,
            answer_rx,
            queue: Arc::new(queue),
            notify_rx,
            cancels: RunCancels::new(),
            mailbox: SessionMailbox::register(resumed.id.id()),
            subagent_cancels: Arc::new(CancelMap::new()),
        };
        let task = tokio::spawn(run_connected(resumed, ends, Some((client, "s".into()))));
        let queued = |input, run_id| {
            QueueItem::Message(QueuedInput {
                text: String::new(),
                input,
                run_id,
                displayed: true,
            })
        };
        let input = |text: &str| {
            AgentInput::from_defaults(
                text.into(),
                maki_agent::AgentMode::Build,
                vec![],
                Default::default(),
                maki_agent::InputSource::Tui,
            )
        };
        sender.push(queued(
            AgentInput {
                workflow: true,
                ..input("invalid")
            },
            1,
        ));
        loop {
            if matches!(events.recv().await.unwrap().event, AgentEvent::QueueDrained) {
                break;
            }
        }
        assert!(history.load().messages.is_empty());
        sender.push(queued(input("valid"), 2));
        loop {
            match events.recv().await.unwrap().event {
                AgentEvent::Error { message, .. } => panic!("connection poisoned: {message}"),
                AgentEvent::Done { .. } => break,
                _ => {}
            }
        }
        assert_eq!(
            history.load().messages[0].content,
            maki_providers::Message::user("valid".into()).content
        );
        drop(sender);
        task.await.unwrap();
    }

    #[test]
    fn incompatible_restores_are_rejected() {
        use super::validate_session;
        use crate::AppSession;
        use maki_providers::Message;
        use maki_storage::sessions::{StoredMode, StoredThinking};
        let fresh = || AppSession::new("acp/agy", "/tmp");
        assert!(validate_session(&fresh()).is_ok());
        let mut transcript = fresh();
        transcript.push_message(Message::user("previous context".into()));
        assert!(validate_session(&transcript).is_err());
        for change in [
            (|s: &mut AppSession| s.meta.mode = Some(StoredMode::Plan)) as fn(&mut AppSession),
            |s| s.meta.workflow = true,
            |s| s.meta.fast = true,
            |s| s.meta.thinking = Some(StoredThinking::Adaptive),
            |s| s.meta.plan_path = Some("/tmp/plan.md".into()),
        ] {
            let mut session = fresh();
            change(&mut session);
            assert!(validate_session(&session).is_err());
        }
    }

    #[test]
    fn offered_permission_ids_and_labels_are_not_reinterpreted() {
        let params = json!({"options":[
            {"optionId":"reject-permanently", "name":"Never allow", "kind":"reject_always"},
            {"optionId":"allow-this", "name":"Just once", "kind":"allow_once"}
        ]});
        assert_eq!(
            permission_options(&params).unwrap(),
            vec![
                ("reject-permanently".into(), "Never allow".into()),
                ("allow-this".into(), "Just once".into())
            ]
        );
    }

    #[test]
    fn remote_errors_do_not_disclose_agent_error_payload() {
        let result = response_result(
            json!({"error":{"code":-32000,"message":"sensitive-value","data":"sensitive-value"}}),
        );
        assert!(!result.unwrap_err().to_string().contains("sensitive-value"));
    }
}
