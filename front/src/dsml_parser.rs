//! Streaming & Non-Streaming Parallel DSML Tool-Call Parser.
//!
//! Invariants:
//!  1. NEVER scans for `<｜DSML｜ invoke>` inside `<think>...</think>` or outside
//!     `<｜DSML｜ calls>...</｜DSML｜ calls>` (eliminates phantom tool calls!).
//!  2. NEVER emits truncated/unclosed `<｜DSML｜ invoke>` in either full or streaming
//!     mode -> 100% exact parity on both valid and truncated completions!

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolParam {
    pub name: String,
    pub is_string: bool,
    pub value: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCall {
    pub name: String,
    pub params: Vec<ToolParam>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedCompletion {
    pub reasoning: String,
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
}

const CALLS_OPEN: &str = "<｜DSML｜ calls>";
const CALLS_CLOSE: &str = "</｜DSML｜ calls>";
const INVOKE_PREFIX: &str = "<｜DSML｜ invoke name=\"";
const INVOKE_CLOSE: &str = "</｜DSML｜ invoke>";
const PARAM_PREFIX: &str = "<｜DSML｜ parameter name=\"";
const PARAM_CLOSE: &str = "</｜DSML｜ parameter>";

fn split_thinking(raw: &str, thinking_prefilled: bool) -> (&str, &str) {
    if !thinking_prefilled {
        return ("", raw);
    }
    if let Some(end_t) = raw.find("</think>") {
        (raw[..end_t].trim_start_matches('\n'), &raw[end_t + "</think>".len()..])
    } else {
        (raw.trim_start_matches('\n'), "")
    }
}

#[allow(dead_code)]
pub fn parse_dsml_completion(raw: &str) -> ParsedCompletion {
    parse_dsml_completion_with_think(raw, false)
}

pub fn parse_completion_with_think(raw: &str, thinking_prefilled: bool, parse_tools: bool) -> ParsedCompletion {
    if parse_tools {
        return parse_dsml_completion_with_think(raw, thinking_prefilled);
    }
    let (reasoning_slice, rest) = split_thinking(raw, thinking_prefilled);
    ParsedCompletion {
        reasoning: reasoning_slice.to_string(),
        content: rest.trim().to_string(),
        tool_calls: Vec::new(),
    }
}

pub fn parse_dsml_completion_with_think(raw: &str, thinking_prefilled: bool) -> ParsedCompletion {
    let (reasoning_slice, rest) = split_thinking(raw, thinking_prefilled);
    let mut content = String::new();
    let mut tool_calls = Vec::new();
    let mut cur = 0usize;

    while let Some(rel_open) = rest[cur..].find(CALLS_OPEN) {
        let open_pos = cur + rel_open;
        content.push_str(&rest[cur..open_pos]);
        let body_start = open_pos + CALLS_OPEN.len();
        let (block, next_cur) = match rest[body_start..].find(CALLS_CLOSE) {
            Some(rel_close) => (&rest[body_start..body_start + rel_close], body_start + rel_close + CALLS_CLOSE.len()),
            None => (&rest[body_start..], rest.len()),
        };
        parse_complete_invokes_in_block(block, &mut tool_calls);
        cur = next_cur;
    }
    content.push_str(&rest[cur..]);

    ParsedCompletion {
        reasoning: reasoning_slice.to_string(),
        content: content.trim().to_string(),
        tool_calls,
    }
}

/// Strictly parses ONLY properly closed `<｜DSML｜ invoke ...>...</｜DSML｜ invoke>` entries.
fn parse_complete_invokes_in_block(block: &str, out: &mut Vec<ToolCall>) {
    let mut cur = 0usize;
    while let Some(rel) = block[cur..].find(INVOKE_PREFIX) {
        let name_start = cur + rel + INVOKE_PREFIX.len();
        let Some(name_end_rel) = block[name_start..].find("\">") else {
            break;
        };
        let name = block[name_start..name_start + name_end_rel].to_string();
        let body_start = name_start + name_end_rel + 2;
        // Strict: ignore truncated/unclosed invoke!
        let Some(body_end_rel) = block[body_start..].find(INVOKE_CLOSE) else {
            break;
        };
        let body_end = body_start + body_end_rel;
        let inv_body = &block[body_start..body_end];
        let mut params = Vec::new();
        let mut pc = 0usize;
        while let Some(prel) = inv_body[pc..].find(PARAM_PREFIX) {
            let pns = pc + prel + PARAM_PREFIX.len();
            let Some(pne_rel) = inv_body[pns..].find("\" string=\"") else {
                break;
            };
            let pname = inv_body[pns..pns + pne_rel].to_string();
            let flag_start = pns + pne_rel + "\" string=\"".len();
            let Some(flag_end_rel) = inv_body[flag_start..].find("\">") else {
                break;
            };
            let is_string = &inv_body[flag_start..flag_start + flag_end_rel] == "true";
            let val_start = flag_start + flag_end_rel + 2;
            let Some(val_end_rel) = inv_body[val_start..].find(PARAM_CLOSE) else {
                break;
            };
            let val_end = val_start + val_end_rel;
            params.push(ToolParam {
                name: pname,
                is_string,
                value: inv_body[val_start..val_end].to_string(),
            });
            pc = val_end + PARAM_CLOSE.len();
        }
        out.push(ToolCall { name, params });
        cur = body_end + INVOKE_CLOSE.len();
    }
}

/// Streaming events emitted incrementally by [`StreamingDsmlSseState`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamEvent {
    ReasoningDelta(String),
    TextDelta(String),
    ToolStart { index: usize, name: String },
    ToolArgsDelta { index: usize, json_delta: String },
    ToolEnd { index: usize },
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum DsmlStreamPhase {
    Thinking,
    Prose,
    InCalls,
    InInvoke { index: usize, param_count: usize },
    InStringParam { index: usize, param_count: usize },
    InRawParam {
        index: usize,
        param_count: usize,
        key_prefix: String,
        raw_value: String,
    },
}

const MAX_WS_HOLDBACK: usize = 64;

fn suffix_prefix_holdback(s: &str, needle: &str) -> usize {
    let sb = s.as_bytes();
    let nb = needle.as_bytes();
    let max_len = sb.len().min(nb.len().saturating_sub(1));
    for len in (1..=max_len).rev() {
        if sb.ends_with(&nb[..len]) {
            return len;
        }
    }
    0
}

fn char_boundary_floor(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn append_bounded_ws(dst: &mut String, ws: &str) {
    let avail = MAX_WS_HOLDBACK.saturating_sub(dst.len());
    if avail == 0 || ws.is_empty() {
        return;
    }
    let take = char_boundary_floor(ws, avail);
    dst.push_str(&ws[..take]);
}

fn push_coalesced_event(out: &mut Vec<StreamEvent>, ev: StreamEvent) {
    match (out.last_mut(), ev) {
        (Some(StreamEvent::ReasoningDelta(prev)), StreamEvent::ReasoningDelta(next)) => {
            prev.push_str(&next);
        }
        (Some(StreamEvent::TextDelta(prev)), StreamEvent::TextDelta(next)) => {
            prev.push_str(&next);
        }
        (
            Some(StreamEvent::ToolArgsDelta { index: prev_idx, json_delta: prev }),
            StreamEvent::ToolArgsDelta { index, json_delta },
        ) if *prev_idx == index => {
            prev.push_str(&json_delta);
        }
        (_, ev) => out.push(ev),
    }
}

/// Deterministic incremental SSE state machine shared by OpenAI `/v1/chat/completions`
/// (with or without `tools`) and Anthropic `/v1/messages` (`stream: true`).
///
/// Streams thinking (`</think>`), prose (`<｜DSML｜ calls>` holdback), and live tool-call
/// headers + incremental JSON argument deltas (`string="true"` streamed live; `string="false"`
/// formatted via `format_non_string` on `</｜DSML｜ parameter>`).
pub struct StreamingDsmlSseState {
    parse_tools: bool,
    phase: DsmlStreamPhase,
    buf: String,
    seen_reasoning_non_nl: bool,
    eat_post_think_newline: bool,
    emitted_prose: bool,
    pending_inter_calls_ws: String,
    next_tool_index: usize,
    completed_tool_calls: usize,
    truncated_tool_call: bool,
}

impl StreamingDsmlSseState {
    pub fn new(thinking_prefilled: bool, parse_tools: bool) -> Self {
        Self {
            parse_tools,
            phase: if thinking_prefilled {
                DsmlStreamPhase::Thinking
            } else {
                DsmlStreamPhase::Prose
            },
            buf: String::with_capacity(128),
            seen_reasoning_non_nl: false,
            eat_post_think_newline: false,
            emitted_prose: false,
            pending_inter_calls_ws: String::new(),
            next_tool_index: 0,
            completed_tool_calls: 0,
            truncated_tool_call: false,
        }
    }

    pub fn completed_tool_calls(&self) -> usize {
        self.completed_tool_calls
    }

    pub fn had_truncated_tool_call(&self) -> bool {
        self.truncated_tool_call
    }

    pub fn push_str<F>(
        &mut self,
        delta: &str,
        is_done: bool,
        format_non_string: &F,
        out: &mut Vec<StreamEvent>,
    ) where
        F: Fn(&str) -> String,
    {
        self.buf.push_str(delta);

        loop {
            match self.phase {
                DsmlStreamPhase::Thinking => {
                    if let Some(pos) = self.buf.find("</think>") {
                        let raw_r = &self.buf[..pos];
                        let emit = if self.seen_reasoning_non_nl {
                            raw_r
                        } else {
                            raw_r.trim_start_matches('\n')
                        };
                        if !emit.is_empty() {
                            self.seen_reasoning_non_nl = true;
                            push_coalesced_event(out, StreamEvent::ReasoningDelta(emit.to_string()));
                        }
                        self.buf.drain(..pos + "</think>".len());
                        self.phase = DsmlStreamPhase::Prose;
                        if !self.parse_tools {
                            self.eat_post_think_newline = true;
                        }
                        continue;
                    }
                    if is_done {
                        let raw_r = self.buf.as_str();
                        let emit = if self.seen_reasoning_non_nl {
                            raw_r
                        } else {
                            raw_r.trim_start_matches('\n')
                        };
                        if !emit.is_empty() {
                            self.seen_reasoning_non_nl = true;
                            push_coalesced_event(out, StreamEvent::ReasoningDelta(emit.to_string()));
                        }
                        self.buf.clear();
                        break;
                    }
                    let hb = suffix_prefix_holdback(&self.buf, "</think>");
                    let cut = char_boundary_floor(&self.buf, self.buf.len().saturating_sub(hb));
                    if cut > 0 {
                        let chunk = &self.buf[..cut];
                        let emit = if self.seen_reasoning_non_nl {
                            chunk
                        } else {
                            chunk.trim_start_matches('\n')
                        };
                        if !emit.is_empty() {
                            self.seen_reasoning_non_nl = true;
                            push_coalesced_event(out, StreamEvent::ReasoningDelta(emit.to_string()));
                        }
                        self.buf.drain(..cut);
                    }
                    break;
                }

                DsmlStreamPhase::Prose if !self.parse_tools => {
                    if self.eat_post_think_newline && !self.buf.is_empty() {
                        self.eat_post_think_newline = false;
                        if self.buf.starts_with('\n') {
                            self.buf.drain(..1);
                        }
                    }
                    if !self.buf.is_empty() {
                        self.emitted_prose = true;
                        let text = std::mem::take(&mut self.buf);
                        push_coalesced_event(out, StreamEvent::TextDelta(text));
                    }
                    break;
                }

                DsmlStreamPhase::Prose => {
                    if let Some(open_pos) = self.buf.find(CALLS_OPEN) {
                        let before = &self.buf[..open_pos];
                        if !self.emitted_prose {
                            let s = before.trim_start();
                            let core = s.trim_end();
                            if !core.is_empty() {
                                self.emitted_prose = true;
                                push_coalesced_event(out, StreamEvent::TextDelta(core.to_string()));
                                append_bounded_ws(&mut self.pending_inter_calls_ws, &s[core.len()..]);
                            }
                        } else {
                            let core = before.trim_end();
                            if !core.is_empty() {
                                let mut s = std::mem::take(&mut self.pending_inter_calls_ws);
                                s.push_str(core);
                                push_coalesced_event(out, StreamEvent::TextDelta(s));
                                append_bounded_ws(&mut self.pending_inter_calls_ws, &before[core.len()..]);
                            } else {
                                append_bounded_ws(&mut self.pending_inter_calls_ws, before);
                            }
                        }
                        self.buf.drain(..open_pos + CALLS_OPEN.len());
                        self.phase = DsmlStreamPhase::InCalls;
                        continue;
                    }
                    if is_done {
                        if !self.emitted_prose {
                            let core = self.buf.trim();
                            if !core.is_empty() {
                                self.emitted_prose = true;
                                push_coalesced_event(out, StreamEvent::TextDelta(core.to_string()));
                            }
                        } else {
                            let core = self.buf.trim_end();
                            if !core.is_empty() {
                                let mut s = std::mem::take(&mut self.pending_inter_calls_ws);
                                s.push_str(core);
                                push_coalesced_event(out, StreamEvent::TextDelta(s));
                            }
                        }
                        self.buf.clear();
                        self.pending_inter_calls_ws.clear();
                        break;
                    }
                    let hb = suffix_prefix_holdback(&self.buf, CALLS_OPEN);
                    let safe_end = char_boundary_floor(&self.buf, self.buf.len().saturating_sub(hb));
                    let safe = &self.buf[..safe_end];
                    if !self.emitted_prose {
                        if let Some(start) = safe.find(|c: char| !c.is_whitespace()) {
                            let after_start = &safe[start..];
                            let core_len = after_start.trim_end().len();
                            self.emitted_prose = true;
                            push_coalesced_event(
                                out,
                                StreamEvent::TextDelta(after_start[..core_len].to_string()),
                            );
                            self.buf.drain(..start + core_len);
                        } else if safe_end > 0 {
                            self.buf.drain(..safe_end);
                        }
                    } else {
                        let core_len = safe.trim_end().len();
                        if core_len > 0 {
                            let mut s = std::mem::take(&mut self.pending_inter_calls_ws);
                            s.push_str(&safe[..core_len]);
                            push_coalesced_event(out, StreamEvent::TextDelta(s));
                            self.buf.drain(..core_len);
                        } else if safe_end > MAX_WS_HOLDBACK {
                            let flush_len = char_boundary_floor(&self.buf, safe_end - MAX_WS_HOLDBACK);
                            if flush_len > 0 {
                                let mut s = std::mem::take(&mut self.pending_inter_calls_ws);
                                s.push_str(&self.buf[..flush_len]);
                                push_coalesced_event(out, StreamEvent::TextDelta(s));
                                self.buf.drain(..flush_len);
                            }
                        }
                    }
                    break;
                }

                DsmlStreamPhase::InCalls => {
                    let inv_pos = self.buf.find(INVOKE_PREFIX);
                    let close_pos = self.buf.find(CALLS_CLOSE);
                    match (inv_pos, close_pos) {
                        (None, Some(cp)) => {
                            self.buf.drain(..cp + CALLS_CLOSE.len());
                            self.phase = DsmlStreamPhase::Prose;
                            continue;
                        }
                        (Some(ip), Some(cp)) if cp < ip => {
                            self.buf.drain(..cp + CALLS_CLOSE.len());
                            self.phase = DsmlStreamPhase::Prose;
                            continue;
                        }
                        (Some(ip), maybe_cp) => {
                            let name_start = ip + INVOKE_PREFIX.len();
                            if let Some(name_end_rel) = self.buf[name_start..].find("\">") {
                                let header_end = name_start + name_end_rel + 2;
                                if let Some(cp) = maybe_cp {
                                    if cp < header_end {
                                        self.buf.drain(..cp + CALLS_CLOSE.len());
                                        self.phase = DsmlStreamPhase::Prose;
                                        continue;
                                    }
                                }
                                let name = self.buf[name_start..name_start + name_end_rel].to_string();
                                self.buf.drain(..header_end);
                                let index = self.next_tool_index;
                                self.next_tool_index += 1;
                                out.push(StreamEvent::ToolStart { index, name });
                                push_coalesced_event(
                                    out,
                                    StreamEvent::ToolArgsDelta {
                                        index,
                                        json_delta: "{".to_string(),
                                    },
                                );
                                self.phase = DsmlStreamPhase::InInvoke {
                                    index,
                                    param_count: 0,
                                };
                                continue;
                            }
                            if let Some(cp) = maybe_cp {
                                self.buf.drain(..cp + CALLS_CLOSE.len());
                                self.phase = DsmlStreamPhase::Prose;
                                continue;
                            }
                            if is_done {
                                self.buf.clear();
                                break;
                            }
                            if ip > 0 {
                                self.buf.drain(..ip);
                            }
                            break;
                        }
                        (None, None) => {
                            if is_done {
                                self.buf.clear();
                                break;
                            }
                            let hb = suffix_prefix_holdback(&self.buf, INVOKE_PREFIX)
                                .max(suffix_prefix_holdback(&self.buf, CALLS_CLOSE));
                            let drop_len =
                                char_boundary_floor(&self.buf, self.buf.len().saturating_sub(hb));
                            if drop_len > 0 {
                                self.buf.drain(..drop_len);
                            }
                            break;
                        }
                    }
                }

                DsmlStreamPhase::InInvoke { index, param_count } => {
                    let param_pos = self.buf.find(PARAM_PREFIX);
                    let inv_close_pos = self.buf.find(INVOKE_CLOSE);
                    let calls_close_pos = self.buf.find(CALLS_CLOSE);

                    // Pick earliest close tag (if any) before PARAM_PREFIX.
                    let earliest_close = match (inv_close_pos, calls_close_pos) {
                        (Some(ic), Some(cc)) if ic <= cc => Some((ic, INVOKE_CLOSE.len(), false)),
                        (Some(_), Some(cc)) => Some((cc, CALLS_CLOSE.len(), true)),
                        (Some(ic), None) => Some((ic, INVOKE_CLOSE.len(), false)),
                        (None, Some(cc)) => Some((cc, CALLS_CLOSE.len(), true)),
                        (None, None) => None,
                    };

                    if let Some((cpos, clen, closes_calls)) = earliest_close {
                        if param_pos.is_none_or(|pp| cpos < pp) {
                            self.buf.drain(..cpos + clen);
                            if closes_calls {
                                // Unclosed invoke terminated by </｜DSML｜ calls>: keep JSON unclosed
                                // so clients never execute a truncated tool call.
                                out.push(StreamEvent::ToolEnd { index });
                                self.truncated_tool_call = true;
                                self.phase = DsmlStreamPhase::Prose;
                            } else {
                                push_coalesced_event(
                                    out,
                                    StreamEvent::ToolArgsDelta {
                                        index,
                                        json_delta: "}".to_string(),
                                    },
                                );
                                out.push(StreamEvent::ToolEnd { index });
                                self.completed_tool_calls += 1;
                                self.phase = DsmlStreamPhase::InCalls;
                            }
                            continue;
                        }
                    }

                    if let Some(pp) = param_pos {
                        let pns = pp + PARAM_PREFIX.len();
                        let header_parsed = self.buf[pns..].find("\" string=\"").and_then(|pne_rel| {
                            let flag_start = pns + pne_rel + "\" string=\"".len();
                            self.buf[flag_start..].find("\">").map(|flag_end_rel| {
                                (pne_rel, flag_start, flag_end_rel, flag_start + flag_end_rel + 2)
                            })
                        });
                        if let Some((pne_rel, flag_start, flag_end_rel, header_end)) = header_parsed {
                            if let Some((cpos, clen, closes_calls)) = earliest_close {
                                if cpos < header_end {
                                    self.buf.drain(..cpos + clen);
                                    if closes_calls {
                                        out.push(StreamEvent::ToolEnd { index });
                                        self.truncated_tool_call = true;
                                        self.phase = DsmlStreamPhase::Prose;
                                    } else {
                                        push_coalesced_event(
                                            out,
                                            StreamEvent::ToolArgsDelta {
                                                index,
                                                json_delta: "}".to_string(),
                                            },
                                        );
                                        out.push(StreamEvent::ToolEnd { index });
                                        self.completed_tool_calls += 1;
                                        self.phase = DsmlStreamPhase::InCalls;
                                    }
                                    continue;
                                }
                            }
                            let pname = self.buf[pns..pns + pne_rel].to_string();
                            let is_string = &self.buf[flag_start..flag_start + flag_end_rel] == "true";
                            self.buf.drain(..header_end);
                            let mut key_prefix = String::with_capacity(pname.len() + 8);
                            if param_count > 0 {
                                key_prefix.push(',');
                            }
                            key_prefix.push('"');
                            crate::push_json_escaped(&mut key_prefix, &pname);
                            key_prefix.push_str("\":");
                            if is_string {
                                key_prefix.push('"');
                                push_coalesced_event(
                                    out,
                                    StreamEvent::ToolArgsDelta {
                                        index,
                                        json_delta: key_prefix,
                                    },
                                );
                                self.phase = DsmlStreamPhase::InStringParam {
                                    index,
                                    param_count: param_count + 1,
                                };
                            } else {
                                self.phase = DsmlStreamPhase::InRawParam {
                                    index,
                                    param_count: param_count + 1,
                                    key_prefix,
                                    raw_value: String::new(),
                                };
                            }
                            continue;
                        }
                        if let Some((cpos, clen, closes_calls)) = earliest_close {
                            self.buf.drain(..cpos + clen);
                            if closes_calls {
                                out.push(StreamEvent::ToolEnd { index });
                                self.truncated_tool_call = true;
                                self.phase = DsmlStreamPhase::Prose;
                            } else {
                                push_coalesced_event(
                                    out,
                                    StreamEvent::ToolArgsDelta {
                                        index,
                                        json_delta: "}".to_string(),
                                    },
                                );
                                out.push(StreamEvent::ToolEnd { index });
                                self.completed_tool_calls += 1;
                                self.phase = DsmlStreamPhase::InCalls;
                            }
                            continue;
                        }
                        if is_done {
                            // Never synthesize closing "}" on truncated invoke: leave JSON
                            // unparseable so clients never execute partial tool arguments.
                            out.push(StreamEvent::ToolEnd { index });
                            self.truncated_tool_call = true;
                            self.buf.clear();
                            self.phase = DsmlStreamPhase::Prose;
                            break;
                        }
                        if pp > 0 {
                            self.buf.drain(..pp);
                        }
                        break;
                    }

                    if is_done {
                        out.push(StreamEvent::ToolEnd { index });
                        self.truncated_tool_call = true;
                        self.buf.clear();
                        self.phase = DsmlStreamPhase::Prose;
                        break;
                    }
                    let hb = suffix_prefix_holdback(&self.buf, PARAM_PREFIX)
                        .max(suffix_prefix_holdback(&self.buf, INVOKE_CLOSE))
                        .max(suffix_prefix_holdback(&self.buf, CALLS_CLOSE));
                    let drop_len =
                        char_boundary_floor(&self.buf, self.buf.len().saturating_sub(hb));
                    if drop_len > 0 {
                        self.buf.drain(..drop_len);
                    }
                    break;
                }

                DsmlStreamPhase::InStringParam { index, param_count } => {
                    if let Some(pos) = self.buf.find(PARAM_CLOSE) {
                        let mut delta = String::with_capacity(pos + 8);
                        crate::push_json_escaped(&mut delta, &self.buf[..pos]);
                        delta.push('"');
                        push_coalesced_event(
                            out,
                            StreamEvent::ToolArgsDelta {
                                index,
                                json_delta: delta,
                            },
                        );
                        self.buf.drain(..pos + PARAM_CLOSE.len());
                        self.phase = DsmlStreamPhase::InInvoke { index, param_count };
                        continue;
                    }
                    if is_done {
                        // Do not synthesize closing quote or "}": keep JSON unparseable so
                        // clients never execute a truncated string parameter.
                        out.push(StreamEvent::ToolEnd { index });
                        self.truncated_tool_call = true;
                        self.buf.clear();
                        self.phase = DsmlStreamPhase::Prose;
                        break;
                    }
                    let hb = suffix_prefix_holdback(&self.buf, PARAM_CLOSE);
                    let cut = char_boundary_floor(&self.buf, self.buf.len().saturating_sub(hb));
                    if cut > 0 {
                        let mut delta = String::with_capacity(cut + 8);
                        crate::push_json_escaped(&mut delta, &self.buf[..cut]);
                        push_coalesced_event(
                            out,
                            StreamEvent::ToolArgsDelta {
                                index,
                                json_delta: delta,
                            },
                        );
                        self.buf.drain(..cut);
                    }
                    break;
                }

                DsmlStreamPhase::InRawParam { .. } => {
                    let DsmlStreamPhase::InRawParam {
                        index,
                        param_count,
                        mut key_prefix,
                        mut raw_value,
                    } = std::mem::replace(&mut self.phase, DsmlStreamPhase::Prose)
                    else {
                        unreachable!()
                    };

                    if let Some(pos) = self.buf.find(PARAM_CLOSE) {
                        raw_value.push_str(&self.buf[..pos]);
                        self.buf.drain(..pos + PARAM_CLOSE.len());
                        key_prefix.push_str(&format_non_string(&raw_value));
                        push_coalesced_event(
                            out,
                            StreamEvent::ToolArgsDelta {
                                index,
                                json_delta: key_prefix,
                            },
                        );
                        self.phase = DsmlStreamPhase::InInvoke { index, param_count };
                        continue;
                    }
                    if is_done {
                        // Do not flush a partial raw value or synthesize "}": keep JSON
                        // unparseable so clients never execute a truncated tool call.
                        self.buf.clear();
                        out.push(StreamEvent::ToolEnd { index });
                        self.truncated_tool_call = true;
                        self.phase = DsmlStreamPhase::Prose;
                        break;
                    }
                    let hb = suffix_prefix_holdback(&self.buf, PARAM_CLOSE);
                    let cut = char_boundary_floor(&self.buf, self.buf.len().saturating_sub(hb));
                    if cut > 0 {
                        raw_value.push_str(&self.buf[..cut]);
                        self.buf.drain(..cut);
                    }
                    self.phase = DsmlStreamPhase::InRawParam {
                        index,
                        param_count,
                        key_prefix,
                        raw_value,
                    };
                    break;
                }
            }
        }
    }
}

/// Incremental streaming parser using the exact same `<think>` + `<｜DSML｜ calls>` scope rules.
#[derive(Default)]
#[allow(dead_code)]
pub struct StreamingDsmlParser {
    buf: String,
    emitted_calls: usize,
    thinking_prefilled: bool,
}

#[allow(dead_code)]
impl StreamingDsmlParser {
    pub fn with_thinking(thinking_prefilled: bool) -> Self {
        Self {
            buf: String::new(),
            emitted_calls: 0,
            thinking_prefilled,
        }
    }

    pub fn push_chunk(&mut self, delta: &str) -> Vec<ToolCall> {
        self.buf.push_str(delta);
        let parsed = parse_dsml_completion_with_think(&self.buf, self.thinking_prefilled);
        if parsed.tool_calls.len() > self.emitted_calls {
            let newly_closed = parsed.tool_calls[self.emitted_calls..].to_vec();
            self.emitted_calls = parsed.tool_calls.len();
            newly_closed
        } else {
            Vec::new()
        }
    }

    pub fn finish(&self) -> ParsedCompletion {
        parse_dsml_completion_with_think(&self.buf, self.thinking_prefilled)
    }
}
