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
