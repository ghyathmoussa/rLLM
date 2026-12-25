//! Reasoning-content parsers.
//!
//! Some chat models emit an internal "thinking" section before their actual
//! answer, usually delimited by `<think>...</think>` (DeepSeek-R1, Qwen3,
//! QwQ) or by a pair of fixed marker phrases (IBM Granite 3.x). OpenAI's API
//! surfaces that section as a separate `reasoning_content` field rather than
//! mixing it into `content`, which is what every parser here produces.
//!
//! Mistral uses the same streaming state machine with [THINK] tags.
//! ## Streaming note
//! vLLM's `<think>`-tag parsers treat text with *no* end tag as reasoning
//! that keeps accumulating forever (on the theory that a model mid-thought
//! just hasn't finished). This module takes the safer stance for an
//! unbounded request: if no start tag appears at all, everything is
//! ordinary `content`. A start tag with no end tag (e.g. truncated by
//! `max_tokens`) is still reported as reasoning, matching vLLM — the
//! trailing partial content is simply dropped, as there is no sentinel to
//! conclude it answers anything.

use std::fmt;

/// Extracted reasoning/content split of a complete (non-streaming) response.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ParsedReasoning {
    pub reasoning_content: Option<String>,
    pub content: Option<String>,
}

/// One incremental update to emit in a streaming response.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ReasoningDelta {
    pub reasoning_content: Option<String>,
    pub content: Option<String>,
}

/// Parses model output into `reasoning_content` and `content`.
///
/// Implementations are pure text transforms over the *detokenized* text;
/// they never see token IDs, so they work uniformly across tokenizers.
pub trait ReasoningParser: Send + Sync {
    /// Splits a complete response.
    fn parse(&self, text: &str) -> ParsedReasoning;

    /// Incremental state for one streaming request.
    fn new_stream_state(&self) -> Box<dyn ReasoningStreamState>;

    /// Literal tags that bracket reasoning and can therefore be enforced by
    /// the sampler at token boundaries. Other parser formats return `None`.
    fn budget_tags(&self) -> Option<(&'static str, &'static str)> {
        None
    }
}

/// Per-request streaming state. Each call receives the next decoded delta
/// text and the full text accumulated so far (including this delta).
pub trait ReasoningStreamState: Send {
    fn push(&mut self, delta_text: &str, accumulated_text: &str) -> ReasoningDelta;
}

/// Looks up a parser by its vLLM-compatible `--reasoning-parser` name.
pub fn parser_by_name(name: &str) -> Option<Box<dyn ReasoningParser>> {
    match name {
        "deepseek_r1" | "qwen3" | "qwq" => Some(Box::new(ThinkTagParser(THINK_START, THINK_END))),
        "mistral" => Some(Box::new(ThinkTagParser("[THINK]", "[/THINK]"))),
        "granite" => Some(Box::new(GraniteParser)),
        _ => None,
    }
}

/// Names accepted by [`parser_by_name`], for CLI validation/help text.
pub const PARSER_NAMES: &[&str] = &["deepseek_r1", "qwen3", "qwq", "granite", "mistral"];

// ── `<think>...</think>` tag parser ─────────────────────────────────────

const THINK_START: &str = "<think>";
const THINK_END: &str = "</think>";

/// Shared by DeepSeek-R1, Qwen3, and QwQ: a `<think>...</think>` block,
/// optionally preceded by the model's own `enable_thinking`/prompt-level
/// decision to skip thinking entirely (in which case there is no start tag
/// at all, and the output is ordinary content).
struct ThinkTagParser(&'static str, &'static str);

impl ReasoningParser for ThinkTagParser {
    fn parse(&self, text: &str) -> ParsedReasoning {
        // The start tag must be a prefix, not just appear somewhere in the
        // text — otherwise a model quoting the literal tag in its answer
        // would misfire as reasoning.
        let Some(after_start) = text.strip_prefix(self.0) else {
            return ParsedReasoning { reasoning_content: None, content: non_empty(text) };
        };
        match after_start.find(self.1) {
            Some(end) => {
                let reasoning = &after_start[..end];
                let rest = &after_start[end + self.1.len()..];
                ParsedReasoning {
                    reasoning_content: non_empty(reasoning.trim()),
                    content: non_empty(rest.trim_start()),
                }
            }
            // Truncated mid-thought (e.g. hit max_tokens): everything after
            // the start tag is reasoning, with no content.
            None => ParsedReasoning { reasoning_content: non_empty(after_start), content: None },
        }
    }

    fn new_stream_state(&self) -> Box<dyn ReasoningStreamState> {
        Box::new(ThinkTagStreamState { start: self.0, end: self.1, ..Default::default() })
    }

    fn budget_tags(&self) -> Option<(&'static str, &'static str)> {
        Some((self.0, self.1))
    }
}

/// Tracks, by byte offset into the full accumulated text, how much has
/// already been classified and emitted — the same strategy
/// [`GraniteStreamState`] uses, needed here too because `</think>` can span
/// more than one streaming delta, so a single delta can never be decided on
/// its own.
#[derive(Default)]
struct ThinkTagStreamState {
    start: &'static str,
    end: &'static str,
    /// `None` until enough text has accumulated to rule the `<think>`
    /// prefix in or out.
    started: Option<bool>,
    /// Once started, whether `</think>` has already been found.
    ended: bool,
    /// Bytes of `accumulated_text` already classified and emitted.
    emitted: usize,
}

impl ReasoningStreamState for ThinkTagStreamState {
    fn push(&mut self, _delta_text: &str, accumulated_text: &str) -> ReasoningDelta {
        if self.started.is_none() {
            // Hold back until the accumulated text is long enough to rule
            // the start tag in or out, so a `<think>` tag split across
            // several small deltas is still recognized.
            if accumulated_text.len() < self.start.len() && self.start.starts_with(accumulated_text)
            {
                return ReasoningDelta::default();
            }
            self.started = Some(accumulated_text.starts_with(self.start));
            if self.started == Some(false) {
                // Not thinking: everything held back (and from here on) is
                // plain content.
                let delta =
                    ReasoningDelta { content: non_empty(accumulated_text), ..Default::default() };
                self.emitted = accumulated_text.len();
                return delta;
            }
            // Thinking: the start tag itself is consumed, not emitted.
            self.emitted = self.start.len();
        }
        if self.started == Some(false) || self.ended {
            let delta = ReasoningDelta {
                content: non_empty(&accumulated_text[self.emitted..]),
                ..Default::default()
            };
            self.emitted = accumulated_text.len();
            return delta;
        }
        // Thinking, not yet ended: search the unclassified tail for
        // `</think>`, which may only complete on a later call.
        let unclassified = &accumulated_text[self.emitted..];
        match unclassified.find(self.end) {
            Some(rel_end) => {
                let end = self.emitted + rel_end;
                let reasoning = &accumulated_text[self.emitted..end];
                let content = &accumulated_text[end + self.end.len()..];
                self.ended = true;
                self.emitted = accumulated_text.len();
                ReasoningDelta {
                    reasoning_content: non_empty(reasoning),
                    content: non_empty(content),
                }
            }
            None => {
                // Hold back a suffix that could still grow into `</think>`.
                let safe_len = self.emitted + longest_non_suffix_match(unclassified, &[self.end]);
                let delta = ReasoningDelta {
                    reasoning_content: non_empty(&accumulated_text[self.emitted..safe_len]),
                    ..Default::default()
                };
                self.emitted = safe_len;
                delta
            }
        }
    }
}

// ── Granite plain-text marker parser ────────────────────────────────────

/// IBM Granite 3.x: no special tokens, two literal marker phrases instead
/// (`Here is my thought process:` / `Here is my response:`, with the
/// contracted `Here's` form some quantized checkpoints emit).
struct GraniteParser;

const THOUGHT_MARKERS: &[&str] = &["Here is my thought process:", "Here's my thought process:"];
const RESPONSE_MARKERS: &[&str] = &["Here is my response:", "Here's my response:"];

fn find_any<'a>(text: &str, markers: &[&'a str]) -> Option<(usize, &'a str)> {
    markers.iter().filter_map(|&m| text.find(m).map(|i| (i, m))).min_by_key(|&(i, _)| i)
}

impl ReasoningParser for GraniteParser {
    fn parse(&self, text: &str) -> ParsedReasoning {
        let Some((thought_at, thought_marker)) = find_any(text, THOUGHT_MARKERS) else {
            return ParsedReasoning { reasoning_content: None, content: non_empty(text) };
        };
        let after_thought = &text[thought_at + thought_marker.len()..];
        let Some((response_at, response_marker)) = find_any(after_thought, RESPONSE_MARKERS) else {
            // No response marker yet: everything after the thought marker is
            // reasoning (covers truncation by max_tokens, same as `<think>`).
            return ParsedReasoning {
                reasoning_content: non_empty(after_thought.trim()),
                content: None,
            };
        };
        let reasoning = after_thought[..response_at].trim();
        let content = after_thought[response_at + response_marker.len()..].trim_start();
        ParsedReasoning { reasoning_content: non_empty(reasoning), content: non_empty(content) }
    }

    fn new_stream_state(&self) -> Box<dyn ReasoningStreamState> {
        Box::new(GraniteStreamState::default())
    }
}

#[derive(Default)]
struct GraniteStreamState {
    /// Bytes of `accumulated_text` already classified and emitted.
    emitted: usize,
    thought_found: bool,
    response_found: bool,
}

impl ReasoningStreamState for GraniteStreamState {
    fn push(&mut self, _delta_text: &str, accumulated_text: &str) -> ReasoningDelta {
        // Markers are short, fixed phrases, so simplest-correct is to
        // recompute boundaries from the whole accumulated text each step
        // and only emit what is newly decided. Requests are bounded by
        // max_tokens, so this stays cheap in practice.
        //
        // Note: unlike `GraniteParser::parse`, this does not `trim()` text
        // around the markers — once a byte has been flushed in an earlier
        // delta there is no way to retroactively un-send it, so the
        // whitespace immediately touching a marker can appear in a
        // streaming response's reasoning/content split where the
        // non-streaming split has none. This is the same trade-off
        // `ThinkTagStreamState` makes around `<think>`/`</think>`.
        if !self.thought_found {
            let Some((at, marker)) = find_any(accumulated_text, THOUGHT_MARKERS) else {
                // Hold back a suffix that could still become a thought
                // marker once more text arrives, emit the rest as content.
                let safe_len = longest_non_suffix_match(accumulated_text, THOUGHT_MARKERS);
                return self.advance_content(accumulated_text, safe_len);
            };
            // Found: flush content up to the marker, then mark it consumed.
            let before = &accumulated_text[self.emitted..at];
            self.emitted = at + marker.len();
            self.thought_found = true;
            return ReasoningDelta { content: non_empty(before), ..Default::default() };
        }
        if !self.response_found {
            let Some((at, marker)) = find_any(&accumulated_text[self.emitted..], RESPONSE_MARKERS)
                .map(|(rel, m)| (self.emitted + rel, m))
            else {
                let safe_len = self.emitted
                    + longest_non_suffix_match(&accumulated_text[self.emitted..], RESPONSE_MARKERS);
                return self.advance_reasoning(accumulated_text, safe_len);
            };
            let reasoning = &accumulated_text[self.emitted..at];
            let content_start = at + marker.len();
            self.response_found = true;
            // The marker and any content past it may land in the same
            // delta; emit both now instead of waiting for the next push,
            // which would otherwise drop that content.
            let content = &accumulated_text[content_start..];
            self.emitted = accumulated_text.len();
            return ReasoningDelta {
                reasoning_content: non_empty(reasoning),
                content: non_empty(content),
            };
        }
        let content = &accumulated_text[self.emitted..];
        self.emitted = accumulated_text.len();
        ReasoningDelta { content: non_empty(content), ..Default::default() }
    }
}

impl GraniteStreamState {
    fn advance_content(&mut self, text: &str, safe_len: usize) -> ReasoningDelta {
        if safe_len <= self.emitted {
            return ReasoningDelta::default();
        }
        let delta = ReasoningDelta {
            content: non_empty(&text[self.emitted..safe_len]),
            ..Default::default()
        };
        self.emitted = safe_len;
        delta
    }

    fn advance_reasoning(&mut self, text: &str, safe_len: usize) -> ReasoningDelta {
        if safe_len <= self.emitted {
            return ReasoningDelta::default();
        }
        let delta = ReasoningDelta {
            reasoning_content: non_empty(&text[self.emitted..safe_len]),
            ..Default::default()
        };
        self.emitted = safe_len;
        delta
    }
}

/// Longest prefix length of `text` that cannot be the start of any marker's
/// suffix — i.e. it is safe to emit everything up to that length, holding
/// back only a trailing fragment that might still grow into a full marker.
fn longest_non_suffix_match(text: &str, markers: &[&str]) -> usize {
    let max_marker_len = markers.iter().map(|m| m.len()).max().unwrap_or(0);
    let hold_from = text.len().saturating_sub(max_marker_len.saturating_sub(1));
    for start in hold_from..=text.len() {
        let Some(suffix) = text.get(start..) else { continue };
        if markers.iter().any(|m| m.starts_with(suffix)) {
            return start;
        }
    }
    text.len()
}

fn non_empty(s: &str) -> Option<String> {
    if s.is_empty() { None } else { Some(s.to_string()) }
}

impl fmt::Debug for dyn ReasoningParser {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ReasoningParser")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stream_all(parser: &dyn ReasoningParser, chunks: &[&str]) -> Vec<ReasoningDelta> {
        let is_empty = |d: &ReasoningDelta| d.reasoning_content.is_none() && d.content.is_none();
        let mut state = parser.new_stream_state();
        let mut acc = String::new();
        let mut out = Vec::new();
        for chunk in chunks {
            acc.push_str(chunk);
            let delta = state.push(chunk, &acc);
            if !is_empty(&delta) {
                out.push(delta);
            }
        }
        out
    }

    fn join_reasoning(deltas: &[ReasoningDelta]) -> String {
        deltas.iter().filter_map(|d| d.reasoning_content.as_deref()).collect()
    }

    fn join_content(deltas: &[ReasoningDelta]) -> String {
        deltas.iter().filter_map(|d| d.content.as_deref()).collect()
    }

    // ── think-tag: non-streaming ──

    #[test]
    fn think_tag_splits_reasoning_and_content() {
        let p = ThinkTagParser(THINK_START, THINK_END);
        let out = p.parse("<think>hmm, let's see</think>The answer is 4.");
        assert_eq!(out.reasoning_content, Some("hmm, let's see".into()));
        assert_eq!(out.content, Some("The answer is 4.".into()));
    }

    #[test]
    fn think_tag_no_start_tag_is_plain_content() {
        let p = ThinkTagParser(THINK_START, THINK_END);
        let out = p.parse("The answer is 4.");
        assert_eq!(out.reasoning_content, None);
        assert_eq!(out.content, Some("The answer is 4.".into()));
    }

    #[test]
    fn think_tag_truncated_without_end_is_all_reasoning() {
        let p = ThinkTagParser(THINK_START, THINK_END);
        let out = p.parse("<think>still thinking about it");
        assert_eq!(out.reasoning_content, Some("still thinking about it".into()));
        assert_eq!(out.content, None);
    }

    #[test]
    fn think_tag_empty_reasoning_is_none() {
        let p = ThinkTagParser(THINK_START, THINK_END);
        let out = p.parse("<think></think>answer");
        assert_eq!(out.reasoning_content, None);
        assert_eq!(out.content, Some("answer".into()));
    }

    #[test]
    fn think_tag_trims_single_newline_after_close() {
        let p = ThinkTagParser(THINK_START, THINK_END);
        let out = p.parse("<think>x</think>\n\nanswer");
        assert_eq!(out.content, Some("answer".into()));
    }

    // ── think-tag: streaming, byte-by-byte (worst case for boundary splits) ──

    fn bytes(s: &str) -> Vec<&str> {
        // Split on UTF-8 boundaries one byte-run at a time to stress partial
        // tag matches without producing invalid &str slices.
        let mut out = Vec::new();
        let mut rest = s;
        while !rest.is_empty() {
            let mut n = 1;
            while !rest.is_char_boundary(n) {
                n += 1;
            }
            let (head, tail) = rest.split_at(n);
            out.push(head);
            rest = tail;
        }
        out
    }

    #[test]
    fn mistral_streaming() {
        let p = parser_by_name("mistral").unwrap();
        let text = "[THINK]考[/THINK]answer";
        let deltas = stream_all(p.as_ref(), &bytes(text));
        assert_eq!(join_reasoning(&deltas), "考");
        assert_eq!(join_content(&deltas), "answer");
        assert_eq!(p.parse(text).content.as_deref(), Some("answer"));
    }
    #[test]
    fn think_tag_streaming_byte_by_byte_matches_non_streaming() {
        let p = ThinkTagParser(THINK_START, THINK_END);
        let full = "<think>reasoning here</think>final answer";
        let deltas = stream_all(&p, &bytes(full));
        assert_eq!(join_reasoning(&deltas), "reasoning here");
        assert_eq!(join_content(&deltas), "final answer");
    }

    #[test]
    fn think_tag_streaming_without_thinking_is_passthrough() {
        let p = ThinkTagParser(THINK_START, THINK_END);
        let full = "just a normal answer, no thinking";
        let deltas = stream_all(&p, &bytes(full));
        assert_eq!(join_reasoning(&deltas), "");
        assert_eq!(join_content(&deltas), full);
    }

    #[test]
    fn think_tag_streaming_split_mid_start_tag() {
        let p = ThinkTagParser(THINK_START, THINK_END);
        // Split exactly in the middle of "<think>" across two chunks.
        let deltas = stream_all(&p, &["<thi", "nk>abc</think>done"]);
        assert_eq!(join_reasoning(&deltas), "abc");
        assert_eq!(join_content(&deltas), "done");
    }

    #[test]
    fn think_tag_streaming_split_mid_end_tag() {
        let p = ThinkTagParser(THINK_START, THINK_END);
        let deltas = stream_all(&p, &["<think>abc</th", "ink>done"]);
        assert_eq!(join_reasoning(&deltas), "abc");
        assert_eq!(join_content(&deltas), "done");
    }

    #[test]
    fn think_tag_streaming_text_that_looks_like_a_prefix_but_isnt() {
        let p = ThinkTagParser(THINK_START, THINK_END);
        // Starts with "<th" (a prefix of "<think>") but diverges.
        let deltas = stream_all(&p, &["<thought> not a think tag"]);
        assert_eq!(join_reasoning(&deltas), "");
        assert_eq!(join_content(&deltas), "<thought> not a think tag");
    }

    #[test]
    fn think_tag_streaming_end_tag_and_content_in_same_delta() {
        // Everything after the first chunk's "<think>" arrives in one
        // single delta that contains both "</think>" and trailing content —
        // the think-tag analogue of the Granite single-delta case above.
        let p = ThinkTagParser(THINK_START, THINK_END);
        let deltas = stream_all(&p, &["<think>", "abc</think>done"]);
        assert_eq!(join_reasoning(&deltas), "abc");
        assert_eq!(join_content(&deltas), "done");
    }

    #[test]
    fn qwen3_and_qwq_alias_think_tag_parser() {
        for name in ["qwen3", "qwq", "deepseek_r1"] {
            let p = parser_by_name(name).unwrap();
            let out = p.parse("<think>t</think>c");
            assert_eq!(out.reasoning_content, Some("t".into()));
            assert_eq!(out.content, Some("c".into()));
        }
    }

    #[test]
    fn unknown_parser_name_returns_none() {
        assert!(parser_by_name("not-a-real-parser").is_none());
    }

    // ── Granite: non-streaming ──

    #[test]
    fn granite_splits_on_markers() {
        let p = GraniteParser;
        let out = p.parse("Here is my thought process: because X. Here is my response: 42");
        assert_eq!(out.reasoning_content, Some("because X.".into()));
        assert_eq!(out.content, Some("42".into()));
    }

    #[test]
    fn granite_accepts_contracted_markers() {
        let p = GraniteParser;
        let out = p.parse("Here's my thought process: hmm Here's my response: ok");
        assert_eq!(out.reasoning_content, Some("hmm".into()));
        assert_eq!(out.content, Some("ok".into()));
    }

    #[test]
    fn granite_no_markers_is_plain_content() {
        let p = GraniteParser;
        let out = p.parse("just an answer");
        assert_eq!(out.reasoning_content, None);
        assert_eq!(out.content, Some("just an answer".into()));
    }

    #[test]
    fn granite_truncated_before_response_marker_is_all_reasoning() {
        let p = GraniteParser;
        let out = p.parse("Here is my thought process: still going");
        assert_eq!(out.reasoning_content, Some("still going".into()));
        assert_eq!(out.content, None);
    }

    // ── Granite: streaming ──

    #[test]
    fn granite_streaming_byte_by_byte_matches_non_streaming_after_trim() {
        // Streaming cannot retroactively trim whitespace already flushed in
        // an earlier delta (see the comment on `GraniteStreamState::push`),
        // so compare with `.trim()` rather than exact equality.
        let p = GraniteParser;
        let full = "Here is my thought process: because X. Here is my response: 42";
        let deltas = stream_all(&p, &bytes(full));
        assert_eq!(join_reasoning(&deltas).trim(), "because X.");
        assert_eq!(join_content(&deltas).trim(), "42");
    }

    #[test]
    fn granite_streaming_marker_split_across_chunks() {
        let p = GraniteParser;
        let deltas =
            stream_all(&p, &["Here is my thought proc", "ess: X. Here is my respon", "se: 42"]);
        assert_eq!(join_reasoning(&deltas).trim(), "X.");
        assert_eq!(join_content(&deltas).trim(), "42");
    }

    #[test]
    fn granite_streaming_no_thought_marker_is_all_content() {
        let p = GraniteParser;
        let deltas = stream_all(&p, &bytes("a plain answer with no markers at all"));
        assert_eq!(join_reasoning(&deltas), "");
        assert_eq!(join_content(&deltas), "a plain answer with no markers at all");
    }

    #[test]
    fn longest_non_suffix_match_holds_back_partial_marker() {
        // "Here is my th" is a prefix of a thought marker; nothing should be
        // released past the point where a marker could still start.
        let safe = longest_non_suffix_match("xyz Here is my th", THOUGHT_MARKERS);
        assert_eq!(&"xyz Here is my th"[..safe], "xyz ");
    }

    #[test]
    fn longest_non_suffix_match_releases_everything_when_no_overlap() {
        let safe = longest_non_suffix_match("totally unrelated text", THOUGHT_MARKERS);
        assert_eq!(safe, "totally unrelated text".len());
    }
}
