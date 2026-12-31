use super::read_json;
use regex::{Regex, RegexBuilder};
use serde_json::Value;
use std::{
    collections::{BTreeMap, HashSet},
    io::{self, BufRead, Read, Write},
    path::Path,
};

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct Policy {
    fields: BTreeMap<String, String>,
    text: Vec<(String, String)>,
    host_port: String,
    diagnostic_location: String,
    path: String,
    reason: String,
    window: String,
}

pub(super) struct Filter {
    fields: Vec<(Regex, String)>,
    text: Vec<(Regex, String)>,
    host_port: Regex,
    diagnostic_location: Regex,
    path: Regex,
    reason: Regex,
    window: Regex,
    digits: Regex,
    known: Option<HashSet<String>>,
}

// Keep bytes consumed by the streaming JSON parser so malformed records
// can be replayed through the ordinary line filter without seeking.
struct RecordingReader<'a, R> {
    source: R,
    consumed: &'a mut Vec<u8>,
}

impl<R: Read> Read for RecordingReader<'_, R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.source.read(buf)?;
        self.consumed.extend_from_slice(&buf[..n]);
        Ok(n)
    }
}

impl Filter {
    pub(super) fn new(config: &Path) -> Result<Self, String> {
        if config.is_symlink() {
            return Err("无效配置目录".into());
        }
        let mut ids = HashSet::new();
        let registry = config.join("account_state.json");
        let state = match registry.try_exists() {
            Ok(false) => Some(Value::Null),
            _ => read_json(&registry).ok(),
        };
        if let Some(state) = &state {
            let keys = state["accounts"]
                .as_object()
                .into_iter()
                .flat_map(|m| m.keys().map(String::as_str));
            for key in keys.chain(state["current_uid"].as_str()) {
                let id = key.rsplit(':').next().unwrap_or_default();
                if id.len() >= 6 && id.bytes().all(|c| c.is_ascii_digit()) {
                    ids.insert(id.to_owned());
                }
            }
        } else {
            log::warn!("账号状态不可读，导出时将保守遮盖长数字");
        }
        let policy: Policy = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../src/utils/exportPrivacy.json"
        )))
        .map_err(|_| "无法加载导出脱敏规则")?;
        let compile = |pattern: &str| {
            // The shared policy uses JavaScript's ASCII word boundaries. Scope
            // the flag to the assertion so CJK literals and UTF-8 stay intact.
            let pattern = pattern
                .replace(r"\b", r"(?-u:\b)")
                .replace(r"\B", r"(?-u:\B)");
            RegexBuilder::new(&pattern)
                .case_insensitive(true)
                .build()
                .map_err(|_| "无效的导出脱敏规则".to_owned())
        };
        let fields = policy
            .fields
            .into_iter()
            .map(|(label, p)| Ok((compile(&format!("^(?:{p})$"))?, label)))
            .collect::<Result<_, String>>()?;
        let text = policy
            .text
            .into_iter()
            .map(|(p, label)| Ok((compile(&p)?, label)))
            .collect::<Result<_, String>>()?;
        Ok(Self {
            fields,
            text,
            host_port: compile(&policy.host_port)?,
            diagnostic_location: compile(&policy.diagnostic_location)?,
            path: compile(&policy.path)?,
            reason: compile(&policy.reason)?,
            window: compile(&policy.window)?,
            digits: compile("[0-9]{6,}")?,
            known: state.map(|_| ids),
        })
    }

    fn is_uid(&self, digits: &str) -> bool {
        digits.len() >= 6 && self.known.as_ref().is_none_or(|ids| ids.contains(digits))
    }

    // Use the original field name to classify values. A numeric framework ID
    // must stay numeric even when its digits happen to resemble a player ID.
    fn json(&self, value: &mut Value) {
        match value {
            Value::Object(map) => {
                let original = std::mem::take(map);
                for (key, mut item) in original {
                    if let Some((_, label)) = self.fields.iter().find(|(re, _)| re.is_match(&key)) {
                        item = Value::String(label.clone());
                    } else if !(item.is_u64()
                        && matches!(
                            key.as_str(),
                            "task_id"
                                | "reco_id"
                                | "node_id"
                                | "action_id"
                                | "ctrl_id"
                                | "recognition_id"
                                | "uuid"
                        ))
                    {
                        self.json(&mut item);
                    }
                    let mut name = self.text(&key);
                    if map.contains_key(&name) {
                        let base = name.clone();
                        let mut i = 1;
                        while map.contains_key(&name) {
                            name = format!("{base}_{i}");
                            i += 1;
                        }
                    }
                    map.insert(name, item);
                }
            }
            Value::Array(items) => {
                for item in items {
                    self.json(item);
                }
            }
            Value::String(s) => *s = self.text(s),
            Value::Number(n) if n.is_u64() && self.is_uid(&n.to_string()) => {
                *value = Value::String("[UID]".into())
            }
            _ => {}
        }
    }

    fn text(&self, input: &str) -> String {
        if input.is_empty() {
            return String::new();
        }
        let mut s = input.to_owned();
        for (rule, replacement) in &self.text {
            if let std::borrow::Cow::Owned(clean) = rule.replace_all(&s, replacement.as_str()) {
                s = clean;
            }
        }
        s = self
            .host_port
            .replace_all(&s, |caps: &regex::Captures| {
                if self.diagnostic_location.is_match(&caps[0]) {
                    caps[0].to_owned()
                } else {
                    "[NETWORK]".to_owned()
                }
            })
            .into_owned();
        if !self.known.as_ref().is_some_and(|ids| ids.is_empty()) {
            s = self
                .digits
                .replace_all(&s, |caps: &regex::Captures| {
                    if self.is_uid(&caps[0]) {
                        "[UID]".to_owned()
                    } else {
                        caps[0].to_owned()
                    }
                })
                .into_owned();
        }
        // A quoted path ends at the matching quote. For unquoted paths only
        // resume at a diagnostic boundary, since filenames can contain spaces.
        let mut out = String::new();
        let mut rest = s.as_str();
        while let Some(hit) = self.path.captures(rest) {
            let m = hit.get(0).unwrap();
            let prefix = hit.get(1).or_else(|| hit.get(2)).unwrap();
            out.push_str(&rest[..prefix.end()]);
            out.push_str("[PATH]");
            let tail = &rest[m.end()..];
            let quote = prefix
                .as_str()
                .chars()
                .next()
                .filter(|c| matches!(c, '"' | '\''));
            let end = quote
                .and_then(|q| tail.find(q))
                .or_else(|| self.reason.find(tail).map(|r| r.start()));
            rest = &tail[end.unwrap_or(tail.len())..];
        }
        out.push_str(rest);
        out
    }

    // ObsycFramework embeds JSON after log prefixes such as [req=...].
    // Consume complete values, never splice placeholders into JSON syntax.
    pub(super) fn line(&self, line: &str) -> String {
        // Old clients logged an unrestricted channel ID and channel type.
        // Neither field can safely be reconstructed from free-form text.
        if line.contains("notification_blocked_sealed_secret channel_id=") {
            return "notification_blocked_sealed_secret [REDACTED]".into();
        }
        // Remove quoted window attributes before interpreting JSON in titles.
        let line = self.window.replace_all(line, r#"$1"[WINDOW]""#);
        let mut rest: &str = line.as_ref();
        let mut out = String::new();
        let mut start = 0;
        while let Some(pos) = rest[start..].find(['{', '[']).map(|n| start + n) {
            start = pos + 1;
            let next = rest[start..].trim_start().as_bytes().first();
            if rest.as_bytes()[pos] == b'{' && next != Some(&b'"') {
                continue;
            }
            if rest.as_bytes()[pos] == b'['
                && !(pos == 0 || matches!(next, Some(b'{' | b'"' | b'[')))
            {
                continue;
            }
            let mut stream = serde_json::Deserializer::from_str(&rest[pos..]).into_iter::<Value>();
            if let Some(Ok(mut value)) = stream.next() {
                out.push_str(&self.text(&rest[..pos]));
                self.json(&mut value);
                out.push_str(&value.to_string());
                rest = &rest[pos + stream.byte_offset()..];
                start = 0;
            }
        }
        out.push_str(&self.text(rest));
        out
    }

    pub(super) fn log(&self, mut reader: impl BufRead, mut writer: impl Write) -> io::Result<()> {
        let mut bytes = Vec::new();
        loop {
            bytes.clear();
            if reader
                .by_ref()
                .take(super::MAX_RECORD + 1)
                .read_until(b'\n', &mut bytes)?
                == 0
            {
                return writer.flush();
            }
            if bytes.len() as u64 > super::MAX_RECORD {
                return Err(io::ErrorKind::InvalidData.into());
            }
            if matches!(bytes.trim_ascii(), b"{" | b"[") {
                let mut consumed = Vec::new();
                let remaining = super::MAX_RECORD - bytes.len() as u64;
                let input = bytes.as_slice().chain(RecordingReader {
                    source: reader.by_ref().take(remaining),
                    consumed: &mut consumed,
                });
                match <Value as serde::Deserialize>::deserialize(
                    &mut serde_json::Deserializer::from_reader(input),
                ) {
                    Ok(mut value) => {
                        self.json(&mut value);
                        serde_json::to_writer(&mut writer, &value)?;
                        writeln!(writer)?;
                        for b in *b"\r\n" {
                            if reader.fill_buf()?.first() == Some(&b) {
                                reader.consume(1);
                            }
                        }
                        continue;
                    }
                    Err(e) if e.is_io() => return Err(e.into()),
                    Err(_) => {
                        // Rejoin the rest of the offending line before masking.
                        bytes.extend_from_slice(&consumed);
                        if !bytes.ends_with(b"\n") {
                            reader
                                .by_ref()
                                .take(super::MAX_RECORD + 1 - bytes.len() as u64)
                                .read_until(b'\n', &mut bytes)?;
                        }
                        if bytes.len() as u64 > super::MAX_RECORD {
                            return Err(io::ErrorKind::InvalidData.into());
                        }
                    }
                }
            }
            for line in String::from_utf8_lossy(&bytes).lines() {
                writeln!(writer, "{}", self.line(line))?;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_word_boundaries() {
        let cases: Vec<(String, String)> = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../tests/exportPrivacyBoundary.json"
        )))
        .unwrap();
        let filter = Filter::new(Path::new("missing-data")).unwrap();
        let mut failures = Vec::new();
        for (input, expected) in cases {
            if filter.line(&input) != expected {
                failures.push(input);
            }
        }
        assert!(failures.is_empty(), "mismatched redactions: {failures:?}");
    }
}
