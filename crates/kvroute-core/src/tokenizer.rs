//! Tokenization, chat-template canonicalization, chained block hashing, and parity canaries.

use crate::types::{BlockHash, ChatTemplate, CoreError};
use sha2::{Digest, Sha256};
use std::path::Path;
use std::sync::Arc;
use xxhash_rust::xxh3::xxh3_64;

/// Deterministic 5-prompt canary suite for verifying `/tokenize` parity against `vLLM`/`SGLang`.
pub const CANARY_PROMPTS: [&str; 5] = [
    "Summarize the following quarterly infrastructure latency report in two concise bullet points.",
    r#"{"tool":"get_cluster_status","arguments":{"region":"us-east-1","include_gpu_metrics":true}}"#,
    "Unicode & CJK check: 日本語トークン化とKVキャッシュ整合性テスト — café naïve résumé.",
    "Whitespace edge cases:\n\n  leading   spaces\tand\ttabs\r\n   trailing  ",
    "<|im_start|>system\nYou are a strict JSON assistant.<|im_end|>\n<|im_start|>user\nPing<|im_end|>\n",
];

/// Single chat message used for prompt canonicalization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessage {
    /// `OpenAI` role (`system`, `user`, `assistant`, `tool`).
    pub role: String,
    /// Rendered text content.
    pub content: String,
}

/// Stable 256-bit fingerprint identifying `(tokenizer, chat_template, kv_block_size)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TokenizerFingerprint(pub [u8; 32]);

impl TokenizerFingerprint {
    /// Return a deterministic 64-bit seed derived from the full SHA-256 fingerprint.
    pub fn seed_u64(self) -> u64 {
        xxh3_64(&self.0)
    }
}

/// Result of comparing local tokenization against a backend replica's `/tokenize` output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParityCheckReport {
    /// True if every canary prompt matched 100% identically.
    pub matched: bool,
    /// Index of the first failing canary prompt (`0..CANARY_PROMPTS.len()`).
    pub failed_canary_index: Option<usize>,
    /// Index of the first diverging token ID inside that canary prompt.
    pub first_diverging_token_index: Option<usize>,
    /// Local token ID at the first divergence (if present).
    pub local_token: Option<u32>,
    /// Remote replica token ID at the first divergence (if present).
    pub remote_token: Option<u32>,
}

/// Compare local vs. remote canary token sequences and report the exact first mismatch.
pub fn compare_canary_sequences(local: &[Vec<u32>], remote: &[Vec<u32>]) -> ParityCheckReport {
    if local.len() != remote.len() {
        return ParityCheckReport {
            matched: false,
            failed_canary_index: Some(local.len().min(remote.len())),
            first_diverging_token_index: Some(0),
            local_token: None,
            remote_token: None,
        };
    }
    for (ci, (l_seq, r_seq)) in local.iter().zip(remote.iter()).enumerate() {
        let min_len = l_seq.len().min(r_seq.len());
        for ti in 0..min_len {
            if l_seq[ti] != r_seq[ti] {
                return ParityCheckReport {
                    matched: false,
                    failed_canary_index: Some(ci),
                    first_diverging_token_index: Some(ti),
                    local_token: Some(l_seq[ti]),
                    remote_token: Some(r_seq[ti]),
                };
            }
        }
        if l_seq.len() != r_seq.len() {
            return ParityCheckReport {
                matched: false,
                failed_canary_index: Some(ci),
                first_diverging_token_index: Some(min_len),
                local_token: l_seq.get(min_len).copied(),
                remote_token: r_seq.get(min_len).copied(),
            };
        }
    }
    ParityCheckReport {
        matched: true,
        failed_canary_index: None,
        first_diverging_token_index: None,
        local_token: None,
        remote_token: None,
    }
}

/// Render chat messages into a canonical prompt string matching the backend model family.
pub fn render_chat_template(messages: &[ChatMessage], template: ChatTemplate) -> String {
    let mut out = String::with_capacity(messages.len().saturating_mul(64));
    match template {
        ChatTemplate::Chatml => {
            for m in messages {
                out.push_str("<|im_start|>");
                out.push_str(&m.role);
                out.push('\n');
                out.push_str(&m.content);
                out.push_str("<|im_end|>\n");
            }
            out.push_str("<|im_start|>assistant\n");
        }
        ChatTemplate::Llama3 => {
            out.push_str("<|begin_of_text|>");
            for m in messages {
                out.push_str("<|start_header_id|>");
                out.push_str(&m.role);
                out.push_str("<|end_header_id|>\n\n");
                out.push_str(&m.content);
                out.push_str("<|eot_id|>");
            }
            out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
        }
        ChatTemplate::Raw => {
            for (idx, m) in messages.iter().enumerate() {
                if idx > 0 {
                    out.push('\n');
                }
                out.push_str(&m.role);
                out.push_str(": ");
                out.push_str(&m.content);
            }
        }
    }
    out
}

/// Partition token IDs into full blocks of `block_size` and compute chained `XXH3_64` hashes.
///
/// Matches `vLLM` Automatic Prefix Caching block-alignment semantics:
/// `h_0 = seed(fingerprint)`, `h_j = XXH3_64(h_{j-1} || block_j)`.
pub fn hash_token_blocks(
    fingerprint: TokenizerFingerprint,
    token_ids: &[u32],
    block_size: usize,
) -> Vec<BlockHash> {
    if block_size == 0 || token_ids.len() < block_size {
        return Vec::new();
    }
    let num_blocks = token_ids.len() / block_size;
    let mut out = Vec::with_capacity(num_blocks);
    let mut prev = fingerprint.seed_u64();
    let mut buf = Vec::with_capacity(8 + block_size * 4);

    for chunk in token_ids.chunks_exact(block_size) {
        buf.clear();
        buf.extend_from_slice(&prev.to_le_bytes());
        for &tok in chunk {
            buf.extend_from_slice(&tok.to_le_bytes());
        }
        let h = xxh3_64(&buf);
        out.push(BlockHash(h));
        prev = h;
    }
    out
}

/// Tokenizer engine backed either by a Hugging Face `tokenizer.json` or a deterministic
/// zero-dependency fallback tokenizer for local simulation and testing.
#[derive(Clone)]
pub struct PromptTokenizer {
    inner: TokenizerBackend,
    chat_template: ChatTemplate,
    kv_block_size: usize,
    fingerprint: TokenizerFingerprint,
}

#[derive(Clone)]
enum TokenizerBackend {
    HuggingFace(Arc<tokenizers::Tokenizer>),
    DeterministicFallback,
}

impl std::fmt::Debug for PromptTokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let kind = match &self.inner {
            TokenizerBackend::HuggingFace(_) => "HuggingFace",
            TokenizerBackend::DeterministicFallback => "DeterministicFallback",
        };
        f.debug_struct("PromptTokenizer")
            .field("backend", &kind)
            .field("chat_template", &self.chat_template)
            .field("kv_block_size", &self.kv_block_size)
            .field("fingerprint", &self.fingerprint)
            .finish()
    }
}

impl PromptTokenizer {
    /// Load a native Rust Hugging Face `tokenizer.json` file.
    pub fn from_file(
        path: impl AsRef<Path>,
        chat_template: ChatTemplate,
        kv_block_size: usize,
    ) -> Result<Self, CoreError> {
        if kv_block_size == 0 {
            return Err(CoreError::InvalidParam(
                "kv_block_size must be > 0".to_string(),
            ));
        }
        let raw_bytes = std::fs::read(path.as_ref())
            .map_err(|e| CoreError::Tokenizer(format!("failed to read tokenizer file: {e}")))?;
        let tok = tokenizers::Tokenizer::from_bytes(&raw_bytes)
            .map_err(|e| CoreError::Tokenizer(format!("failed to parse tokenizer.json: {e}")))?;
        let fingerprint = compute_fingerprint(&raw_bytes, chat_template, kv_block_size);
        Ok(Self {
            inner: TokenizerBackend::HuggingFace(Arc::new(tok)),
            chat_template,
            kv_block_size,
            fingerprint,
        })
    }

    /// Construct a deterministic subword-chunk fallback tokenizer (zero external files needed).
    pub fn deterministic_fallback(chat_template: ChatTemplate, kv_block_size: usize) -> Self {
        let safe_block = kv_block_size.max(1);
        let fingerprint = compute_fingerprint(
            b"kvroute-deterministic-fallback-v1",
            chat_template,
            safe_block,
        );
        Self {
            inner: TokenizerBackend::DeterministicFallback,
            chat_template,
            kv_block_size: safe_block,
            fingerprint,
        }
    }

    /// Return this tokenizer's stable fingerprint.
    pub const fn fingerprint(&self) -> TokenizerFingerprint {
        self.fingerprint
    }

    /// Return configured KV block size in tokens.
    pub const fn kv_block_size(&self) -> usize {
        self.kv_block_size
    }

    /// Encode raw text into deterministic token IDs.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, CoreError> {
        match &self.inner {
            TokenizerBackend::HuggingFace(tok) => {
                let enc = tok
                    .encode(text, false)
                    .map_err(|e| CoreError::Tokenizer(format!("encode failed: {e}")))?;
                Ok(enc.get_ids().to_vec())
            }
            TokenizerBackend::DeterministicFallback => Ok(fallback_tokenize(text)),
        }
    }

    /// Canonicalize chat messages, tokenize, and return `(total_tokens, block_hashes)`.
    pub fn encode_chat_blocks(
        &self,
        messages: &[ChatMessage],
    ) -> Result<(u32, Vec<BlockHash>), CoreError> {
        let rendered = render_chat_template(messages, self.chat_template);
        self.encode_text_blocks(&rendered)
    }

    /// Tokenize raw prompt text and compute chained block hashes.
    pub fn encode_text_blocks(&self, text: &str) -> Result<(u32, Vec<BlockHash>), CoreError> {
        let ids = self.encode(text)?;
        let len = u32::try_from(ids.len()).unwrap_or(u32::MAX);
        let hashes = hash_token_blocks(self.fingerprint, &ids, self.kv_block_size);
        Ok((len, hashes))
    }

    /// Encode all 5 built-in parity canary prompts locally.
    pub fn encode_canaries(&self) -> Result<Vec<Vec<u32>>, CoreError> {
        CANARY_PROMPTS.iter().map(|p| self.encode(p)).collect()
    }
}

fn compute_fingerprint(
    tokenizer_bytes: &[u8],
    chat_template: ChatTemplate,
    kv_block_size: usize,
) -> TokenizerFingerprint {
    let mut hasher = Sha256::new();
    hasher.update(tokenizer_bytes);
    hasher.update([match chat_template {
        ChatTemplate::Chatml => 1_u8,
        ChatTemplate::Llama3 => 2_u8,
        ChatTemplate::Raw => 3_u8,
    }]);
    hasher.update((kv_block_size as u64).to_le_bytes());
    let digest = hasher.finalize();
    let mut out = [0_u8; 32];
    out.copy_from_slice(&digest);
    TokenizerFingerprint(out)
}

/// Deterministic ~4-byte/wordpiece-like fallback tokenizer so prefix overlaps behave realistically
/// in local Mac simulation without requiring external Hugging Face downloads.
fn fallback_tokenize(text: &str) -> Vec<u32> {
    if text.is_empty() {
        return Vec::new();
    }
    let bytes = text.as_bytes();
    let mut tokens = Vec::with_capacity(bytes.len() / 4 + 1);
    let mut i = 0;
    while i < bytes.len() {
        let start = i;
        // Advance up to 4 bytes or until whitespace boundary for realistic subword chunks
        let limit = (start + 4).min(bytes.len());
        i += 1;
        while i < limit && !bytes[i].is_ascii_whitespace() && !bytes[start].is_ascii_whitespace() {
            i += 1;
        }
        let h = xxh3_64(&bytes[start..i]);
        tokens.push((h & 0x0001_FFFF) as u32);
    }
    tokens
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn chained_block_hash_detects_single_token_divergence() {
        let tok = PromptTokenizer::deterministic_fallback(ChatTemplate::Chatml, 16);
        let fp = tok.fingerprint();
        let a: Vec<u32> = (0..48).collect();
        let mut b = a.clone();
        b[20] = 9999; // diverges in block 1 (tokens 16..32)

        let ha = hash_token_blocks(fp, &a, 16);
        let hb = hash_token_blocks(fp, &b, 16);
        assert_eq!(ha.len(), 3);
        assert_eq!(ha[0], hb[0]); // block 0 matches
        assert_ne!(ha[1], hb[1]); // block 1 diverges
        assert_ne!(ha[2], hb[2]); // chained block 2 also diverges
    }

    #[test]
    fn parity_canary_diff_identifies_exact_mismatch_index() {
        let tok = PromptTokenizer::deterministic_fallback(ChatTemplate::Raw, 16);
        let local = tok.encode_canaries().unwrap();
        let mut remote = local.clone();
        assert!(compare_canary_sequences(&local, &remote).matched);

        remote[2][1] = remote[2][1].wrapping_add(7);
        let report = compare_canary_sequences(&local, &remote);
        assert!(!report.matched);
        assert_eq!(report.failed_canary_index, Some(2));
        assert_eq!(report.first_diverging_token_index, Some(1));
    }
}
