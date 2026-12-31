//! AES-256-GCM field codec and legacy XOR reader, kept separate from schema traversal.
use super::{
    SecretError,
    SecretErrorKind::{DecryptFailed, KeyMissing, MalformedCiphertext, StoreUnavailable},
    INVALID, PREFIX, UNAVAILABLE,
};
use crate::keychain::{normalize_project, CredentialStore};
use aes_gcm::{
    aead::{Aead, Payload},
    Aes256Gcm, KeyInit, Nonce,
};
use base64::{engine::general_purpose::STANDARD, Engine};
use getrandom::getrandom;
use serde_json::{
    from_str as parse_json, Value,
    Value::{Array, Object, String as JsonString},
};
use std::collections::HashSet;
use std::sync::Mutex;
use CipherSlot::{Failed, Loaded, Unloaded};

const SEALED_EXEC_BLOCKED_MSG: &str = "任务或前置动作包含未解密的锁定密文，当前账户无法直接执行";

static KEY_LOCK: Mutex<()> = Mutex::new(());

pub fn has_sealed_prefix(value: &str) -> bool {
    value.starts_with(PREFIX)
}

/// Reject any string containing an undecrypted `enc:v2:` ciphertext at execution boundaries.
pub(crate) fn json_contains_sealed_prefix(value: &Value) -> bool {
    match value {
        JsonString(s) => s.starts_with(PREFIX),
        Array(items) => items.iter().any(json_contains_sealed_prefix),
        Object(map) => map.values().any(json_contains_sealed_prefix),
        _ => false,
    }
}

pub fn reject_sealed_payload(value: &str) -> Result<(), String> {
    if value.starts_with(PREFIX) {
        return Err(SEALED_EXEC_BLOCKED_MSG.to_string());
    }
    if let Ok(parsed) = parse_json(value) {
        if json_contains_sealed_prefix(&parsed) {
            return Err(SEALED_EXEC_BLOCKED_MSG.to_string());
        }
    }
    Ok(())
}

/// 旧版加密算法：Base64(XOR(utf8, key))。仅用于迁移读取，禁止用于新写入。
pub(crate) fn decrypt_legacy_secret(encrypted: &str, key: &str) -> Result<String, String> {
    if encrypted.is_empty() {
        return Ok(String::new());
    }
    let decoded = STANDARD
        .decode(encrypted.as_bytes())
        .map_err(|e| format!("旧版 CDK/PAT 密文不是合法 Base64：{e}"))?;
    let key_bytes = key.as_bytes();
    if key_bytes.is_empty() {
        return Err("旧版加密密钥为空".to_string());
    }
    let plain: Vec<u8> = decoded
        .iter()
        .enumerate()
        .map(|(i, byte)| byte ^ key_bytes[i % key_bytes.len()])
        .collect();
    String::from_utf8(plain).map_err(|_| "旧版 CDK/PAT 解密结果不是合法 UTF-8".to_string())
}

pub(super) fn legacy_key(prefix: &str, project: &str) -> String {
    if project.is_empty() {
        prefix.to_owned()
    } else {
        format!("{prefix}-{project}")
    }
}

fn load_cipher(
    store: &dyn CredentialStore,
    project: &str,
    create: bool,
) -> Result<Aes256Gcm, SecretError> {
    let _guard = KEY_LOCK
        .lock()
        .map_err(|_| SecretError::new(StoreUnavailable, UNAVAILABLE))?;
    let account = format!("config-v2:{}", normalize_project(project));
    let encoded = match store
        .get(&account)
        .map_err(|e| SecretError::new(StoreUnavailable, e))?
    {
        Some(key) => key,
        None if create => {
            let mut key = [0u8; 32];
            getrandom(&mut key)
                .map_err(|_| SecretError::new(StoreUnavailable, "无法生成配置密钥"))?;
            let encoded = STANDARD.encode(key);
            store
                .set(&account, &encoded)
                .map_err(|e| SecretError::new(StoreUnavailable, e))?;
            let readback = store
                .get(&account)
                .map_err(|e| SecretError::new(StoreUnavailable, e))?;
            if readback.as_ref() != Some(&encoded) {
                return Err(SecretError::new(
                    StoreUnavailable,
                    "系统凭据库密钥回读校验失败",
                ));
            }
            encoded
        }
        None => return Err(SecretError::new(KeyMissing, UNAVAILABLE)),
    };
    let key = STANDARD
        .decode(encoded)
        .map_err(|_| SecretError::new(StoreUnavailable, UNAVAILABLE))?;
    Aes256Gcm::new_from_slice(&key).map_err(|_| SecretError::new(StoreUnavailable, UNAVAILABLE))
}

#[derive(Clone, Copy, PartialEq)]
pub enum Operation {
    Open,
    Seal,
    // CDK/PAT updates receive the original on-disk snapshot, not a desktop form.
    MigrateStored,
}

pub(super) enum CipherSlot {
    Unloaded,
    // Aes256Gcm 体积较大，装箱避免枚举整体膨胀（clippy::large_enum_variant）。
    Loaded(Box<Aes256Gcm>),
    Failed(SecretError),
}

pub(super) struct ConfigCipher<'a> {
    store: &'a dyn CredentialStore,
    pub(super) project: &'a str,
    pub(super) cipher: CipherSlot,
    pub(super) operation: Operation,
    pub(super) skip_paths: &'a HashSet<String>,
    pub(super) forbid_new_encryption: bool,
}

impl<'a> ConfigCipher<'a> {
    pub(super) fn new(
        store: &'a dyn CredentialStore,
        project: &'a str,
        operation: Operation,
        skip_paths: &'a HashSet<String>,
        forbid_new_encryption: bool,
    ) -> Self {
        Self::with_cipher_slot(
            store,
            project,
            operation,
            skip_paths,
            forbid_new_encryption,
            Unloaded,
        )
    }

    pub(super) fn with_cipher_slot(
        store: &'a dyn CredentialStore,
        project: &'a str,
        operation: Operation,
        skip_paths: &'a HashSet<String>,
        forbid_new_encryption: bool,
        cipher: CipherSlot,
    ) -> Self {
        Self {
            store,
            project,
            cipher,
            operation,
            skip_paths,
            forbid_new_encryption,
        }
    }

    fn ensure_cipher(&mut self, create: bool) -> Result<&Aes256Gcm, SecretError> {
        let should_load = match &self.cipher {
            Unloaded => true,
            Failed(err) if create && err.kind == KeyMissing => true,
            _ => false,
        };
        if should_load {
            match load_cipher(self.store, self.project, create) {
                Ok(c) => self.cipher = Loaded(Box::new(c)),
                Err(e) => self.cipher = Failed(e),
            }
        }
        match &self.cipher {
            Loaded(c) => Ok(c.as_ref()),
            Failed(e) => Err(e.clone()),
            Unloaded => unreachable!(),
        }
    }

    pub(super) fn decrypt_v2(&mut self, text: &str, context: &str) -> Result<String, SecretError> {
        let Some(encoded) = text.strip_prefix(PREFIX) else {
            return Err(SecretError::new(MalformedCiphertext, INVALID));
        };
        let data = STANDARD
            .decode(encoded)
            .map_err(|_| SecretError::new(MalformedCiphertext, INVALID))?;
        if data.len() < 28 {
            return Err(SecretError::new(MalformedCiphertext, INVALID));
        }
        let cipher = self.ensure_cipher(false)?;
        let (nonce, msg) = data
            .split_at_checked(12)
            .ok_or_else(|| SecretError::new(MalformedCiphertext, INVALID))?;
        let plain = cipher
            .decrypt(
                Nonce::from_slice(nonce),
                Payload {
                    msg,
                    aad: context.as_bytes(),
                },
            )
            .map_err(|_| SecretError::new(DecryptFailed, INVALID))?;
        String::from_utf8(plain).map_err(|_| SecretError::new(DecryptFailed, INVALID))
    }

    pub(super) fn field(
        &mut self,
        value: &mut Value,
        context: &str,
        path: &str,
    ) -> Result<(), SecretError> {
        if self.skip_paths.contains(path) {
            return Ok(());
        }
        let Some(text) = value.as_str().filter(|s| !s.is_empty()) else {
            return Ok(());
        };
        let is_v2 = text.starts_with(PREFIX);
        if self.operation == Operation::Open && !is_v2 {
            return Ok(());
        }
        if is_v2 {
            let plain = self.decrypt_v2(text, context)?;
            if self.operation == Operation::Open {
                *value = JsonString(plain);
            }
        } else {
            if self.forbid_new_encryption {
                return Err(SecretError::mixed_key_rejected());
            }
            let cipher = self.ensure_cipher(true)?;
            let mut nonce = [0u8; 12];
            getrandom(&mut nonce)
                .map_err(|_| SecretError::new(StoreUnavailable, "无法生成配置随机数"))?;
            let encrypted = cipher
                .encrypt(
                    Nonce::from_slice(&nonce),
                    Payload {
                        msg: text.as_bytes(),
                        aad: context.as_bytes(),
                    },
                )
                .map_err(|_| SecretError::new(StoreUnavailable, "配置加密失败"))?;
            let mut data = nonce.to_vec();
            data.extend(encrypted);
            *value = JsonString(format!("{PREFIX}{}", STANDARD.encode(data)));
        }
        Ok(())
    }
}
