//! Linux Secret Service（org.freedesktop.secrets）实现。
//!
//! 通过 D-Bus 调用 GNOME Keyring / KWallet 等 Secret Service 提供方。
//! 未安装、未启动或未解锁时返回明确错误，绝不回退到文件存储。

use std::collections::{BTreeSet, HashMap};

use zbus::blocking::{Connection, Proxy};
use zbus::zvariant::{OwnedObjectPath, OwnedValue, Value};

const SECRET_SERVICE: &str = "org.freedesktop.secrets";
const SECRET_PATH: &str = "/org/freedesktop/secrets";
const SECRET_IFACE: &str = "org.freedesktop.Secret.Service";
const COLLECTION_IFACE: &str = "org.freedesktop.Secret.Collection";
const ITEM_IFACE: &str = "org.freedesktop.Secret.Item";

fn unavailable(error: impl std::fmt::Display) -> String {
    format!(
        "系统凭据库不可用（Secret Service 调用失败：{error}）。请确认已安装并解锁 GNOME Keyring / KWallet。"
    )
}

fn attributes(service: &str, account: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    map.insert("service".to_string(), service.to_string());
    map.insert("account".to_string(), account.to_string());
    map
}

fn service_attributes(service: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    map.insert("service".to_string(), service.to_string());
    map
}

/// 打开 plain session，返回连接、Service 代理和 session 路径。
///
/// Secret Service 的签名是 `OpenSession(in s algorithm, in v input) ->
/// (out v output, out o result)`：第二个输入必须是 variant，session 路径在
/// 第二个返回值，而不是第一个。
fn open_session() -> Result<(Connection, Proxy<'static>, OwnedObjectPath), String> {
    let connection = Connection::session().map_err(unavailable)?;
    let proxy =
        Proxy::new(&connection, SECRET_SERVICE, SECRET_PATH, SECRET_IFACE).map_err(unavailable)?;

    let (_output, session): (OwnedValue, OwnedObjectPath) = proxy
        .call("OpenSession", &("plain", Value::new("")))
        .map_err(unavailable)?;

    Ok((connection, proxy, session))
}

/// 当前 D-Bus 会话中是否真的有 Secret Service 提供方。
#[cfg(test)]
pub fn is_available() -> bool {
    let Ok(connection) = Connection::session() else {
        return false;
    };
    let Ok(proxy) = Proxy::new(
        &connection,
        "org.freedesktop.DBus",
        "/org/freedesktop/DBus",
        "org.freedesktop.DBus",
    ) else {
        return false;
    };
    let available: bool = proxy
        .call("NameHasOwner", &(SECRET_SERVICE,))
        .unwrap_or(false);
    available
}

/// 默认集合路径。Secret Service 未初始化时返回 `/`。
fn default_collection(proxy: &Proxy<'static>) -> Result<OwnedObjectPath, String> {
    let path: OwnedObjectPath = proxy
        .call("ReadAlias", &("default",))
        .map_err(unavailable)?;
    if path.as_str() == "/" {
        return Err(
            "系统凭据库不可用（Secret Service 尚未初始化默认集合）。请先登录桌面密钥环后重试。"
                .to_string(),
        );
    }
    Ok(path)
}

fn search_item(
    proxy: &Proxy<'static>,
    service: &str,
    account: &str,
) -> Result<Option<OwnedObjectPath>, String> {
    let (unlocked, locked): (Vec<OwnedObjectPath>, Vec<OwnedObjectPath>) = proxy
        .call("SearchItems", &(attributes(service, account),))
        .map_err(unavailable)?;

    if let Some(path) = unlocked.into_iter().next() {
        return Ok(Some(path));
    }
    if !locked.is_empty() {
        return Err("系统凭据库已锁定，无法读取已有凭据。请先解锁桌面密钥环后重试。".to_string());
    }
    Ok(None)
}

pub fn set(service: &str, account: &str, secret: &str) -> Result<(), String> {
    if secret.is_empty() {
        return Err("凭据内容为空，拒绝写入系统凭据库".to_string());
    }

    let (connection, proxy, session) = open_session()?;
    let collection = default_collection(&proxy)?;

    let mut props: HashMap<String, Value<'static>> = HashMap::new();
    props.insert(
        "org.freedesktop.Secret.Item.Label".to_string(),
        Value::new("Obsyc credential"),
    );
    props.insert(
        "org.freedesktop.Secret.Item.Attributes".to_string(),
        Value::new(attributes(service, account)),
    );

    let secret_struct = (
        session,
        Vec::<u8>::new(),
        secret.as_bytes().to_vec(),
        "text/plain".to_string(),
    );

    let collection_proxy = Proxy::new(&connection, SECRET_SERVICE, collection, COLLECTION_IFACE)
        .map_err(unavailable)?;
    let (_item, prompt): (OwnedObjectPath, OwnedObjectPath) = collection_proxy
        .call("CreateItem", &(props, secret_struct, true))
        .map_err(unavailable)?;

    if prompt.as_str() != "/" {
        return Err(
            "系统凭据库需要用户确认（解锁或授权）后才能写入，请解锁桌面密钥环后重试。".to_string(),
        );
    }
    Ok(())
}

pub fn get(service: &str, account: &str) -> Result<Option<String>, String> {
    let (connection, proxy, session) = open_session()?;
    let Some(item) = search_item(&proxy, service, account)? else {
        return Ok(None);
    };

    let item_proxy =
        Proxy::new(&connection, SECRET_SERVICE, item, ITEM_IFACE).map_err(unavailable)?;
    let (_session, _params, bytes, _content_type): (OwnedObjectPath, Vec<u8>, Vec<u8>, String) =
        item_proxy
            .call("GetSecret", &(session,))
            .map_err(unavailable)?;

    String::from_utf8(bytes)
        .map(Some)
        .map_err(|_| "系统凭据库中的凭据不是合法 UTF-8".to_string())
}

pub fn delete(service: &str, account: &str) -> Result<(), String> {
    let (connection, proxy, _session) = open_session()?;
    let (unlocked, locked): (Vec<OwnedObjectPath>, Vec<OwnedObjectPath>) = proxy
        .call("SearchItems", &(attributes(service, account),))
        .map_err(unavailable)?;

    // Secret Service 的删除方法在 Item 接口上，叫 `Delete`（无参数），
    // 不是 Service 接口上的 `DeleteItem(item)`。遍历删除全部 unlocked 匹配项，避免重复项残留。
    for item in unlocked {
        let item_proxy =
            Proxy::new(&connection, SECRET_SERVICE, item, ITEM_IFACE).map_err(unavailable)?;
        let prompt: OwnedObjectPath = item_proxy.call("Delete", &()).map_err(unavailable)?;
        if prompt.as_str() != "/" {
            return Err(
                "系统凭据库需要用户确认（解锁或授权）后才能删除，请解锁桌面密钥环后重试。"
                    .to_string(),
            );
        }
    }

    if !locked.is_empty() {
        return Err(
            "系统凭据库已锁定，无法删除已有凭据。请先解锁桌面密钥环后重试。".to_string(),
        );
    }
    Ok(())
}

pub fn list_accounts(service: &str) -> Result<Vec<String>, String> {
    let (connection, proxy, _session) = open_session()?;
    let (unlocked, locked): (Vec<OwnedObjectPath>, Vec<OwnedObjectPath>) = proxy
        .call("SearchItems", &(service_attributes(service),))
        .map_err(unavailable)?;

    if !locked.is_empty() {
        return Err(
            "系统凭据库已锁定，无法列举或清理已有凭据。请先解锁桌面密钥环后重试。".to_string(),
        );
    }

    let mut accounts = BTreeSet::new();
    for item in unlocked {
        let item_proxy =
            Proxy::new(&connection, SECRET_SERVICE, item, ITEM_IFACE).map_err(unavailable)?;
        let attrs: HashMap<String, String> = item_proxy
            .get_property("Attributes")
            .map_err(unavailable)?;
        if let Some(account) = attrs.get("account") {
            if !account.is_empty() {
                accounts.insert(account.clone());
            }
        }
    }
    Ok(accounts.into_iter().collect())
}
