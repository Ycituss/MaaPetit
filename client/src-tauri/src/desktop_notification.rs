use obsyc_notification::desktop::{self, Capability, Desktop, Outcome};
use windows::{
    core::HSTRING,
    Data::Xml::Dom::XmlDocument,
    Win32::System::WinRT::{RoInitialize, RoUninitialize, RO_INIT_MULTITHREADED},
    UI::Notifications::*,
};
use winreg::{enums::HKEY_CURRENT_USER, RegKey};

const ID: &str = "org.obsyc.desktop";
const APP: &str = r"Software\Classes\AppUserModelId\org.obsyc.desktop";
// A portable copy must not carry consent to another Windows account or directory.
const PREFERENCES: &str = r"Software\Obsyc\DesktopNotifications";
struct Windows(String);

fn scope(root: &std::path::Path) -> String {
    use sha2::{Digest, Sha256};
    format!("{:x}", Sha256::digest(root.as_os_str().as_encoded_bytes()))
}

pub fn install() {
    if let Ok(root) = obsyc_storage::get_app_data_dir() {
        let key = scope(&root);
        let enabled = RegKey::predef(HKEY_CURRENT_USER)
            .open_subkey(PREFERENCES)
            .and_then(|preferences| preferences.get_value::<u32, _>(&key))
            .is_ok_and(|flag| flag == 1);
        desktop::install(Windows(key), enabled);
    }
}
#[test]
fn preferences_follow_the_data_directory_without_exposing_the_path() {
    use std::path::Path;
    let key = scope(Path::new(r"C:\便携版"));
    assert_eq!(key.len(), 64);
    assert_ne!(key, scope(Path::new(r"D:\便携版")));
}

// Each worker enters and leaves its own WinRT apartment. A nested capability
// check during Show balances S_FALSE with a second RoUninitialize.
struct Apartment;
impl Apartment {
    fn enter() -> windows::core::Result<Self> {
        unsafe { RoInitialize(RO_INIT_MULTITHREADED)? };
        Ok(Self)
    }
}
impl Drop for Apartment {
    fn drop(&mut self) {
        unsafe { RoUninitialize() };
    }
}

fn notifier() -> windows::core::Result<ToastNotifier> {
    ToastNotificationManager::CreateToastNotifierWithId(&HSTRING::from(ID))
}
impl Desktop for Windows {
    fn capability(&self) -> Capability {
        // The foreground desktop can be Winlogon while this session is locked.
        let Ok(_apartment) = Apartment::enter() else {
            return Capability::Unavailable;
        };
        if RegKey::predef(HKEY_CURRENT_USER).open_subkey(APP).is_err() {
            return Capability::Unregistered;
        }
        match notifier().and_then(|n| n.Setting()) {
            Ok(NotificationSetting::Enabled) => Capability::Ready,
            Ok(
                NotificationSetting::DisabledForApplication
                | NotificationSetting::DisabledForUser
                | NotificationSetting::DisabledByGroupPolicy,
            ) => Capability::Denied,
            Err(e) if e.code().0 == 0x80070490u32 as i32 => Capability::Pending,
            _ => Capability::Unavailable,
        }
    }
    fn register(&self) -> Result<(), &'static str> {
        let root = RegKey::predef(HKEY_CURRENT_USER);
        if root
            .open_subkey(APP)
            .and_then(|k| k.get_value::<String, _>("DisplayName"))
            .is_ok_and(|name| !name.is_empty())
        {
            return Ok(());
        }
        root.create_subkey(APP)
            .and_then(|(key, _)| key.set_value("DisplayName", &"Obsyc"))
            .map_err(|_| "Registration failed")
    }
    fn save(&self, enabled: bool) -> Result<(), &'static str> {
        RegKey::predef(HKEY_CURRENT_USER)
            .create_subkey(PREFERENCES)
            .and_then(|(preferences, _)| preferences.set_value(&self.0, &u32::from(enabled)))
            .map_err(|_| "Save failed")
    }
    fn show(
        &self,
        title: &str,
        body: &str,
        manual: bool,
        authorize: &mut dyn FnMut() -> bool,
    ) -> Outcome {
        let Ok(_apartment) = Apartment::enter() else {
            return Outcome::Unavailable;
        };
        let (Ok(sender), Ok(toast)) = (notifier(), prepare(title, body)) else {
            return Outcome::Unavailable;
        };
        // Only a local fixed sample can bootstrap an unseen sender.
        let setting = sender.Setting();
        if setting != Ok(NotificationSetting::Enabled)
            && !(manual && matches!(setting, Err(ref e) if e.code().0 == 0x80070490u32 as i32))
        {
            return Outcome::Unavailable;
        }
        if !authorize() {
            return Outcome::Revoked;
        }
        if sender.Show(&toast).is_ok() {
            Outcome::Accepted
        } else {
            Outcome::Unconfirmed
        }
    }
}
fn prepare(title: &str, body: &str) -> windows::core::Result<ToastNotification> {
    let xml = XmlDocument::new()?;
    xml.LoadXml(&HSTRING::from(r#"<toast><visual><binding template="ToastGeneric"><text/><text/></binding></visual></toast>"#))?;
    let nodes = xml.GetElementsByTagName(&HSTRING::from("text"))?;
    for (i, text) in [title, body].into_iter().enumerate() {
        nodes.Item(i as u32)?.SetInnerText(&HSTRING::from(text))?;
    }
    ToastNotification::CreateToastNotification(&xml)
}

#[test]
fn worker_can_prepare_xml_with_nested_apartment_without_showing_a_banner() {
    std::thread::spawn(|| {
        let _worker = Apartment::enter().unwrap();
        let _nested = Apartment::enter().unwrap();
        let toast = prepare("<test>", "A&B").unwrap();
        let xml = toast.Content().unwrap().GetXml().unwrap().to_string();
        assert!(xml.contains("&lt;test&gt;") && xml.contains("A&amp;B"));
    })
    .join()
    .unwrap();
}
