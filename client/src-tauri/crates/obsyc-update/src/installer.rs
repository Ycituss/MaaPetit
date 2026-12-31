#[cfg(any(windows, test))]
fn uninstall_location_matches(location: &std::path::Path, target: &std::path::Path) -> bool {
    let (Ok(location), Ok(target)) = (location.canonicalize(), target.canonicalize()) else {
        return false;
    };
    #[cfg(windows)]
    {
        location
            .to_string_lossy()
            .eq_ignore_ascii_case(&target.to_string_lossy())
    }
    #[cfg(not(windows))]
    {
        location == target
    }
}

/// Portable installations have no key. Never create or modify a different install.
pub(super) fn sync_version(target: &std::path::Path, version: &str) -> Result<(), String> {
    #[cfg(windows)]
    {
        use winsafe::{
            co::{ERROR, KEY, REG_OPTION},
            RegistryValue, HKEY,
        };
        let key = match HKEY::CURRENT_USER.RegOpenKeyEx(
            Some(r"Software\Microsoft\Windows\CurrentVersion\Uninstall\Obsyc"),
            REG_OPTION::NoValue,
            KEY::QUERY_VALUE | KEY::SET_VALUE | KEY::WOW64_64KEY,
        ) {
            Ok(key) => key,
            Err(error) if error == ERROR::FILE_NOT_FOUND || error == ERROR::PATH_NOT_FOUND => {
                return Ok(())
            }
            Err(error) => return Err(error.to_string()),
        };
        let location = match key.RegQueryValueEx(Some("InstallLocation")) {
            Ok(RegistryValue::Sz(value)) => value,
            _ => return Ok(()),
        };
        if uninstall_location_matches(std::path::Path::new(&location), target) {
            key.RegSetValueEx(
                Some("DisplayVersion"),
                RegistryValue::Sz(version.trim_start_matches('v').to_owned()),
            )
            .map_err(|e| e.to_string())?;
        }
    }
    #[cfg(not(windows))]
    {
        let _ = (target, version);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn registry_location_requires_the_same_existing_installation() {
        let base = std::env::temp_dir();
        assert!(uninstall_location_matches(&base, &base.join(".")));
        assert!(!uninstall_location_matches(
            &base,
            &base.join("no-such-obsyc-install")
        ));
        assert!(!uninstall_location_matches(
            &base,
            &std::env::current_dir().unwrap()
        ));
    }
}
