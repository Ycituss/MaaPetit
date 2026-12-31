//! Infer the initial game server on the host before publishing the first snapshot.
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq)]
struct Recommendation {
    source: &'static str,
    reason: Reason,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Reason {
    Timezone,
    Region,
    Language,
    Fallback,
}

pub(super) fn detect() -> &'static str {
    static HOST: OnceLock<Recommendation> = OnceLock::new();
    HOST.get_or_init(|| {
        let zone = iana_time_zone::get_timezone().unwrap_or_default();
        let locale = sys_locale::get_locale().unwrap_or_default();
        #[cfg(windows)]
        let region = windows_region();
        #[cfg(not(windows))]
        let region: Option<String> = None;
        resolve(&zone, region.as_deref(), &locale, cfg!(windows))
    })
    .source
}

#[cfg(windows)]
fn windows_region() -> Option<String> {
    use windows::Win32::Globalization::{
        GetGeoInfoW, GetUserGeoID, GEOCLASS_NATION, GEOID_NOT_AVAILABLE, GEO_ISO2,
    };
    // GetUserDefaultGeoName is unavailable before Windows 10 version 1709.
    let id = unsafe { GetUserGeoID(GEOCLASS_NATION) };
    if id == GEOID_NOT_AVAILABLE {
        return None;
    }
    let mut name = [0u16; 3];
    // The binding passes the slice length. ISO 3166 alpha-2 plus the NUL is three units.
    let len = unsafe { GetGeoInfoW(id, GEO_ISO2, Some(&mut name), 0) };
    (len == 3).then(|| String::from_utf16_lossy(&name[..2]))
}

fn from_zone(zone: &str) -> Option<&'static str> {
    match zone {
        "Asia/Shanghai" | "Asia/Urumqi" | "Asia/Chongqing" | "Asia/Chungking" | "Asia/Harbin"
        | "Asia/Kashgar" | "PRC" => Some("cn"),
        "Asia/Taipei" | "Asia/Hong_Kong" | "Asia/Macau" | "Asia/Macao" | "Hongkong" | "ROC" => {
            Some("cht")
        }
        "Asia/Yerevan"
        | "Asia/Baku"
        | "Asia/Tbilisi"
        | "Asia/Aden"
        | "Asia/Amman"
        | "Asia/Baghdad"
        | "Asia/Bahrain"
        | "Asia/Beirut"
        | "Asia/Damascus"
        | "Asia/Dubai"
        | "Asia/Famagusta"
        | "Asia/Gaza"
        | "Asia/Hebron"
        | "Asia/Istanbul"
        | "Asia/Jerusalem"
        | "Asia/Kuwait"
        | "Asia/Muscat"
        | "Asia/Nicosia"
        | "Asia/Qatar"
        | "Asia/Riyadh"
        | "Asia/Tehran"
        | "Asia/Tel_Aviv"
        | "Turkey"
        | "Israel"
        | "Iran"
        | "GB"
        | "GB-Eire"
        | "Eire"
        | "Egypt"
        | "Poland"
        | "Portugal"
        | "Iceland"
        | "W-SU"
        | "Atlantic/Canary"
        | "Atlantic/Azores"
        | "Atlantic/Reykjavik"
        | "Atlantic/Faroe"
        | "Atlantic/Faeroe"
        | "Atlantic/Jan_Mayen"
        | "Atlantic/St_Helena"
        | "Arctic/Longyearbyen"
        | "Atlantic/Madeira"
        | "Atlantic/Cape_Verde"
        | "Indian/Mahe"
        | "Indian/Mayotte"
        | "Indian/Comoro"
        | "Indian/Kerguelen"
        | "Indian/Reunion"
        | "Indian/Mauritius"
        | "Indian/Antananarivo" => Some("eu"),
        "Pacific/Honolulu"
        | "Pacific/Easter"
        | "Pacific/Galapagos"
        | "Pacific/Johnston"
        | "Atlantic/Bermuda"
        | "Atlantic/Stanley"
        | "Atlantic/South_Georgia"
        | "Cuba"
        | "Jamaica"
        | "HST" => Some("us"),
        "Japan" | "ROK" | "Singapore" | "NZ" | "NZ-CHAT" => Some("asia"),
        _ => match zone.split_once('/')?.0 {
            "America" | "US" | "Canada" | "Brazil" | "Mexico" | "Chile" => Some("us"),
            "Europe" | "Africa" => Some("eu"),
            "Asia" | "Australia" | "Pacific" | "Indian" => Some("asia"),
            _ => None,
        },
    }
}

fn from_region(region: &str) -> Option<&'static str> {
    match region {
        "CN" => Some("cn"),
        "HK" | "MO" | "TW" => Some("cht"),
        "JP" | "KR" | "KP" | "MN" | "VN" | "TH" | "MY" | "SG" | "ID" | "PH" | "BN" | "MM"
        | "KH" | "LA" | "TL" | "IN" | "PK" | "BD" | "LK" | "NP" | "BT" | "MV" | "AF" | "KZ"
        | "UZ" | "KG" | "TM" | "TJ" | "AU" | "NZ" | "FJ" | "PG" | "WS" | "TO" | "VU" | "GU"
        | "NC" | "PF" | "SB" | "MH" | "FM" | "KI" | "PW" | "TV" | "NR" | "AS" | "CK" | "MP"
        | "NF" | "NU" | "PN" | "TK" | "WF" | "CX" | "CC" | "IO" => Some("asia"),
        "US" | "CA" | "MX" | "AR" | "BO" | "BR" | "CL" | "CO" | "EC" | "GF" | "GY" | "PE"
        | "PY" | "SR" | "UY" | "VE" | "BZ" | "CR" | "GT" | "HN" | "NI" | "PA" | "SV" | "CU"
        | "DO" | "HT" | "PR" | "JM" | "TT" | "BS" | "GL" | "AG" | "BB" | "DM" | "GD" | "KN"
        | "LC" | "VC" | "AI" | "AW" | "BL" | "BM" | "BQ" | "CW" | "FK" | "GP" | "GS" | "KY"
        | "MF" | "MQ" | "MS" | "PM" | "SX" | "TC" | "VG" | "VI" => Some("us"),
        "GB" | "UK" | "IE" | "FR" | "DE" | "BE" | "NL" | "LU" | "ES" | "PT" | "IT" | "CH"
        | "AT" | "PL" | "CZ" | "HU" | "SK" | "SI" | "HR" | "BA" | "RS" | "ME" | "MK" | "AL"
        | "GR" | "BG" | "RO" | "MD" | "UA" | "BY" | "RU" | "LT" | "LV" | "EE" | "FI" | "SE"
        | "NO" | "DK" | "IS" | "CY" | "MT" | "AD" | "LI" | "MC" | "SM" | "VA" | "TR" | "IL"
        | "PS" | "LB" | "JO" | "SY" | "IQ" | "IR" | "SA" | "KW" | "BH" | "QA" | "AE" | "OM"
        | "YE" | "AM" | "AZ" | "GE" | "EG" | "DZ" | "MA" | "TN" | "LY" | "ZA" | "NG" | "GH"
        | "KE" | "ET" | "TZ" | "UG" | "SD" | "SS" | "AO" | "BJ" | "BW" | "BF" | "BI" | "CV"
        | "CM" | "CF" | "TD" | "KM" | "CG" | "CD" | "CI" | "DJ" | "GQ" | "ER" | "SZ" | "GA"
        | "GM" | "GN" | "GW" | "LS" | "LR" | "MG" | "MW" | "ML" | "MR" | "MU" | "MZ" | "NA"
        | "NE" | "RW" | "ST" | "SN" | "SC" | "SL" | "SO" | "TG" | "ZM" | "ZW" | "AX" | "FO"
        | "GG" | "GI" | "IM" | "JE" | "SJ" | "EH" | "RE" | "SH" | "YT" | "TF" => Some("eu"),
        _ => None,
    }
}

fn resolve(zone: &str, region: Option<&str>, locale: &str, windows: bool) -> Recommendation {
    let locale = locale.to_ascii_lowercase();
    let mut parts = locale.split(['-', '_']);
    let language = parts.next().unwrap_or_default();
    let mut country = parts.next();
    let traditional = country == Some("hant");
    if country.is_some_and(|part| part.len() == 4) {
        country = parts.next();
    }
    let locale_region = country.unwrap_or_default().to_ascii_uppercase();
    let region = region
        .filter(|code| from_region(code).is_some())
        .unwrap_or(&locale_region);
    // Windows' China Standard Time groups mainland China, Hong Kong and Macao.
    if windows && matches!(zone, "Asia/Shanghai" | "PRC") && matches!(region, "HK" | "MO") {
        return Recommendation {
            source: "cht",
            reason: Reason::Region,
        };
    }
    if let Some(source) = from_zone(zone) {
        return Recommendation {
            source,
            reason: Reason::Timezone,
        };
    }
    if let Some(source) = from_region(region) {
        return Recommendation {
            source,
            reason: Reason::Region,
        };
    }
    let source = match language {
        "zh" if traditional => "cht",
        "zh" => "cn",
        "ja" | "ko" | "vi" | "th" | "id" | "ms" | "hi" => "asia",
        "de" | "fr" | "es" | "it" | "pt" | "ru" | "pl" | "nl" | "sv" | "da" | "fi" | "no"
        | "uk" | "tr" | "ar" => "eu",
        "en" => "us",
        _ => {
            return Recommendation {
                source: "cn",
                reason: Reason::Fallback,
            }
        }
    };
    Recommendation {
        source,
        reason: Reason::Language,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zone_precedes_locale_and_distinguishes_utc_plus_eight() {
        for (zone, expected) in [
            ("Asia/Shanghai", "cn"),
            ("Asia/Urumqi", "cn"),
            ("Asia/Hong_Kong", "cht"),
            ("Asia/Taipei", "cht"),
            ("Asia/Macao", "cht"),
            ("Asia/Singapore", "asia"),
            ("Asia/Tokyo", "asia"),
            ("Asia/Seoul", "asia"),
            ("Asia/Ho_Chi_Minh", "asia"),
            ("Australia/Perth", "asia"),
            ("Asia/Dubai", "eu"),
            ("Asia/Tbilisi", "eu"),
            ("Asia/Yerevan", "eu"),
            ("Asia/Baku", "eu"),
            ("Indian/Mayotte", "eu"),
            ("Indian/Comoro", "eu"),
            ("Indian/Mahe", "eu"),
            ("Indian/Maldives", "asia"),
            ("Africa/Cairo", "eu"),
            ("Europe/London", "eu"),
            ("America/New_York", "us"),
            ("US/Pacific", "us"),
            ("America/Sao_Paulo", "us"),
            ("Pacific/Honolulu", "us"),
        ] {
            assert_eq!(
                resolve(zone, None, "zh-CN", false),
                Recommendation {
                    source: expected,
                    reason: Reason::Timezone
                },
                "{zone}"
            );
        }
        assert_eq!(
            resolve("Asia/Shanghai", Some("US"), "en-US", true).source,
            "cn"
        );
        assert_eq!(
            resolve("Asia/Shanghai", Some("HK"), "en-US", true).source,
            "cht"
        );
        assert_eq!(
            resolve("Asia/Shanghai", Some("MO"), "zh-CN", true).source,
            "cht"
        );
    }

    #[test]
    fn region_language_and_failure_fallbacks() {
        for locale in ["en-GB", "en-JE", "en-GG", "en-IM"] {
            let result = resolve("UTC", Some("001"), locale, true);
            assert_eq!(result.source, "eu");
            assert_eq!(result.reason, Reason::Region);
        }
        assert_eq!(resolve("UTC", None, "fr-GP", false).source, "us");
        assert_eq!(
            resolve("Asia/Shanghai", Some("XX"), "zh-HK", true).source,
            "cht"
        );
        assert_eq!(resolve("UTC", Some("DE"), "en-US", true).source, "eu");
        assert_eq!(resolve("Unknown", None, "zh_Hans_SG", false).source, "asia");
        assert_eq!(resolve("", None, "zh-Hant", false).source, "cht");
        assert_eq!(resolve("", None, "en", false).source, "us");
        assert_eq!(resolve("", None, "vi", false).source, "asia");
        assert_eq!(resolve("", None, "fr", false).source, "eu");
        assert_eq!(
            resolve("", None, "", false),
            Recommendation {
                source: "cn",
                reason: Reason::Fallback
            }
        );
    }
}
