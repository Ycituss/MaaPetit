//! Account HTTP endpoints.
use obsyc_account::{AccountRecordError, ScanReport, ScanReportError};

use super::*;

pub(super) async fn get_account_state() -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    obsyc_account::get_account_state()
        .await
        .map(Json)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e))
}

#[derive(serde::Deserialize)]
pub(super) struct RedeemCodesQuery {
    #[serde(rename = "accountKey")]
    account_key: Option<String>,
    #[serde(rename = "forceRefresh")]
    force_refresh: Option<bool>,
}

#[derive(serde::Deserialize)]
pub(super) struct RedeemCodeStatusPayload {
    #[serde(rename = "accountKey")]
    account_key: Option<String>,
    code: String,
    redeemed: bool,
}

pub(super) async fn get_redeem_codes_state(
    Query(query): Query<RedeemCodesQuery>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    obsyc_account::get_redeem_codes_state(
        &obsyc_platform::build_user_agent(),
        query.account_key,
        query.force_refresh,
    )
    .await
    .map(Json)
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e))
}

pub(super) async fn set_redeem_code_status(
    State(state): State<Host>,
    Json(payload): Json<RedeemCodeStatusPayload>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    obsyc_account::set_redeem_code_status(
        || {
            state
                .events
                .emit(obsyc_obsyc::CoreEvent::RedeemCodesChanged);
        },
        payload.account_key,
        payload.code,
        payload.redeemed,
    )
    .await
    .map(Json)
    .map_err(|e| (StatusCode::BAD_REQUEST, e))
}

#[derive(serde::Deserialize)]
pub(super) struct AccountRecordQuery {
    record: obsyc_account::AccountRecord,
    #[serde(rename = "accountKey")]
    account_key: Option<String>,
    #[serde(rename = "toChange", default)]
    to_change: bool,
}

fn account_record_error(error: AccountRecordError) -> (StatusCode, String) {
    let status = match error {
        AccountRecordError::InvalidAccount(_) => StatusCode::BAD_REQUEST,
        AccountRecordError::Unreadable(_) => StatusCode::INTERNAL_SERVER_ERROR,
    };
    (status, error.to_string())
}

pub(super) async fn get_account_record(
    Query(query): Query<AccountRecordQuery>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    obsyc_account::get_account_record(query.record, query.account_key, query.to_change)
        .await
        .map(Json)
        .map_err(account_record_error)
}

#[derive(serde::Deserialize)]
pub(super) struct AccountRecordChanges {
    record: obsyc_account::AccountRecord,
    #[serde(rename = "accountKey")]
    account_key: String,
    changes: serde_json::Map<String, serde_json::Value>,
}

pub(super) async fn update_account_record(
    State(state): State<Host>,
    Json(payload): Json<AccountRecordChanges>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    obsyc_account::update_account_record(
        || {
            state
                .events
                .emit(obsyc_obsyc::CoreEvent::AccountRecordChanged);
        },
        payload.record,
        payload.account_key,
        payload.changes,
    )
    .await
    .map(Json)
    .map_err(|e| (StatusCode::BAD_REQUEST, e))
}

#[derive(serde::Deserialize)]
pub(super) struct FishingStatsQuery {
    #[serde(rename = "accountKey")]
    account_key: Option<String>,
}

pub(super) async fn get_fertilizer_timer(
    State(state): State<Host>,
) -> Result<Json<Option<obsyc_app::fertilizer::TimerView>>, (StatusCode, String)> {
    obsyc_app::fertilizer::get(&state.app_config)
        .map(Json)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e))
}

#[derive(serde::Deserialize)]
pub(super) struct ClearTimer {
    id: String,
}

pub(super) async fn clear_fertilizer_timer(
    State(state): State<Host>,
    Json(request): Json<ClearTimer>,
) -> Result<Json<()>, (StatusCode, String)> {
    obsyc_app::fertilizer::clear(&state.app_config, &state.events, &request.id)
        .map(Json)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e))
}

pub(super) async fn get_fishing_stats(
    Query(query): Query<FishingStatsQuery>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    obsyc_account::get_fishing_stats(query.account_key)
        .await
        .map(Json)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e))
}

#[derive(serde::Deserialize)]
pub(super) struct FlickReset {
    mode: String,
    confirmed: bool,
}

pub(super) async fn reset_flick_calibration(
    State(state): State<Host>,
    Json(request): Json<FlickReset>,
) -> Result<Json<usize>, (StatusCode, String)> {
    obsyc_obsyc::reset_flick_calibration(&state.obsyc_state, &request.mode, request.confirmed)
        .map(Json)
        .map_err(|e| (StatusCode::BAD_REQUEST, e))
}

pub(super) async fn reset_cast_aim_calibration(
    State(state): State<Host>,
    Json(request): Json<FlickReset>,
) -> Result<Json<usize>, (StatusCode, String)> {
    obsyc_obsyc::reset_cast_aim_calibration(&state.obsyc_state, &request.mode, request.confirmed)
        .map(Json)
        .map_err(|e| (StatusCode::BAD_REQUEST, e))
}

pub(super) async fn clear_fishing_stats(
    State(state): State<Host>,
    Query(query): Query<FishingStatsQuery>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    obsyc_account::clear_fishing_stats(
        || {
            state
                .events
                .emit(obsyc_obsyc::CoreEvent::FishingStatsChanged);
        },
        query.account_key,
    )
    .await
    .map(Json)
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e))
}

#[derive(serde::Deserialize)]
pub(super) struct HarvestStatsQuery {
    #[serde(rename = "accountKey")]
    account_key: Option<String>,
    kind: Option<String>,
}

#[derive(serde::Deserialize)]
pub(super) struct NeighborUpdate {
    edit: obsyc_account::NeighborEdit,
}

pub(super) async fn update_neighbor_stats(
    Json(body): Json<NeighborUpdate>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    obsyc_account::update_neighbor_stats(body.edit)
        .await
        .map(Json)
        .map_err(|e| (StatusCode::CONFLICT, e))
}

pub(super) async fn get_neighbor_stats() -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    obsyc_account::get_neighbor_stats()
        .map(Json)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e))
}

pub(super) async fn get_harvest_stats(
    Query(query): Query<HarvestStatsQuery>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    obsyc_account::get_harvest_stats(query.account_key)
        .await
        .map(Json)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e))
}

#[derive(serde::Deserialize)]
pub(super) struct ScanReportQuery {
    report: ScanReport,
    session: Option<String>,
}

#[derive(serde::Deserialize)]
pub(super) struct ScanSessionQuery {
    session: String,
}

type ScanReportResponse = Result<Json<Option<serde_json::Value>>, (StatusCode, String)>;

fn scan_report_error(error: ScanReportError) -> (StatusCode, String) {
    let status = match error {
        ScanReportError::InvalidSession => StatusCode::BAD_REQUEST,
        ScanReportError::Io(_) | ScanReportError::InvalidData(_) => {
            StatusCode::INTERNAL_SERVER_ERROR
        }
    };
    (status, error.to_string())
}

async fn scan_report(report: ScanReport, session: Option<String>) -> ScanReportResponse {
    obsyc_account::read_scan_report(report, session)
        .await
        .map(Json)
        .map_err(scan_report_error)
}

pub(super) async fn read_scan_report(Query(query): Query<ScanReportQuery>) -> ScanReportResponse {
    scan_report(query.report, query.session).await
}

// Released under a name of their own, before there was one for all. A new report needs none.

pub(super) async fn read_album_sync(Query(query): Query<ScanSessionQuery>) -> ScanReportResponse {
    scan_report(ScanReport::AlbumSync, Some(query.session)).await
}

pub(super) async fn read_bag_scan(Query(query): Query<ScanSessionQuery>) -> ScanReportResponse {
    scan_report(ScanReport::BagScan, Some(query.session)).await
}

pub(super) async fn clear_harvest_stats(
    State(state): State<Host>,
    Query(query): Query<HarvestStatsQuery>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    obsyc_account::clear_harvest_stats(
        || {
            state
                .events
                .emit(obsyc_obsyc::CoreEvent::HarvestStatsChanged);
        },
        query.account_key,
        query.kind,
    )
    .await
    .map(Json)
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e))
}

#[derive(serde::Deserialize)]
pub(super) struct DeleteStatsAccountPayload {
    #[serde(rename = "accountKey")]
    account_key: String,
}

pub(super) async fn delete_stats_account(
    State(state): State<Host>,
    Json(payload): Json<DeleteStatsAccountPayload>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    obsyc_account::delete_stats_account(
        || {
            state
                .events
                .emit(obsyc_obsyc::CoreEvent::FishingStatsChanged);
            state
                .events
                .emit(obsyc_obsyc::CoreEvent::HarvestStatsChanged);
        },
        payload.account_key,
    )
    .await
    .map(Json)
    .map_err(|e| (StatusCode::BAD_REQUEST, e))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_scan_report_is_asked_for_by_name_and_nothing_else_can_be() {
        let asked = |query: &str| {
            let uri = format!("/scan-report?{query}").parse().unwrap();
            Query::<ScanReportQuery>::try_from_uri(&uri)
        };
        for report in ["album-sync", "bag-scan", "craft-queue", "inventory-scan", "neighbor-scan", "recipe-scan"] {
            // No scan has this session, so it is refused before a file is read.
            let query = asked(&format!("report={report}&session=none")).unwrap();
            let refused = (StatusCode::BAD_REQUEST, "扫描会话无效".to_string());
            assert_eq!(read_scan_report(query).await.unwrap_err(), refused);
        }
        for query in [
            "report=config&session=none",
            "report=../config/mxu-Obsyc&session=none",
            "session=none",
        ] {
            assert!(asked(query).is_err(), "{query}");
        }
    }

    #[tokio::test]
    async fn a_record_of_something_that_is_no_account_is_a_bad_request() {
        for key in ["CN:", "CN:..%2Fx", "100000001", "DEFAULT"] {
            let uri = format!("/account-record?record=neighbors&accountKey={key}").parse().unwrap();
            // It is refused before a file is looked for.
            let refused = (StatusCode::BAD_REQUEST, "账号 UID 无效。".to_string());
            let query = Query::<AccountRecordQuery>::try_from_uri(&uri).unwrap();
            assert_eq!(get_account_record(query).await.unwrap_err(), refused, "{key}");
        }
        let unreadable = AccountRecordError::Unreadable("友邻记录文件格式无效。".into());
        assert_eq!(account_record_error(unreadable).0, StatusCode::INTERNAL_SERVER_ERROR);
    }
}
