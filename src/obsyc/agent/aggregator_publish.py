"""自动把识别到的商店物品发布到聚合站。

接口与校验规则对齐手动聚合站发布（前端 AggregatorForms/PublishDialog、
aggregatorService.ts 以及 Rust aggregator_mutate）：同样走
``POST /api/shop/shop/items/batch``，提交星码/UID/昵称、商品名列表与
authorClientToken，并解析响应里的条目 id 与 ownerToken。

宿主按数据目录保管自动发布凭证。Agent 通过专用子进程的标准管道提交批次回执，
不向任务历史、页面或命令行传递令牌。没有宿主时仍可查询公开目录。
"""
from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import json
import re
import threading
import urllib.error
import urllib.parse
import urllib.request
import os
import subprocess
from pathlib import Path
from typing import Any, Callable, Sequence

from obsyc.agent.runtime_paths import data_directory
from obsyc.agent.task_control import TaskStopped
from obsyc.paths import app_root

# 聚合站地址与接口路径，需与手动发布保持一致。
ORIGIN = "https://xbgd.sanha2333.cn"
API_PREFIX = "/api"
SHOP_BATCH_PATH = "/shop/shop/items/batch"
CATALOG_SEARCH_PATH = "/shop/item-catalog/search"

# 网络超时、单批数量上限、商品名长度上限、停止检查轮询间隔。
REQUEST_TIMEOUT_S = 20.0
MAX_BATCH_ITEMS = 50
MAX_ITEM_NAME_LEN = 15
_CATALOG_STOP_POLL_S = 0.05

# 本地发布状态文件：保存 clientToken 与按商店窗口划分的 ownerToken。
STATE_DIRECTORY = data_directory(app_root()) / "config" / "aggregator"

# 星空码、UID 与条目 id 的格式校验。
_STAR_CODE_RE = re.compile(r"^[A-Z0-9]{8}$")
_UID_RE = re.compile(r"^\d{9}$")
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class AggregatorPublishError(RuntimeError):
    """聚合站发布失败。"""


class AggregatorConnectionError(AggregatorPublishError):
    """聚合站网络连接失败（超时、SSL/连接中断等）。"""


@dataclass
class ShopPublishResult:
    """一次聚合站发布的结果汇总。"""

    # 已提交到聚合站的商品名（按批次顺序）。
    published_items: list[str] = field(default_factory=list)
    # 因超长或目录校验未通过而跳过的商品名。
    skipped_items: list[str] = field(default_factory=list)
    # 只返回公开条目 id。
    entries: list[dict[str, str]] = field(default_factory=list)
    # 本次使用的本地状态目录。
    state_path: str = ""


def normalize_star_code(value: str) -> str:
    """转大写、去掉非字母数字字符并截断到 8 位。"""
    return re.sub(r"[^A-Z0-9]", "", (value or "").upper())[:8]


def is_valid_star_code(value: str) -> bool:
    """星空码必须由 8 位字母数字组成，且至少包含一个字母。"""
    code = normalize_star_code(value)
    return bool(_STAR_CODE_RE.fullmatch(code)) and any(ch.isalpha() for ch in code)


def is_valid_game_uid(value: str) -> bool:
    """UID 可以为空，否则必须是 9 位数字。"""
    return value == "" or bool(_UID_RE.fullmatch(value))


def normalize_identity(
    star_code: str,
    author_uid: str = "",
    author_name: str = "",
) -> dict[str, str]:
    """规范化并校验发布身份，返回聚合站请求需要的字段名。"""
    code = normalize_star_code(star_code)
    if not code:
        raise AggregatorPublishError("缺少星空码")
    if not is_valid_star_code(code):
        raise AggregatorPublishError("星空码格式无效（需 8 位字母数字且包含字母）")
    uid = (author_uid or "").strip()
    if not is_valid_game_uid(uid):
        raise AggregatorPublishError("UID 格式无效（需 9 位数字或留空）")
    name = (author_name or "").strip()
    if len(name) > 15:
        raise AggregatorPublishError("昵称最多 15 个字")
    return {"starCode": code, "authorUid": uid, "authorName": name}


def _request_json(
    method: str,
    url: str,
    body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """发送 JSON 请求并把 HTTP/网络/解析错误统一转换为 AggregatorPublishError。"""
    data = None
    headers = {"Accept": "application/json", "User-Agent": "Obsyc"}
    if body is not None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_S) as response:
            raw = response.read()
    except urllib.error.HTTPError as error:
        detail = ""
        try:
            detail = error.read().decode("utf-8", "replace")[:300]
        except Exception:
            pass
        suffix = f"：{detail}" if detail else ""
        raise AggregatorPublishError(f"上游返回 HTTP {error.code}{suffix}") from error
    except urllib.error.URLError as error:
        raise AggregatorConnectionError(f"聚合站连接失败：{error.reason}") from error
    except OSError as error:
        raise AggregatorConnectionError(f"聚合站连接失败：{error}") from error

    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as error:
        raise AggregatorPublishError("上游返回的不是有效 JSON") from error
    if not isinstance(payload, dict):
        raise AggregatorPublishError("上游响应格式异常")
    if payload.get("success") is False:
        message = payload.get("message") or payload.get("error") or "上游拒绝了请求"
        raise AggregatorPublishError(str(message))
    return payload


def _payload_data(payload: dict[str, Any]) -> Any:
    """取出聚合站响应中的 data；没有 data 包装时直接返回整个响应。"""
    data = payload.get("data")
    return data if data is not None else payload


def _catalog_names(
    keyword: str,
    *,
    request_json: Callable[..., dict[str, Any]] = _request_json,
) -> list[str]:
    """按关键词查询商品目录，返回去重后的精确商品名列表。"""
    # 手动聚合站搜索也使用 limit=8，这里保持一致。
    query = urllib.parse.urlencode({"q": keyword, "limit": "8"})
    payload = request_json(
        "GET",
        f"{ORIGIN}{API_PREFIX}{CATALOG_SEARCH_PATH}?{query}",
    )
    data = _payload_data(payload)
    items = data.get("items") if isinstance(data, dict) else None
    names: list[str] = []
    if isinstance(items, list):
        for entry in items:
            if isinstance(entry, dict):
                name = entry.get("itemName")
                if isinstance(name, str) and name.strip() and name.strip() not in names:
                    names.append(name.strip())
    return names


def check_shop_item_catalog_item(
    name: str,
    *,
    request_json: Callable[..., dict[str, Any]] = _request_json,
    stop_check: Callable[[], bool] | None = None,
) -> bool:
    """返回单个名称是否在聚合站商品目录中精确匹配；查询异常向上抛出。"""
    value = str(name).strip()
    if not value:
        return False
    if stop_check is not None and stop_check():
        raise TaskStopped("任务已停止")
    return value in _catalog_names(value, request_json=request_json)


def check_shop_item_catalog(
    names: Sequence[str],
    *,
    request_json: Callable[..., dict[str, Any]] = _request_json,
    concurrency: int = 3,
    stop_check: Callable[[], bool] | None = None,
) -> list[str]:
    """返回未在聚合站商品目录中精确匹配的名称。

    一旦任一目录查询异常（连接失败、HTTP/业务响应异常）导致无法确认商品，
    异常会立即向上抛出，由调用方切换本地兜底策略；停止任务时抛出 TaskStopped。
    并发查询会在首个失败后取消尚未开始的查询。
    """
    # 先去重并去掉空白，保持调用方传入的顺序。
    unique: list[str] = []
    for raw in names:
        value = str(raw).strip()
        if value and value not in unique:
            unique.append(value)
    if not unique:
        return []
    if stop_check is not None and stop_check():
        raise TaskStopped("任务已停止")

    query_failed = threading.Event()
    network_failed = threading.Event()

    def check(name: str) -> tuple[str, bool]:
        """查询单个名称；任何目录查询失败都向上抛出，由调用方切换兜底。"""
        if stop_check is not None and stop_check():
            raise TaskStopped("任务已停止")
        if query_failed.is_set():
            if network_failed.is_set():
                raise AggregatorConnectionError("聚合站目录查询失败：并发查询已取消")
            raise AggregatorPublishError("聚合站目录查询失败：并发查询已取消")
        try:
            return name, name in _catalog_names(name, request_json=request_json)
        except AggregatorConnectionError:
            network_failed.set()
            query_failed.set()
            raise
        except AggregatorPublishError:
            query_failed.set()
            raise

    invalid: set[str] = set()
    # 目录查询是网络请求，限制并发数避免一次发布打出过多请求。
    pool = ThreadPoolExecutor(max_workers=max(1, min(concurrency, len(unique))))
    futures: list[Future[tuple[str, bool]]] = [pool.submit(check, name) for name in unique]
    pending: set[Future[tuple[str, bool]]] = set(futures)
    poll_timeout = _CATALOG_STOP_POLL_S if stop_check is not None else None
    try:
        while pending:
            if stop_check is not None and stop_check():
                raise TaskStopped("任务已停止")
            done, pending = wait(
                pending,
                timeout=poll_timeout,
                return_when=FIRST_COMPLETED,
            )
            for future in done:
                if stop_check is not None and stop_check():
                    raise TaskStopped("任务已停止")
                name, ok = future.result()
                if not ok:
                    invalid.add(name)
    except BaseException:
        query_failed.set()
        for future in futures:
            future.cancel()
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)
    # 按 original unique 顺序返回，便于调用方稳定地记录 skipped_items。
    return [name for name in unique if name in invalid]


def extract_owner_entries(payload: dict[str, Any]) -> list[dict[str, str]]:
    """从创建响应中提取 (id, ownerToken) 对，结构对齐手动前端提取逻辑。"""
    # 某些响应只返回顶层 ownerToken，此时作为子条目的回退 token。
    top_token = payload.get("ownerToken")
    top = top_token if isinstance(top_token, str) and top_token else None
    entries: list[dict[str, str]] = []
    seen: set[str] = set()

    def push(raw_id: Any, raw_token: Any) -> None:
        """校验并追加单个条目，过滤空 id、非法 id 与重复 id。"""
        item_id = str(raw_id).strip() if raw_id is not None else ""
        token = raw_token if isinstance(raw_token, str) and raw_token else top
        if (
            not item_id
            or not token
            or len(token) > 512
            or not _SAFE_ID_RE.fullmatch(item_id)
            or item_id in seen
        ):
            return
        seen.add(item_id)
        entries.append({"id": item_id, "ownerToken": token})

    def visit(node: Any) -> None:
        """递归遍历响应中可能包含条目列表的字段，兼容不同响应包装结构。"""
        if isinstance(node, list):
            for child in node:
                visit(child)
            return
        if not isinstance(node, dict):
            return
        if node.get("id") is not None:
            push(node.get("id"), node.get("ownerToken"))
        if isinstance(node.get("item"), dict):
            visit(node["item"])
        if isinstance(node.get("items"), list):
            visit(node["items"])
        if isinstance(node.get("created"), list):
            visit(node["created"])
        if isinstance(node.get("ticket"), dict):
            visit(node["ticket"])

    visit(_payload_data(payload))
    return entries


def _host_store(window_key: str, client: str | None = None, tokens: dict[str, str] | None = None) -> str:
    """Only the fixed host command can migrate or update automatic receipts."""
    host = os.environ.get("OBSYC_PUBLISH_HOST")
    if not host or not Path(host).is_absolute():
        raise AggregatorPublishError("自动发布需要桌面或无头宿主，请从宿主启动任务")
    try:
        result = subprocess.run(
            [host, "--aggregator-agent-store"],
            input=json.dumps({"windowKey": window_key, "clientToken": client, "tokens": tokens or {}}).encode(),
            capture_output=True,
            timeout=20,
            check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        value = result.stdout.decode("utf-8")
        if not 16 <= len(value) <= 512 or (client and value != client):
            raise ValueError
        return value
    except (OSError, ValueError, subprocess.SubprocessError):
        raise AggregatorPublishError("发布凭证不可用，请检查系统凭据库及数据目录") from None


# 聚合站每天以 UTC+8 06:00 作为一个商店窗口的重置边界。
_UTC8 = timezone(timedelta(hours=8))
SHOP_WINDOW_RESET_HOUR = 6


def shop_window_key(now_ms: int | None = None) -> str:
    """对齐手动聚合站的 shop_items 窗口：每天 06:00（UTC+8）切换。"""
    now = (
        datetime.now(tz=_UTC8)
        if now_ms is None
        else datetime.fromtimestamp(now_ms / 1000.0, tz=_UTC8)
    )
    start = now.replace(
        hour=SHOP_WINDOW_RESET_HOUR,
        minute=0,
        second=0,
        microsecond=0,
    )
    # 06:00 前仍属于前一天的窗口。
    if now < start:
        start -= timedelta(days=1)
    return start.date().isoformat()


def publish_shop_items(
    items: Sequence[str],
    *,
    star_code: str,
    author_uid: str = "",
    author_name: str = "",
    catalog_check: bool = True,
    request_json: Callable[..., dict[str, Any]] = _request_json,
    now_ms: int | None = None,
    stop_check: Callable[[], bool] | None = None,
) -> ShopPublishResult:
    """将商品名发布到聚合站商店频道，返回发布结果并保存 ownerToken。

    stop_check 在每个目录查询和批次提交之间检查任务停止状态；停止时抛出 TaskStopped。
    """
    def ensure_running() -> None:
        if stop_check is not None and stop_check():
            raise TaskStopped("任务已停止")

    identity = normalize_identity(star_code, author_uid, author_name)
    path = STATE_DIRECTORY

    # 过滤空值、重复名与超过 15 字的名称，先整理出可提交列表。
    valid_items: list[str] = []
    skipped_items: list[str] = []
    for raw in items:
        value = str(raw).strip()
        if not value or value in valid_items or value in skipped_items:
            continue
        if len(value) > MAX_ITEM_NAME_LEN:
            skipped_items.append(value)
            continue
        valid_items.append(value)

    # 可选地查询聚合站商品目录；查不到的名称跳过，目录业务异常时按兜底策略保留现有
    # 商品列表继续发布；网络连接失败直接向上抛出，避免污染本地状态或重复超时等待。
    if catalog_check and valid_items:
        ensure_running()
        try:
            invalid = check_shop_item_catalog(
                valid_items,
                request_json=request_json,
                stop_check=stop_check,
            )
        except AggregatorConnectionError:
            raise
        except AggregatorPublishError:
            invalid = []
        if invalid:
            invalid_set = set(invalid)
            skipped_items.extend(name for name in valid_items if name in invalid_set)
            valid_items = [name for name in valid_items if name not in invalid_set]

    # 没有可发布项时仍返回 skipped 信息，避免调用方误以为请求失败。
    if not valid_items:
        return ShopPublishResult(
            skipped_items=skipped_items,
            state_path=str(path),
        )

    ensure_running()
    window_key = shop_window_key(now_ms)

    result = ShopPublishResult(skipped_items=skipped_items, state_path=str(path))
    expected_client: str | None = None
    # 聚合站单批最多 50 个名称；逐批提交并立即保存返回的 ownerToken。
    # 任一批次请求失败会直接抛出，后续批次不再尝试。
    for start in range(0, len(valid_items), MAX_BATCH_ITEMS):
        ensure_running()
        if shop_window_key(now_ms) != window_key:
            raise AggregatorPublishError("商店窗口已切换，已停止剩余批次，请核对发布记录")
        client_token = _host_store(window_key)
        if expected_client is not None and client_token != expected_client:
            raise AggregatorPublishError("发布身份已变化，本批次未上传。")
        expected_client = client_token
        ensure_running()
        chunk = valid_items[start : start + MAX_BATCH_ITEMS]
        body = {
            "starCode": identity["starCode"],
            "authorName": identity["authorName"],
            "authorUid": identity["authorUid"],
            "itemNames": chunk,
            "authorClientToken": client_token,
        }
        payload = request_json("POST", f"{ORIGIN}{API_PREFIX}{SHOP_BATCH_PATH}", body)
        batch_entries = extract_owner_entries(payload)
        try:
            if not batch_entries:
                raise AggregatorPublishError("管理回执为空")
            _host_store(window_key, client_token, {e["id"]: e["ownerToken"] for e in batch_entries})
            if len(batch_entries) != len(chunk):
                raise AggregatorPublishError("管理回执不完整")
        except (OSError, ValueError, AggregatorPublishError):
            raise AggregatorPublishError(
                "聚合站已受理本批商品，但管理凭证保存失败。请先核对发布记录，勿重复发布"
            ) from None
        result.published_items.extend(chunk)
        result.entries.extend({"id": e["id"]} for e in batch_entries)

    return result
