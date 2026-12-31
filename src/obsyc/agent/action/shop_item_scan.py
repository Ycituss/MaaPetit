"""格连商店识别任务的 ObsycFramework 自定义动作。

``tasks/ShopItemScan.json`` 通过 ``Obsyc_ShopItemScan`` 节点把 ``steps``、
``pipeline_name`` 以及发布身份字段放进 ``custom_action_param``；本模块只负责
读取这些参数、调用 ``ShopItemScanRunner``，并把任务结果写入运行日志。
"""
from __future__ import annotations

from obsyc.custom_action import CustomAction

from obsyc.agent.client_config import parse_custom_param
from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.registration import agent_action
from obsyc.agent.shop_item_scan import ShopItemScanRunner


@agent_action("obsyc.shop_item_scan")
class ShopItemScanAction(CustomAction):
    """执行格连商店物品识别流水线。"""

    def run(self, context, argv: CustomAction.RunArg) -> bool:
        """解析节点参数，运行识别流水线，最终只输出识别结果和上传状态。"""
        runtime = Runtime(context)
        try:
            # custom_action_param 由 common.json 的默认值和任务/选项覆盖合并而来。
            param = parse_custom_param(argv.custom_action_param)
            steps = param.get("steps")
            if not steps:
                # 该节点必须由任务配置提供步骤；缺少时直接失败，避免空跑。
                runtime.log("格连商店识别流水线缺少 steps 参数。")
                return False

            # 发布身份字段来自任务选项的 publish_star_code 等覆盖值；为空时
            # ShopItemScanRunner 会在发布步骤中跳过聚合站上传。
            pipeline = ShopItemScanRunner(
                runtime,
                name=str(param.get("pipeline_name") or "default"),
                publish_identity={
                    "starCode": str(param.get("publish_star_code") or ""),
                    "authorUid": str(param.get("publish_author_uid") or ""),
                    "authorName": str(param.get("publish_author_name") or ""),
                },
            )
            result = pipeline.run(steps)
            star_code = str(param.get("publish_star_code") or "").strip()
            if result.failed:
                if result.publish_connection_failed:
                    if star_code:
                        runtime.log("[警告] 聚合站连接失败，未上传到聚合站，请检查网络后重新运行。")
                    else:
                        runtime.log("聚合站连接失败，请检查网络后重新运行。")
                elif star_code and result.publish_failed:
                    runtime.log(f"[警告] {result.failure_reason}。")
                else:
                    # 流水线自身已经记录了失败原因；这里再写入动作级日志并返回 False。
                    runtime.log(f"任务失败：{result.failure_reason}。")
                return False

            # 最终商品列表已由 runner 完成目录校验或本地兜底；未进入上传步骤时在这里补输出。
            texts = result.shop_items
            if not result.summary_logged:
                runtime.log(
                    "识别结果："
                    + (" / ".join(texts) if texts else "（未识别到文字）")
                )
            if result.catalog_status == "network_error" and star_code:
                runtime.log(
                    "[警告] 聚合站目录校验网络异常，已跳过自动上传，未上传到聚合站。"
                )
            runtime.log(
                "是否上传到聚合站：" + ("是" if result.publish_uploaded else "否")
            )
            return not result.stopped
        except (ValueError, TypeError, KeyError) as error:
            # 参数格式错误属于可预期的配置问题，记录后按动作失败返回，不抛异常穿透。
            runtime.log(f"格连商店识别流水线未执行：{error}")
            return False
