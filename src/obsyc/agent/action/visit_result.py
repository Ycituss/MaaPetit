"""Collect positive evidence before closing a neighbor ability."""

from obsyc.agent.action import npc_chat as chat


class AbilityResult:
    def __init__(self, runtime, action):
        self.runtime = runtime
        self.action = action
        self.success = False
        self.failure = ""

    def observe(self, frame, *, roi=(275, 477, 730, 241)):
        if self.failure or self.success or self.runtime.stopped is True:
            return
        hits = self.runtime.ocr(frame=frame, roi=roi)
        text = "".join(chat._compact_text(hit.text) for hit in hits)
        refusals = {
            "买帽子": ("余额不足", "金币不足", "钱不够", "购买失败"),
            "兑换玩偶": ("兑换失败", "创想卡不足"),
            "交通问答": ("答错了", "回答错误", "没答对", "没有答对", "未答对", "回答不正确"),
        }
        for word in refusals.get(self.action, ()):
            if word in text:
                self.failure = word
                return
        if self.action == "买帽子":
            self.success |= "帽" in text and any(w in text for w in ("你选中了", "你抽到了", "获得了", "买到了"))
        elif self.action == "兑换玩偶":
            self.success |= "兑换成功" in text or ("玩偶" in text and any(
                w in text for w in ("获得了", "换到了", "玩偶送给你", "收好", "兑换完成")))
        elif self.action == "交通问答":
            self.success |= any(w in text for w in ("回答正确", "答对了", "答案正确", "完全正确"))

    def finish(self):
        if self.failure:
            return False, f"明确失败 · {self.action} · {self.failure}"
        if self.success:
            return True, f"{self.action}已确认成功"
        return False, f"{self.action}已提交，未检测到成功提示"
