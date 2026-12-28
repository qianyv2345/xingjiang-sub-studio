"""Qt-independent episode state, batch scope, and user-facing delivery outcomes."""

from __future__ import annotations

from dataclasses import dataclass

from drama_studio.models import EpisodeTask, PipelineResult


def reset_task(task: EpisodeTask, message: str = "等待处理") -> None:
    task.status = "pending"
    task.progress = 0.0
    task.status_message = message
    task.error_message = ""
    task.qc_status = ""


def mark_failed(task: EpisodeTask, message: str, *, blocked: bool = False) -> None:
    task.status = "error"
    task.qc_status = "blocked" if blocked else ""
    task.status_message = "质检未通过" if blocked else "处理失败"
    task.error_message = message.strip() or "未返回具体原因，请查看运行日志。"


def apply_result(task: EpisodeTask, result: PipelineResult) -> None:
    qc = result.delivery_qc
    task.progress = 1.0
    task.media_info = result.media_info
    task.qc_status = qc.get("status", "")
    task.error_message = ""
    if task.qc_status == "blocked":
        reasons = list(
            dict.fromkeys(
                item["message"]
                for item in qc.get("issues", [])
                if item.get("level") == "block" and item.get("message")
            )
        )
        message = "；".join(reasons[:2]) or "请打开异常检查，核对字幕和音频。"
        if len(reasons) > 2:
            message += f"（共 {len(reasons)} 项）"
        mark_failed(task, message, blocked=True)
        return
    task.status = "done"
    if task.qc_status == "review":
        count = sum(i.get("level") == "review" for i in qc.get("issues", []))
        task.status_message = f"已导出，{count} 项需复核" if count else "已导出，需复核"
    elif task.qc_status == "awaiting_confirmation":
        task.status_message = f"文稿有 {len(qc.get('issues', []))} 处待确认，暂未导出"
    elif task.qc_status == "preview":
        task.status_message = "仅预览，尚未精修导出"
    elif task.qc_status == "pending":
        task.status_message = "编辑已保存，待重新导出"
    else:
        task.status_message = "处理完成"


def task_status_label(task: EpisodeTask) -> str:
    if task.status == "done":
        return {
            "review": "需复核",
            "pending": "待导出",
            "preview": "已预览",
            "awaiting_confirmation": "待确认",
        }.get(task.qc_status, "已完成")
    if task.status == "error":
        return "质检阻止" if task.qc_status == "blocked" else "失败"
    if task.status == "running":
        return f"{int(task.progress * 100)}%"
    return {"pending": "待处理", "cancelled": "已取消"}.get(task.status, task.status)


@dataclass
class BatchRun:
    """Only this run's members can be failed, cancelled or sent for return."""

    tasks: dict[str, EpisodeTask]
    last_percent: int = 0

    @classmethod
    def start(cls, targets: list[EpisodeTask]) -> BatchRun:
        for task in targets:
            reset_task(task, "已排队")
        return cls({task.task_id: task for task in targets})

    def progress(self, task_id: str, fraction: float, message: str) -> int:
        task = self.tasks[task_id]
        task.status = "running"
        task.progress = max(task.progress, min(1.0, max(0.0, fraction)))
        task.status_message = message
        completed = sum(
            1.0 if t.status in {"done", "error"} else t.progress
            for t in self.tasks.values()
        )
        self.last_percent = max(
            self.last_percent, min(99, int(100 * completed / len(self.tasks)))
        )
        return self.last_percent

    def finish(self, cancelled: bool) -> str:
        for task in self.tasks.values():
            if task.status not in {"running", "pending"}:
                continue
            if cancelled:
                task.status = "cancelled"
                task.status_message = "本批已取消"
            else:
                mark_failed(task, "后台任务中断，未收到处理结果。请重试本集。")
        tasks = self.tasks.values()
        waiting = sum(
            t.status == "done" and t.qc_status == "awaiting_confirmation" for t in tasks
        )
        done = sum(t.status == "done" for t in tasks) - waiting
        review = sum(t.status == "done" and t.qc_status == "review" for t in tasks)
        failed = sum(t.status == "error" for t in tasks)
        stopped = sum(t.status == "cancelled" for t in tasks)
        summary = f"本批 {len(self.tasks)} 集 · 完成 {done}"
        if review:
            summary += f"（其中 {review} 集需复核）"
        if waiting:
            summary += f" · {waiting} 集待确认（暂未导出）"
        if failed:
            summary += f" · 失败 {failed}"
        if stopped:
            summary += f" · 已取消 {stopped}"
        return summary
