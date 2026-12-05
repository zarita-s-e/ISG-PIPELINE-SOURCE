"""Asynchronous, failure-isolated webhook telemetry for PipeTwin-450 Kaggle runs.

Implements SPEC-KAGGLE-TRAIN-V1.0 telemetry over Python stdlib ``urllib.request``
(zero third-party SDK dependencies):
- ``ntfy.sh``: single HTTP POST to ``NTFY_TOPIC_URL``.
- Telegram Bot API: HTTPS POST to ``https://api.telegram.org/bot<TOKEN>/sendMessage``
  using ``TELEGRAM_BOT_TOKEN`` and ``TELEGRAM_CHAT_ID``.

Credentials are read from ``kaggle_secrets.UserSecretsClient()`` with environment
variable fallback, degrading gracefully to stdout-only when absent. Webhook errors
are logged and never abort training.
"""

from __future__ import annotations

import json
import math
import threading
from typing import Any, Callable, Dict, List, Mapping, Optional
import urllib.request

from .persistence import get_secret, normalize_arch


ARCH_DISPLAY_NAMES: Dict[str, str] = {
    "pi_gru": "PI-GRU",
    "pi_lstm": "PI-LSTM",
    "fno_film": "FNO-FiLM",
    "transformer": "Transformer",
}


def display_arch_name(arch: str) -> str:
    """Return human-readable display label for an architecture key."""
    try:
        key = normalize_arch(arch)
        return ARCH_DISPLAY_NAMES.get(key, key.upper())
    except ValueError:
        return str(arch)


def _fmt_num(val: Optional[float], prec: int = 3) -> str:
    if val is None:
        return "n/a"
    try:
        vf = float(val)
    except (TypeError, ValueError):
        return "n/a"
    if not math.isfinite(vf):
        return "n/a"
    return f"{vf:.{prec}f}"


def _fmt_sec(val: Optional[float]) -> str:
    if val is None:
        return "n/a"
    try:
        vf = float(val)
    except (TypeError, ValueError):
        return "n/a"
    if not math.isfinite(vf):
        return "n/a"
    return f"{int(round(vf))}" if vf >= 10.0 else f"{vf:.1f}"


# ---------------------------------------------------------------------------
# Noise-Free Message Formatters
# ---------------------------------------------------------------------------


def format_session_start(
    arch: str,
    stage: str,
    *,
    kernel_slug: str = "",
    gpus: str = "CPU",
    resumed_info: str = "fresh",
    extra: Optional[str] = None,
) -> str:
    """Format a Session Start notification line."""
    label = display_arch_name(arch)
    parts = [f"[{label} {stage} | START]"]
    if kernel_slug:
        parts.append(f"kernel={kernel_slug}")
    parts.append(f"hw={gpus}")
    parts.append(f"state={resumed_info}")
    if extra:
        parts.append(str(extra))
    return " | ".join(parts)


def format_stage_b_heartbeat(
    arch: str,
    epoch: int,
    max_epochs: int,
    *,
    val_rmse_bar: Optional[float],
    heavy_rmse_bar: Optional[float] = None,
    linepack_rmse_t: Optional[float] = None,
    j_hpo: Optional[float] = None,
    sec_per_epoch: Optional[float] = None,
) -> str:
    """Format a Stage-B progress heartbeat matching SPEC-KAGGLE-TRAIN-V1.0.

    Example:
        ``[PI-GRU Stage-B | ep 020/080] val=0.124 bar (heavy=0.148) | lp=138.4 t | J=0.312 | 58s/ep``
    """
    label = display_arch_name(arch)
    val_s = _fmt_num(val_rmse_bar, 3)
    hv_s = _fmt_num(heavy_rmse_bar, 3)
    lp_s = _fmt_num(linepack_rmse_t, 1)
    j_s = _fmt_num(j_hpo, 3)
    sec_s = _fmt_sec(sec_per_epoch)
    return (
        f"[{label} Stage-B | ep {int(epoch):03d}/{int(max_epochs):03d}] "
        f"val={val_s} bar (heavy={hv_s}) | lp={lp_s} t | J={j_s} | {sec_s}s/ep"
    )


def format_hpo_heartbeat(
    arch: str,
    *,
    trial_number: int,
    n_finished: int,
    n_target: int,
    trial_j_hpo: Optional[float],
    best_j_hpo: Optional[float],
    state: str = "COMPLETE",
    elapsed_h: Optional[float] = None,
    gpu_id: Optional[str] = None,
) -> str:
    """Format a Stage-A Optuna trial completion heartbeat."""
    label = display_arch_name(arch)
    parts = [
        f"[{label} Stage-A | trial {int(n_finished):02d}/{int(n_target):02d}] "
        f"#{int(trial_number):02d} {str(state).upper()}"
    ]
    parts.append(f"J={_fmt_num(trial_j_hpo, 3)} (best={_fmt_num(best_j_hpo, 3)})")
    if gpu_id:
        parts.append(str(gpu_id))
    if elapsed_h is not None and math.isfinite(float(elapsed_h)):
        parts.append(f"{float(elapsed_h):.2f}h")
    return " | ".join(parts)


def format_terminal_event(
    arch: str,
    stage: str,
    status: str,
    *,
    test_rmse_bar: Optional[float] = None,
    test_weymouth_rmse_bar: Optional[float] = None,
    ood_corner_rmse_bar: Optional[float] = None,
    ood_corner_weymouth_rmse_bar: Optional[float] = None,
    best_j_hpo: Optional[float] = None,
    elapsed_h: Optional[float] = None,
    resume_hint: Optional[str] = None,
    error: Optional[BaseException | str] = None,
    extra: Optional[str] = None,
) -> str:
    """Format a terminal event (``COMPLETED``, ``WATCHDOG_PAUSED``, or ``ERROR``)."""
    label = display_arch_name(arch)
    st = str(status).strip().upper()
    parts = [f"[{label} {stage} | {st}]"]

    if st == "COMPLETED":
        if test_rmse_bar is not None:
            w_s = (
                f" (Weymouth={_fmt_num(test_weymouth_rmse_bar, 3)})"
                if test_weymouth_rmse_bar is not None
                else ""
            )
            parts.append(f"test={_fmt_num(test_rmse_bar, 3)} bar{w_s}")
        if ood_corner_rmse_bar is not None:
            w_s = (
                f" (Weymouth={_fmt_num(ood_corner_weymouth_rmse_bar, 3)})"
                if ood_corner_weymouth_rmse_bar is not None
                else ""
            )
            parts.append(f"ood_corner_mhe={_fmt_num(ood_corner_rmse_bar, 3)} bar{w_s}")
        if best_j_hpo is not None:
            parts.append(f"best_J={_fmt_num(best_j_hpo, 3)}")
    elif st == "WATCHDOG_PAUSED":
        if elapsed_h is not None and math.isfinite(float(elapsed_h)):
            parts.append(f"elapsed={float(elapsed_h):.2f}h")
        parts.append("checkpoints flushed & mirror synced")
        if resume_hint:
            parts.append(str(resume_hint))
    elif st == "ERROR":
        if error is not None:
            if isinstance(error, BaseException):
                raw_lines = [ln.strip() for ln in str(error).splitlines() if ln.strip()]
                tail = raw_lines[-1] if raw_lines else ""
                parts.append(f"{type(error).__name__}: {tail}" if tail else type(error).__name__)
            else:
                lines = [ln.strip() for ln in str(error).splitlines() if ln.strip()]
                parts.append(lines[-1] if lines else "Unknown error")
    else:
        if extra:
            parts.append(str(extra))

    if st != "WATCHDOG_PAUSED" and elapsed_h is not None and math.isfinite(float(elapsed_h)):
        parts.append(f"elapsed={float(elapsed_h):.2f}h")
    if extra and st in ("COMPLETED", "WATCHDOG_PAUSED", "ERROR"):
        parts.append(str(extra))

    return " | ".join(parts)


# ---------------------------------------------------------------------------
# Telemetry Notifier (ntfy.sh + Telegram Bot API, Stdout Fallback)
# ---------------------------------------------------------------------------


class TelemetryNotifier:
    """Failure-isolated webhook notifier supporting ``ntfy.sh`` and Telegram Bot API."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        ntfy_topic_url: Optional[str] = None,
        telegram_bot_token: Optional[str] = None,
        telegram_chat_id: Optional[str] = None,
        timeout_s: float = 10.0,
        async_heartbeats: bool = True,
        secret_getter: Optional[Callable[[str], Optional[str]]] = None,
    ) -> None:
        self.enabled = bool(enabled)
        self.timeout_s = float(timeout_s)
        self.async_heartbeats = bool(async_heartbeats)

        getter = secret_getter if secret_getter is not None else get_secret
        self.ntfy_topic_url = ntfy_topic_url if ntfy_topic_url is not None else getter("NTFY_TOPIC_URL")
        self.telegram_bot_token = (
            telegram_bot_token if telegram_bot_token is not None else getter("TELEGRAM_BOT_TOKEN")
        )
        self.telegram_chat_id = (
            telegram_chat_id if telegram_chat_id is not None else getter("TELEGRAM_CHAT_ID")
        )

        self.ntfy_enabled = bool(self.enabled and self.ntfy_topic_url)
        self.telegram_enabled = bool(
            self.enabled and self.telegram_bot_token and self.telegram_chat_id
        )

        self._lock = threading.Lock()
        self._threads: List[threading.Thread] = []
        self.sent_events: List[Dict[str, Any]] = []

    def _post_ntfy(
        self,
        message: str,
        *,
        title: str,
        priority: str = "default",
        tags: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not self.ntfy_enabled or not self.ntfy_topic_url:
            return {"status": "disabled"}
        headers: Dict[str, str] = {
            "Title": title,
            "Priority": priority,
            "Content-Type": "text/plain; charset=utf-8",
        }
        if tags:
            headers["Tags"] = tags
        req = urllib.request.Request(
            url=self.ntfy_topic_url,
            data=message.encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                code = int(getattr(resp, "status", 200))
                return {"status": "ok", "http_status": code}
        except Exception as exc:
            print(f"[TELEMETRY WARN] ntfy.sh POST failed (ignored): {type(exc).__name__}: {exc}")
            return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

    def _post_telegram(self, message: str) -> Dict[str, Any]:
        if not self.telegram_enabled or not self.telegram_bot_token or not self.telegram_chat_id:
            return {"status": "disabled"}
        url = f"https://api.telegram.org/bot{self.telegram_bot_token}/sendMessage"
        payload = json.dumps(
            {
                "chat_id": self.telegram_chat_id,
                "text": message,
                "disable_web_page_preview": True,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url=url,
            data=payload,
            headers={"Content-Type": "application/json; charset=utf-8"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                code = int(getattr(resp, "status", 200))
                return {"status": "ok", "http_status": code}
        except Exception as exc:
            print(f"[TELEMETRY WARN] Telegram POST failed (ignored): {type(exc).__name__}: {exc}")
            return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

    def _dispatch_sync(
        self,
        message: str,
        *,
        event_type: str,
        title: str,
        priority: str,
        tags: Optional[str],
    ) -> Dict[str, Any]:
        transports: Dict[str, Any] = {}
        if self.ntfy_enabled:
            transports["ntfy"] = self._post_ntfy(
                message, title=title, priority=priority, tags=tags
            )
        if self.telegram_enabled:
            transports["telegram"] = self._post_telegram(message)
        rec = {
            "event_type": event_type,
            "title": title,
            "message": message,
            "transports": transports,
        }
        with self._lock:
            self.sent_events.append(rec)
        return rec

    def send(
        self,
        message: str,
        *,
        event_type: str = "info",
        title: str = "PipeTwin-450",
        priority: str = "default",
        tags: Optional[str] = None,
        blocking: bool = True,
    ) -> Dict[str, Any]:
        """Log ``message`` to stdout and dispatch to configured webhooks without raising."""
        print(f"[TELEMETRY] {message}")
        if not self.enabled or (not self.ntfy_enabled and not self.telegram_enabled):
            rec = {
                "event_type": event_type,
                "title": title,
                "message": message,
                "transports": {"stdout": {"status": "ok"}},
            }
            with self._lock:
                self.sent_events.append(rec)
            return rec

        if blocking or not self.async_heartbeats:
            return self._dispatch_sync(
                message,
                event_type=event_type,
                title=title,
                priority=priority,
                tags=tags,
            )

        t = threading.Thread(
            target=self._dispatch_sync,
            args=(message,),
            kwargs={
                "event_type": event_type,
                "title": title,
                "priority": priority,
                "tags": tags,
            },
            daemon=True,
        )
        with self._lock:
            self._threads = [th for th in self._threads if th.is_alive()]
            self._threads.append(t)
        t.start()
        return {
            "event_type": event_type,
            "title": title,
            "message": message,
            "transports": {"async": {"status": "dispatched"}},
        }

    def wait_pending(self, timeout_s: float = 5.0) -> None:
        """Wait briefly for any in-flight background webhook threads to finish."""
        with self._lock:
            pending = list(self._threads)
        for th in pending:
            if th.is_alive():
                th.join(timeout=max(0.1, float(timeout_s)))

    # --- Structured High-Level Event Helpers ---

    def send_session_start(
        self,
        arch: str,
        stage: str,
        *,
        kernel_slug: str = "",
        gpus: str = "CPU",
        resumed_info: str = "fresh",
        extra: Optional[str] = None,
    ) -> Dict[str, Any]:
        msg = format_session_start(
            arch,
            stage,
            kernel_slug=kernel_slug,
            gpus=gpus,
            resumed_info=resumed_info,
            extra=extra,
        )
        return self.send(
            msg,
            event_type="SESSION_START",
            title=f"PipeTwin-450 {display_arch_name(arch)} {stage} Start",
            priority="default",
            tags="rocket",
            blocking=True,
        )

    def send_stage_b_heartbeat(
        self,
        arch: str,
        epoch: int,
        max_epochs: int,
        *,
        val_rmse_bar: Optional[float],
        heavy_rmse_bar: Optional[float] = None,
        linepack_rmse_t: Optional[float] = None,
        j_hpo: Optional[float] = None,
        sec_per_epoch: Optional[float] = None,
        blocking: Optional[bool] = None,
    ) -> Dict[str, Any]:
        msg = format_stage_b_heartbeat(
            arch,
            epoch,
            max_epochs,
            val_rmse_bar=val_rmse_bar,
            heavy_rmse_bar=heavy_rmse_bar,
            linepack_rmse_t=linepack_rmse_t,
            j_hpo=j_hpo,
            sec_per_epoch=sec_per_epoch,
        )
        eff_blocking = (not self.async_heartbeats) if blocking is None else bool(blocking)
        return self.send(
            msg,
            event_type="PROGRESS_HEARTBEAT",
            title=f"PipeTwin-450 {display_arch_name(arch)} Stage-B",
            priority="low",
            tags="chart_with_downwards_trend",
            blocking=eff_blocking,
        )

    def send_hpo_heartbeat(
        self,
        arch: str,
        *,
        trial_number: int,
        n_finished: int,
        n_target: int,
        trial_j_hpo: Optional[float],
        best_j_hpo: Optional[float],
        state: str = "COMPLETE",
        elapsed_h: Optional[float] = None,
        gpu_id: Optional[str] = None,
        blocking: Optional[bool] = None,
    ) -> Dict[str, Any]:
        msg = format_hpo_heartbeat(
            arch,
            trial_number=trial_number,
            n_finished=n_finished,
            n_target=n_target,
            trial_j_hpo=trial_j_hpo,
            best_j_hpo=best_j_hpo,
            state=state,
            elapsed_h=elapsed_h,
            gpu_id=gpu_id,
        )
        eff_blocking = (not self.async_heartbeats) if blocking is None else bool(blocking)
        return self.send(
            msg,
            event_type="PROGRESS_HEARTBEAT",
            title=f"PipeTwin-450 {display_arch_name(arch)} Stage-A HPO",
            priority="low",
            tags="mag",
            blocking=eff_blocking,
        )

    def send_completed(
        self,
        arch: str,
        stage: str,
        *,
        test_rmse_bar: Optional[float] = None,
        test_weymouth_rmse_bar: Optional[float] = None,
        ood_corner_rmse_bar: Optional[float] = None,
        ood_corner_weymouth_rmse_bar: Optional[float] = None,
        best_j_hpo: Optional[float] = None,
        elapsed_h: Optional[float] = None,
        extra: Optional[str] = None,
    ) -> Dict[str, Any]:
        self.wait_pending(timeout_s=3.0)
        msg = format_terminal_event(
            arch,
            stage,
            "COMPLETED",
            test_rmse_bar=test_rmse_bar,
            test_weymouth_rmse_bar=test_weymouth_rmse_bar,
            ood_corner_rmse_bar=ood_corner_rmse_bar,
            ood_corner_weymouth_rmse_bar=ood_corner_weymouth_rmse_bar,
            best_j_hpo=best_j_hpo,
            elapsed_h=elapsed_h,
            extra=extra,
        )
        return self.send(
            msg,
            event_type="COMPLETED",
            title=f"PipeTwin-450 {display_arch_name(arch)} {stage} COMPLETED",
            priority="high",
            tags="white_check_mark",
            blocking=True,
        )

    def send_watchdog_paused(
        self,
        arch: str,
        stage: str,
        *,
        elapsed_h: float,
        resume_hint: Optional[str] = None,
        extra: Optional[str] = None,
    ) -> Dict[str, Any]:
        self.wait_pending(timeout_s=3.0)
        msg = format_terminal_event(
            arch,
            stage,
            "WATCHDOG_PAUSED",
            elapsed_h=elapsed_h,
            resume_hint=resume_hint,
            extra=extra,
        )
        return self.send(
            msg,
            event_type="WATCHDOG_PAUSED",
            title=f"PipeTwin-450 {display_arch_name(arch)} {stage} WATCHDOG PAUSED",
            priority="high",
            tags="hourglass",
            blocking=True,
        )

    def send_error(
        self,
        arch: str,
        stage: str,
        error: BaseException | str,
        *,
        elapsed_h: Optional[float] = None,
        extra: Optional[str] = None,
    ) -> Dict[str, Any]:
        self.wait_pending(timeout_s=3.0)
        msg = format_terminal_event(
            arch,
            stage,
            "ERROR",
            error=error,
            elapsed_h=elapsed_h,
            extra=extra,
        )
        return self.send(
            msg,
            event_type="ERROR",
            title=f"PipeTwin-450 {display_arch_name(arch)} {stage} ERROR",
            priority="urgent",
            tags="rotating_light",
            blocking=True,
        )


def describe_hardware() -> str:
    """Return a concise GPU/CPU hardware label (e.g. ``2x Tesla T4`` or ``CPU``)."""
    try:
        import torch

        if torch.cuda.is_available():
            count = int(torch.cuda.device_count())
            name = str(torch.cuda.get_device_name(0))
            return f"{count}x {name}" if count > 1 else name
    except Exception:
        pass
    return "CPU"


__all__ = [
    "ARCH_DISPLAY_NAMES",
    "TelemetryNotifier",
    "describe_hardware",
    "display_arch_name",
    "format_hpo_heartbeat",
    "format_session_start",
    "format_stage_b_heartbeat",
    "format_terminal_event",
]
