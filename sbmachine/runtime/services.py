"""管理 VLM / GPT-SoVITS 的健康检查、自有进程树和调试日志。"""
from __future__ import annotations

import os
import signal
import subprocess
import time

import requests
import yaml

from sbmachine.runtime.io import require_path

if os.name == "nt":
    import ctypes
    from ctypes import wintypes

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    _kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    _kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    _kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _kernel32.TerminateJobObject.restype = wintypes.BOOL
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _kernel32.CloseHandle.restype = wintypes.BOOL
    _ntdll = ctypes.WinDLL("ntdll")
    _ntdll.NtResumeProcess.argtypes = [wintypes.HANDLE]
    _ntdll.NtResumeProcess.restype = wintypes.LONG
    _CREATE_SUSPENDED = 0x00000004


def _log_print(msg: str) -> None:
    if os.environ.get("AI6657_DEBUG_PHASE3") == "1":
        print(msg, flush=True)


def sovits_api_url(config: dict) -> str:
    """TTS 客户端与服务健康检查共用的 API 地址解析。"""
    api_config = config.get("api", {})
    host = os.getenv("GPT_SOVITS_API_HOST") or api_config.get("host", "127.0.0.1")
    port = int(os.getenv("GPT_SOVITS_API_PORT") or api_config.get("port", 9880))
    return f"http://{host}:{port}"


class ServiceManager:
    def __init__(self, config: dict) -> None:
        self.config = config
        self._procs: dict[str, subprocess.Popen] = {}
        self._log_fhs: dict[str, object] = {}
        self._jobs: dict[str, int] = {}
        self._svc_cfg: dict = (config.get("runtime") or {}).get("services", {})


    # ── 健康轮询 ──

    @staticmethod
    def _matches_identity(response: requests.Response, identity: dict) -> bool:
        if response.status_code != 200:
            return False
        try:
            payload = response.json()
        except (requests.JSONDecodeError, ValueError):
            return False
        service = identity.get("service")
        if service == "vlm":
            return isinstance(payload, dict) and payload.get("service") == "ai-6657-vlm" and payload.get("status") == "ok"
        if service == "sovits":
            paths = payload.get("paths") if isinstance(payload, dict) else None
            return isinstance(paths, dict) and "/tts" in paths
        return False

    @staticmethod
    def _poll_health(
        url: str,
        timeout_sec: int,
        interval: float = 2.0,
        identity: dict | None = None,
    ) -> bool:
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            try:
                response = requests.get(url, timeout=3)
                if identity is not None and ServiceManager._matches_identity(response, identity):
                    return True
            except requests.RequestException:
                pass
            time.sleep(interval)
        return False

    # ── 健康检查 URL 推导 ──

    def _health_url(self, name: str) -> str:
        """返回给定服务名的健康检查 URL。"""
        if name == "vlm":
            return "http://127.0.0.1:23333/health"

        if name == "sovits":
            tts_runtime = self.config.get("tts_runtime") or {}
            if not tts_runtime:
                phase4 = self.config.get("phase4") or {}
                config_path = require_path(
                    phase4.get("tts_config", "audio_service/gpt_sovits_runtime.yaml"),
                    "phase4.tts_config",
                )
                with config_path.open(encoding="utf-8") as stream:
                    tts_runtime = yaml.safe_load(stream) or {}
            return f"{sovits_api_url(tts_runtime)}/openapi.json"

        raise ValueError(f"unknown service identity: {name}")

    def _health_identity(self, name: str) -> dict:
        if name in {"vlm", "sovits"}:
            return {"service": name}
        raise ValueError(f"unknown service identity: {name}")

    # ── 启动 ──

    def start(self, name: str) -> None:
        if name in self._procs:
            return
        svc = self._svc_cfg.get(name, {})
        if not svc.get("enabled", True):
            _log_print(f"[services] {name} disabled in config, skip")
            return
        cmd = svc.get("start", "")
        if not cmd:
            _log_print(f"[services] {name} has no start command, skip")
            return

        timeout = int(svc.get("startup_timeout_sec", 60))
        _log_print(f"[services] start {name}: {cmd}")

        # 若服务已在运行（用户手动启动过），直接 health 确认即可
        health_url = self._health_url(name)
        identity = self._health_identity(name)
        already_up = self._poll_health(health_url, timeout_sec=3, interval=1.0, identity=identity)
        if already_up:
            _log_print(f"[services] {name} already up (skipping spawn)")
            # 记为 None 标记"已就绪但非我们启动"，stop 时不 kill
            self._procs[name] = None  # type: ignore[assignment]
        else:
            from sbmachine.common import PROJECT_ROOT
            debug = os.environ.get("AI6657_DEBUG_PHASE3") == "1"
            log_fh = subprocess.DEVNULL
            if debug:
                tmp_dir = PROJECT_ROOT / "tmp"
                tmp_dir.mkdir(parents=True, exist_ok=True)
                log_fh = open(tmp_dir / f"{name}.log", "w")
                self._log_fhs[name] = log_fh
            proc = subprocess.Popen(
                cmd,
                shell=True,
                cwd=str(PROJECT_ROOT),
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                creationflags=(subprocess.CREATE_NO_WINDOW | _CREATE_SUSPENDED) if os.name == "nt" else 0,
                start_new_session=os.name != "nt",
            )
            self._procs[name] = proc
            if os.name == "nt":
                # shell 在归入 Job 前不执行，防止快速退出或派生进程逃过所有权记录。
                job = _kernel32.CreateJobObjectW(None, None)
                if not job:
                    raise ctypes.WinError(ctypes.get_last_error())
                self._jobs[name] = job
                if not _kernel32.AssignProcessToJobObject(job, int(proc._handle)):
                    raise ctypes.WinError(ctypes.get_last_error())
                status = _ntdll.NtResumeProcess(int(proc._handle))
                if status < 0:
                    raise OSError(f"cannot resume owned service {name}: NTSTATUS {status & 0xffffffff:#x}")
            if not self._poll_health(health_url, timeout, identity=identity):
                self.stop(name)
                raise RuntimeError(
                    f"[services] {name} did not become healthy within {timeout}s. "
                    + (f"Check tmp/{name}.log for details." if debug else "Re-run with --debug for service logs.")
                )

        _log_print(f"[services] {name} healthy")


    # ── 停止 ──

    def stop(self, name: str) -> None:
        proc = self._procs.get(name)
        log_fh = self._log_fhs.pop(name, None)
        try:
            if proc is None:
                self._procs.pop(name, None)
                return  # 借用用户已有服务，不取得停止权限。
            _log_print(f"[services] stop {name}")
            if os.name == "nt":
                if proc.poll() is None:
                    # shell=True 的句柄只是 cmd；必须一起回收它启动的模型和 worker。
                    result = subprocess.run(
                        ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                        capture_output=True, text=True, errors="replace", timeout=15,
                        creationflags=subprocess.CREATE_NO_WINDOW,
                    )
                    if result.returncode and proc.poll() is None:
                        raise RuntimeError(f"cannot stop owned service {name}: {result.stderr.strip()}")
                job = self._jobs.get(name)
                if job is not None:
                    # Job 保留全部子孙的归属，shell 和中间父进程退出也不丢失。
                    if not _kernel32.TerminateJobObject(job, 1):
                        raise ctypes.WinError(ctypes.get_last_error())
                proc.wait(timeout=5)
                if job is not None:
                    if not _kernel32.CloseHandle(job):
                        raise ctypes.WinError(ctypes.get_last_error())
                    self._jobs.pop(name)
            else:
                # start_new_session 使进程组归本次启动所有，不影响手动启动的服务。
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
                finally:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                proc.wait(timeout=5)
            # 停止失败时保留所有权，供外层 finally 再次清理。
            self._procs.pop(name, None)
        finally:
            if log_fh is not None:
                log_fh.close()

    def stop_all(self) -> None:
        failures = []
        for name in list(self._procs):
            try:
                self.stop(name)
            except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                failures.append((name, exc))
        if failures:
            details = "; ".join(f"{name}: {exc}" for name, exc in failures)
            raise RuntimeError(f"service cleanup failed: {details}") from failures[0][1]
