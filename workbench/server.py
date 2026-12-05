"""Web 全流程与 P2 人工选段控制台服务端入口。"""
from __future__ import annotations

import argparse
from fcntl import LOCK_EX, LOCK_NB, flock
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import NamedTemporaryFile
from threading import BoundedSemaphore, Lock
from urllib.parse import urlsplit

WEB_ROOT = Path(__file__).resolve().parent
if str(WEB_ROOT) not in sys.path:
    sys.path.insert(0, str(WEB_ROOT))
if str(WEB_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(WEB_ROOT.parent))

from core.config_loader import ConfigError
from config_editor import ConfigRegistry
from model import InvalidEdit, Run, apply_edit, parse_specs
from pipeline_runner import PipelineRunner

DEFAULT_DURATION_MIN_SEC = 60.0
DEFAULT_DURATION_MAX_SEC = 180.0
STATIC_FILES = {
    '/': 'index.html', '/app.js': 'app.js', '/style.css': 'style.css',
    '/config': 'config.html', '/config.js': 'config.js', '/config.css': 'config.css',
}
CHUNK_SIZE = 256 * 1024
_LOOPBACK_HOST_RE = re.compile(r'(?:127\.0\.0\.1|localhost)(?::[0-9]+)?')
_VALID_HOST_RE = re.compile(r'[A-Za-z0-9.\[\]-]+(?::[0-9]+)?')


def encode_json(document):
    return (json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode()


def write_atomic(path, payload, *, mode=None):
    # 同目录替换保证读者只看见完整版本，成功或出错后都清理临时文件。
    with NamedTemporaryFile(dir=path.parent, prefix=f'.{path.name}.', delete=False) as stream:
        pending = Path(stream.name)
        try:
            stream.write(payload)
            stream.flush()
            if mode is not None:
                os.fchmod(stream.fileno(), mode)
            os.fsync(stream.fileno())
            os.replace(pending, path)
        finally:
            pending.unlink(missing_ok=True)


class WorkbenchServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port, runs, state_dir, configs=None, *, host='127.0.0.1'):
        self.bind_host = host
        self.runs = runs
        self.state_dir = state_dir
        self.configs = configs if configs is not None else ConfigRegistry(WEB_ROOT.parent, {})
        self.duration_min_sec = DEFAULT_DURATION_MIN_SEC
        self.duration_max_sec = DEFAULT_DURATION_MAX_SEC
        self.config_lock = Lock()
        self.edit_lock = Lock()
        self.runs_lock = Lock()
        self.thumbnail_slots = BoundedSemaphore(2)
        self.pipeline = PipelineRunner(
            runs=self.runs,
            runs_lock=self.runs_lock,
            configs=self.configs,
            state_dir=self.state_dir,
        )
        super().__init__((host, port), WorkbenchHandler)

    def get_run(self, name):
        with self.runs_lock:
            return self.runs.get(name)

    def list_runs(self):
        with self.runs_lock:
            return list(self.runs)

    def snapshot(self, run, state):
        path = self.export_path(run)
        recorded = path.read_bytes() if path.exists() else None
        current = False
        if recorded:
            try:
                current = recorded == encode_json(run.manifest(state))
            except InvalidEdit:
                pass  # 草稿可以尚未满足提交条件。
        return dict(state=state, video_name=run.video.name, p1_path=str(run.p1),
                    duration_min_sec=self.duration_min_sec, duration_max_sec=self.duration_max_sec,
                    submitted=bool(recorded), export_current=current)

    def export_path(self, run):
        return self.state_dir / f'{run.export_name}.p2-selection.json'


class WorkbenchHandler(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(30)
        super().setup()

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        self._dispatch(self._read)

    def do_POST(self):
        self._dispatch(self._change)

    def _dispatch(self, route):
        try:
            host = self.headers.get('Host', '')
            if self.server.bind_host in {'127.0.0.1', 'localhost'}:
                if not _LOOPBACK_HOST_RE.fullmatch(host):
                    self._error(403, '请用本机地址或 SSH 本地端口转发访问。')
                    return
            elif not _VALID_HOST_RE.fullmatch(host):
                self._error(403, '无效的请求 Host。')
                return
            route(urlsplit(self.path).path)
        except (InvalidEdit, ConfigError) as exc:
            self._error(400, str(exc))
        except RuntimeError as exc:
            self._error(409, str(exc))
        except (ConnectionError, TimeoutError):
            self.close_connection = True
        except ValueError as exc:
            self._error(400, str(exc))
        except (OSError, KeyError) as exc:
            self.log_error('工作台请求失败：%s', exc)
            self._error(500, '读取或保存失败，请查看服务日志。')

    def _headers(self, status, content_type, length, headers=None):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(length))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Content-Security-Policy', "default-src 'self'; frame-ancestors 'none'; base-uri 'none'")
        if headers:
            for name, value in headers.items():
                self.send_header(name, value)
        self.end_headers()

    def _send(self, status, payload, content_type='application/json; charset=utf-8', headers=None):
        self._headers(status, content_type, len(payload), headers)
        if self.command != 'HEAD':
            self.wfile.write(payload)

    def _json(self, document, status=200):
        self._send(status, encode_json(document))

    def _error(self, status, message):
        self._json({'error': message}, status)

    def _read(self, path):
        if path in STATIC_FILES:
            file = WEB_ROOT / STATIC_FILES[path]
            self._send(200, file.read_bytes(), f'{mimetypes.guess_type(file)[0]}; charset=utf-8')
            return
        if path == '/api/runs':
            self._json(self.server.list_runs())
            return
        if path == '/api/pipeline/state':
            self._json(self.server.pipeline.snapshot())
            return
        if path == '/api/pipeline/events':
            self._sse_events()
            return
        media_match = re.fullmatch(r'/api/pipeline/media/([\w-]+)/([^/]+)', path)
        if media_match:
            media_file = self.server.pipeline.resolve_media_file(media_match[1], media_match[2])
            if media_file is None:
                self._error(404, '找不到该成片文件。')
                return
            mime = mimetypes.guess_type(media_file)[0] or 'application/octet-stream'
            self._stream_media(media_file, mime)
            return
        if path == '/api/configs':
            self._json(self.server.configs.listing())
            return
        if path.startswith('/api/configs/'):
            self._config(path.removeprefix('/api/configs/'))
            return
        match = re.fullmatch(r'/api/runs/([\w-]+)(?:/(video|thumbnail|download)(?:/([0-9]+[ab]*(?:\.[0-9]+)*))?)?', path)
        run = self.server.get_run(match[1]) if match else None
        if not match or run is None:
            self._error(404, '找不到该运行或资源。')
            return
        resource, part_id = match[2], match[3]
        if resource == 'video' and not part_id:
            self._video(run)
        elif resource == 'thumbnail' and part_id:
            if self.command == 'HEAD':
                # 缩略图须现场转码，HEAD 探测不应拉起 ffmpeg。
                self._send(405, encode_json({'error': '缩略图仅支持 GET。'}), headers={'Allow': 'GET'})
                return
            with self.server.edit_lock:
                state = run.load_draft(self.server.state_dir)
                part = state['parts'].get(part_id)
                # 锁内只取浅拷贝，ffmpeg 不在锁内跑。
                part = dict(part) if part is not None else None
            if part is None:
                self._error(404, '找不到该片段。')
                return
            self._thumbnail(run, part)
        elif resource == 'download' and not part_id:
            export = self.server.export_path(run)
            if not export.exists():
                self._error(404, '请先提交清单。')
                return
            self._send(200, export.read_bytes(), headers={
                'Content-Disposition': f'attachment; filename="{export.name}"',
            })
        elif resource is None:
            with self.server.edit_lock:
                state = run.load_draft(self.server.state_dir)
                snapshot = self.server.snapshot(run, state)
            self._json(snapshot)
        else:
            self._error(404, '找不到该资源。')

    def _read_edit(self, limit):
        origin = self.headers.get('Origin')
        same_origin = f"http://{self.headers['Host']}"
        if origin is not None and origin != same_origin:
            self._error(403, '禁止跨站修改。')
            return None
        if self.headers.get_content_type() != 'application/json':
            self._error(415, '请求须为 JSON。')
            return None
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= limit:
                raise ValueError('invalid length')
            edit = json.loads(self.rfile.read(length))
            if not isinstance(edit, dict):
                raise ValueError('expected object')
            return edit
        except (ValueError, RecursionError):
            raise InvalidEdit('无效编辑请求。') from None

    def _config(self, name):
        registry = self.server.configs
        if name not in registry.locations:
            self._error(404, '找不到已登记的配置。')
            return
        edit = None
        if self.command == 'POST':
            edit = self._read_edit(256 * 1024)
            if edit is None:
                return
            revision = edit.get('revision')
            if not isinstance(revision, str) or not re.fullmatch(r'[0-9a-f]{64}', revision):
                raise InvalidEdit('无效的配置版本。')
        with self.server.config_lock:
            if edit is None:
                document = registry.read(name)
                saved, conflict = False, False
            else:
                document, saved, conflict = registry.save(name, edit, write_atomic)
            if conflict:
                self._error(409, '文件已更新。请重新载入后再修改。')
                return
            snapshot = registry.snapshot(name, document)
        self._json(dict(snapshot, saved=saved))

    def _change(self, path):
        if path.startswith('/api/configs/'):
            self._config(path.removeprefix('/api/configs/'))
            return
        if path.startswith('/api/pipeline/'):
            self._pipeline_post(path)
            return
        match = re.fullmatch(r'/api/runs/([\w-]+)/(edit|submit)', path)
        run = self.server.get_run(match[1]) if match else None
        if not match or run is None:
            self._error(404, '找不到该运行。')
            return
        edit = self._read_edit(8192)
        if edit is None:
            return
        if type(edit.get('revision')) is not int or (
            match[2] == 'edit' and not isinstance(edit.get('action'), str)
        ):
            raise InvalidEdit('无效编辑请求。')
        with self.server.edit_lock:
            state = run.load_draft(self.server.state_dir)
            if edit['revision'] != state['revision']:
                conflict = True
            else:
                conflict = False
                if match[2] == 'edit':
                    apply_edit(state, edit)
                    write_atomic(run.draft_path(self.server.state_dir), encode_json(state))
                else:
                    manifest = run.manifest(state)
                    write_atomic(self.server.export_path(run), encode_json(manifest))
            snapshot = self.server.snapshot(run, state)
        if conflict:
            snapshot['error'] = '草稿已在另一页面更新，已载入最新版本，请重试操作。'
        self._json(snapshot, 409 if conflict else 200)

    def _thumbnail(self, run, part):
        start, end = part['start_sec'], part['end_sec']
        seek = start + min(3, (end - start) / 2)
        with self.server.thumbnail_slots:
            try:
                frame = subprocess.run([
                    'ffmpeg', '-v', 'error', '-nostdin', '-threads', '2', '-ss', str(seek),
                    '-i', str(run.video), '-map', '0:v:0', '-frames:v', '1',
                    '-filter_threads', '1', '-vf', 'scale=240:-2', '-threads', '1',
                    '-c:v', 'mjpeg', '-f', 'image2pipe', 'pipe:1',
                ], capture_output=True, check=True, timeout=12).stdout
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                self.log_error('缩略图生成失败：%s %s %s', run.name, seek, exc)
                self._error(502, '缩略图生成失败。')
                return
        if not frame:
            self._error(422, '此区间没有可用画面。')
            return
        self._send(200, frame, 'image/jpeg')

    def _pipeline_post(self, path):
        action = path.removeprefix('/api/pipeline/')
        if action not in {'dry-run', 'start', 'continue', 'open-p2', 'reset'}:
            self._error(404, '找不到该控制台操作。')
            return
        payload = self._read_edit(32 * 1024)
        if payload is None:
            return
        runner = self.server.pipeline
        if action == 'dry-run':
            snapshot = runner.run_dry_run(payload)
        elif action == 'start':
            snapshot = runner.start_run(payload)
        elif action == 'continue':
            snapshot = runner.continue_pass2(payload)
        elif action == 'open-p2':
            snapshot = runner.open_p2(payload.get('run_name'))
        else:
            snapshot = runner.set_idle()
        self._json(snapshot)

    def _sse_events(self):
        runner = self.server.pipeline
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Connection', 'keep-alive')
        self.end_headers()
        self.request.settimeout(None)
        last_seq = -1
        try:
            while True:
                snapshot = runner.snapshot()
                curr_seq = snapshot['seq']
                busy = snapshot['busy']
                if curr_seq != last_seq or busy:
                    payload = json.dumps(snapshot, ensure_ascii=False, allow_nan=False)
                    self.wfile.write(f'data: {payload}\n\n'.encode('utf-8'))
                    last_seq = curr_seq
                else:
                    self.wfile.write(b': keepalive\n\n')
                self.wfile.flush()
                runner.wait_for_update(last_seq, timeout=1.0 if busy else 10.0)
        except (BrokenPipeError, ConnectionResetError, OSError):
            self.close_connection = True

    def _video(self, run):
        mime = 'video/webm' if run.video.suffix.lower() == '.webm' else 'video/mp4'
        self._stream_media(run.video, mime)

    def _stream_media(self, media_path, mime):
        with media_path.open('rb') as stream:
            size = os.fstat(stream.fileno()).st_size
            start, end = 0, size - 1
            status, headers = 200, {'Accept-Ranges': 'bytes'}
            requested = self.headers.get('Range')
            if requested is not None:
                interval = re.fullmatch(r'bytes=([0-9]{0,20})-([0-9]{0,20})', requested)
                if interval and interval[1]:
                    start = int(interval[1])
                    if interval[2]:
                        end = min(end, int(interval[2]))
                elif interval and interval[2]:
                    start = max(0, size - int(interval[2]))
                if not interval or not (interval[1] or interval[2]) or start > end:
                    self._send(416, b'', headers={'Content-Range': f'bytes */{size}'})
                    return
                status = 206
                headers['Content-Range'] = f'bytes {start}-{end}/{size}'
            remaining = end - start + 1
            self._headers(status, mime, remaining, headers)
            if self.command == 'HEAD':
                return
            stream.seek(start)
            while remaining:
                chunk = stream.read(min(remaining, CHUNK_SIZE))
                if not chunk:
                    self.close_connection = True
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)


def _default_configs(root):
    entries = {}
    main_cfg = root / 'config' / 'pipeline.yaml'
    if main_cfg.is_file():
        entries['pipeline'] = main_cfg
    wb_dir = root / 'config' / 'workbench'
    if wb_dir.is_dir():
        for yaml_file in sorted(wb_dir.glob('*.yaml')):
            stem = re.sub(r'[^A-Za-z0-9_-]+', '-', yaml_file.stem).strip('-')
            if stem and stem not in entries:
                entries[stem] = yaml_file
    return entries


def main():
    parser = argparse.ArgumentParser(description='6657 全流程 Web 控制台')
    parser.add_argument('--run', action='append', default=[], metavar='NAME=PATH',
                        help='场次=运行根目录；p1_rough_segments.json 同时提供视频路径和边界，可多次给出')
    parser.add_argument('--video', action='append', default=[], metavar='NAME=PATH',
                        help='用指定视频覆盖 p1_rough_segments.json 中记录的视频路径')
    parser.add_argument('--config', action='append', default=[], metavar='NAME=WORKTREE_YAML',
                        help='显式登记可编辑和可启动的工区管线 YAML，可多次给出')
    parser.add_argument('--config-path-option', action='append', default=[], metavar='VALUE',
                        help='增加一个配置页路径候选值，可多次给出')
    parser.add_argument('--config-model-option', action='append', default=[], metavar='VALUE',
                        help='增加一个配置页模型候选值，可多次给出')
    parser.add_argument('--state-dir', type=Path, default=WEB_ROOT.parent / 'output' / 'workbench')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=18765)
    args = parser.parse_args()
    locations = parse_specs(parser, args.run)
    videos = parse_specs(parser, args.video)
    config_locations = parse_specs(parser, args.config)
    if not locations and not config_locations:
        config_locations = _default_configs(WEB_ROOT.parent)
    if not locations and not config_locations:
        parser.error('至少提供一个 --run 或 --config。')
    if videos.keys() - locations.keys():
        parser.error('--video 的名称须对应一个 --run')
    try:
        configs = ConfigRegistry(WEB_ROOT.parent, config_locations, args.config_path_option, args.config_model_option)
        runs = {name: Run.load(name, location, videos.get(name)) for name, location in locations.items()}
        state_dir = args.state_dir.expanduser().resolve()
        state_dir.mkdir(parents=True, exist_ok=True)
        # 锁目录 inode，不另留锁文件。多个端口不能同时编辑同一份草稿。
        fd = os.open(state_dir, os.O_RDONLY | os.O_DIRECTORY)
        try:
            flock(fd, LOCK_EX | LOCK_NB)
            with WorkbenchServer(args.port, runs, state_dir, configs, host=args.host) as server:
                print(
                    f'控制台已启动 http://{args.host}:{server.server_port}，草稿与清单位于 {state_dir}',
                    flush=True,
                )
                server.serve_forever()
        finally:
            os.close(fd)
    except BlockingIOError:
        parser.error('该状态目录已由另一个工作台实例使用。')
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        print('\n工作台已停止。')


if __name__ == '__main__':
    main()
