"""P1 输入、人工编排与 P2 清单。"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path
import re


class InvalidEdit(ValueError):
    """显示在工作台上的输入或编辑错误。"""


def _seconds(value):
    return type(value) in (float, int) and 0 <= value and isfinite(value)


def _positive_int(value):
    return type(value) is int and 1 <= value <= 999999


def _valid_video(video):
    if video.suffix.lower() not in {'.mp4', '.m4v', '.webm'} or not video.is_file():
        return False
    try:
        with video.open('rb'):
            pass
    except OSError:
        return False
    return True


def _segment_rows(payload, source):
    if isinstance(payload, dict) and isinstance(payload.get('segments'), list):
        return payload['segments']
    raise ValueError(f'P1 产物缺少 segments 数组：{source}')


def _original_segments(rows, source):
    original = {}
    for index, row in enumerate(rows, 1):
        if not isinstance(row, dict) or 'start_sec' not in row or 'end_sec' not in row:
            raise ValueError(f'P1 区间须含 start_sec 与 end_sec：{source} 第 {index} 条')
        start, end = row['start_sec'], row['end_sec']
        if not (_seconds(start) and _seconds(end) and start < end):
            raise ValueError(f'无效 P1 区间：{source} 第 {index} 条')
        original[str(index)] = dict(start_sec=start, end_sec=end)
    if not original:
        raise ValueError(f'P1 产物需为非空片段数组：{source}')
    return original


@dataclass
class Run:
    name: str
    p1: Path
    video: Path
    original: dict
    export_name: str

    @classmethod
    def load(cls, name, location, video=None):
        location = location.expanduser().resolve()
        candidate = location
        if location.is_dir():
            sb = location / 'sbmachine'
            base = sb if sb.is_dir() else location
            candidate = base / 'p1_rough_segments.json'
        if not candidate.is_file():
            raise ValueError(f'找不到 P1 产物：{candidate}')
        raw = candidate.read_bytes()
        payload = json.loads(raw)
        export_name = name
        video_from_p1 = None
        if isinstance(payload, dict) and 'segments' in payload and 'video_path' in payload:
            value = payload['video_path']
            if not isinstance(value, str) or not value:
                raise ValueError(f'P1 工作台出口缺少 video_path：{candidate}')
            video_from_p1 = Path(value).expanduser()
            if not video_from_p1.is_absolute():
                raise ValueError(f'P1 工作台出口的 video_path 不是绝对路径：{candidate}')
        chosen = video if video is not None else video_from_p1
        if chosen is None:
            raise ValueError(f'请通过 --video {name}=/绝对路径/源视频.mp4 指定视频：{candidate}')
        video = chosen.expanduser().resolve(strict=True)
        if not _valid_video(video):
            raise ValueError(f'需提供浏览器可播放的 MP4/WebM 文件：{video}')
        rows = _segment_rows(payload, candidate)
        original = _original_segments(rows, candidate)
        return cls(name, candidate, video, original, export_name)

    def draft_path(self, state_dir):
        return state_dir / f'{self.name}.draft.json'

    def load_draft(self, state_dir):
        path = self.draft_path(state_dir)
        if path.exists():
            return json.loads(path.read_text(encoding='utf-8'))
        return dict(revision=0, start_round_no=None, parts=deepcopy(self.original),
                    groups=[], time_order=True)

    def manifest(self, state):
        groups = state['groups']
        if not groups:
            raise InvalidEdit('请至少勾选一个片段。')
        if state['start_round_no'] is None:
            raise InvalidEdit('请设置首个对局的局号。')
        round_numbers = set()
        rounds = []
        for index, group in enumerate(groups):
            round_no = group['round_no'] or state['start_round_no'] + index
            if round_no in round_numbers:
                raise InvalidEdit(f'第 {round_no} 局重复，请改号或合并。')
            round_numbers.add(round_no)
            segments = [state['parts'][part_id] for part_id in group['parts']]
            rounds.append(dict(round_no=round_no, segments=segments))
        return dict(source_video=str(self.video), rounds=rounds)


def _part_order(state, part_id):
    part = state['parts'][part_id]
    return part['start_sec'], part['end_sec'], part_id


def _sort_by_time(state):
    parts = state['parts']
    groups = state['groups']
    groups.sort(key=lambda group: min(parts[part_id]['start_sec'] for part_id in group['parts']))


def _find_group(groups, group_id):
    for index, group in enumerate(groups):
        if group['id'] == group_id:
            return index, group
    raise InvalidEdit('找不到这局，请刷新后重试。')


def _new_group(state, part_id):
    return dict(id=f"g{state['revision'] + 1}", round_no=None, parts=[part_id])


def apply_edit(state, edit):
    action = edit.get('action')
    groups, parts = state['groups'], state['parts']
    if action in {'toggle', 'detach', 'split'}:
        part_id = edit.get('part_id')
        if not isinstance(part_id, str) or part_id not in parts:
            raise InvalidEdit('找不到这个片段，请刷新后重试。')
        owner = next((group for group in groups if part_id in group['parts']), None)
        if action == 'toggle':
            if owner:
                owner['parts'].remove(part_id)
                if not owner['parts']:
                    groups.remove(owner)
            else:
                groups.append(_new_group(state, part_id))
        elif action == 'detach':
            if owner is None or len(owner['parts']) == 1:
                raise InvalidEdit('此片段需要位于一个已合并的对局。')
            owner['parts'].remove(part_id)
            groups.insert(groups.index(owner) + 1, _new_group(state, part_id))
        else:
            cuts = edit.get('cuts_sec')
            part = parts[part_id]
            start, end = part['start_sec'], part['end_sec']
            if not isinstance(cuts, list) or not cuts:
                raise InvalidEdit('请至少标记一个裁剪点。')
            if any(not _seconds(cut) or not start < cut < end for cut in cuts):
                raise InvalidEdit('裁剪点必须在片段起止之间。')
            if len(set(cuts)) != len(cuts):
                raise InvalidEdit('裁剪点不能重复。')
            boundaries = [start, *sorted(cuts), end]
            children = []
            for child_no, (left, right) in enumerate(zip(boundaries, boundaries[1:]), 1):
                child_id = f'{part_id}.{child_no}'
                parts[child_id] = dict(part, start_sec=left, end_sec=right)
                children.append(child_id)
            del parts[part_id]
            if owner:
                index = owner['parts'].index(part_id)
                owner['parts'][index:index + 1] = children
    elif action == 'start':
        number = edit.get('round_no')
        if not _positive_int(number):
            raise InvalidEdit('起始局号须为 1 到 999999 的整数。')
        state['start_round_no'] = number
    elif action == 'time_order':
        state['time_order'] = True
    elif action in {'move', 'rename', 'merge'}:
        index, group = _find_group(groups, edit.get('group_id'))
        if action == 'move':
            direction = edit.get('direction')
            if type(direction) is not int or direction not in {-1, 1} or not 0 <= index + direction < len(groups):
                raise InvalidEdit('无法向这个方向移动。')
            groups[index], groups[index + direction] = groups[index + direction], groups[index]
            state['time_order'] = False
        elif action == 'rename':
            number = edit.get('round_no')
            if number is not None and not _positive_int(number):
                raise InvalidEdit('局号须为 1 到 999999 的整数，留空可恢复自动编号。')
            group['round_no'] = number
        else:
            _, target = _find_group(groups, edit.get('target_id'))
            if target is group:
                raise InvalidEdit('请选择另一局作为合并目标。')
            target['parts'].extend(group['parts'])
            target['parts'].sort(key=lambda part_id: _part_order(state, part_id))
            groups.remove(group)
    else:
        raise InvalidEdit('未知编辑操作。')
    if state['time_order']:
        _sort_by_time(state)
    state['revision'] += 1


def parse_specs(parser, specs):
    entries = {}
    for spec in specs:
        name, _, path = spec.partition('=')
        if not re.fullmatch(r'[A-Za-z0-9_-]+', name) or not path or name in entries:
            parser.error(f'请使用唯一的 名称=路径（名称仅限英文、数字、下划线、连字符）：{spec}')
        entries[name] = Path(path).expanduser()
    return entries
