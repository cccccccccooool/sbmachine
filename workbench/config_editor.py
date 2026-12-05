"""工作台配置注册、YAML 表单和原位编辑。"""

from copy import deepcopy
from fcntl import LOCK_EX, LOCK_NB, flock
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import sys
from stat import S_IMODE

from config_schema import CONFIG_ID_LABELS, build_ui_schema
from model import InvalidEdit


SCALAR_TYPES = {str: 'text', bool: 'bool', int: 'int', float: 'float', type(None): 'null'}
NUMBERS = {'int': r'[+-]?[0-9]+', 'float': r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?'}
MODEL_EXTENSIONS = {'.pt', '.pth', '.onnx', '.gguf', '.safetensors', '.ckpt', '.engine', '.tflite', '.bin'}
YAML_SPECIAL = re.compile(r'[\x7f-\x9f\u2028\u2029\ufeff\ufffe\uffff]')


def suggestion_for(key):
    key = key.lower()
    if re.search(r'(?:^|_)model(?:_|$)', key):
        return 'model'
    if re.search(r'(?:^|_)(?:path|paths|dir|file|root|bin|json|yaml)(?:_|$)', key) or key in {
        'demo', 'video', 'tts_config',
    }:
        return 'path'
    return None


def same_value(left, right):
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return list(left) == list(right) and all(same_value(left[k], right[k]) for k in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(same_value(a, b) for a, b in zip(left, right))
    if isinstance(left, float):
        return left.hex() == right.hex()
    return left == right


def quote(value):
    # YAML 会把部分 Unicode 字符解释为换行或文档标记。
    return YAML_SPECIAL.sub(lambda match: f'\\u{ord(match[0]):04x}', json.dumps(value, ensure_ascii=False))


def scalar_edit(change, original_kind, style, yaml):
    if not isinstance(change, dict):
        raise InvalidEdit('无效的字段修改。')
    kind, value = change.get('kind'), change.get('value')
    if kind not in SCALAR_TYPES.values() or (original_kind != 'null' and kind != original_kind):
        raise InvalidEdit('字段必须保留原有 YAML 类型。')
    if kind == 'null' and value is None:
        return None, 'null'
    if kind == 'bool' and type(value) is bool:
        return value, 'true' if value else 'false'
    if kind in NUMBERS and isinstance(value, str) and re.fullmatch(NUMBERS[kind], value):
        try:
            number = int(value) if kind == 'int' else float(value)
            if kind == 'int':
                return number, str(number)
            if math.isfinite(number):
                # PyYAML 采用 YAML 1.1，需要小数点和显式指数符号。
                text = repr(number)
                head, sep, exponent = text.partition('e')
                return number, (head if '.' in head else head + '.0') + sep + exponent
        except ValueError:
            pass
    if kind == 'text' and isinstance(value, str):
        if any(0xD800 <= ord(char) <= 0xDFFF for char in value):
            raise InvalidEdit('文本包含无效的 Unicode 字符。')
        if not value or YAML_SPECIAL.search(value) or any(ord(char) < 32 for char in value):
            return value, quote(value)
        if style == "'":
            return value, "'" + value.replace("'", "''") + "'"
        if style is None:
            try:
                # 在流式集合中也须保持一个标量，避免逗号等变成分隔符。
                if yaml.safe_load('[' + value + ']') == [value] and yaml.safe_load(value) == value:
                    return value, value
            except yaml.YAMLError:
                pass
        return value, quote(value)
    raise InvalidEdit('字段值无效，请检查数字或所选类型。')


class ConfigDocument:
    def __init__(self, raw):
        import yaml

        self.yaml = yaml
        self.raw = raw
        self.text = raw.decode('utf-8')
        self.lines = self.text.splitlines()
        self.revision = sha256(raw).hexdigest()
        self.fields = {}
        self.suggestions = {'path': set(), 'model': set()}
        try:
            root = yaml.compose(self.text, Loader=yaml.SafeLoader)
            self.data = yaml.safe_load(self.text)
            self.tokens = {token.end_mark.index: token for token in yaml.scan(self.text)
                           if isinstance(token, yaml.ScalarToken)}
            if not isinstance(root, yaml.MappingNode) or not isinstance(self.data, dict):
                raise InvalidEdit('管线 YAML 的顶层须为映射。')
            self.tree = self._tree(root, self.data, (), None, set())
        except (yaml.YAMLError, RecursionError) as exc:
            mark = getattr(exc, 'problem_mark', None)
            location = f'（第 {mark.line + 1} 行）' if mark else ''
            raise InvalidEdit(f'无法解析管线 YAML{location}。') from None

    def _extract_comment(self, key_node, value_node):
        yaml = self.yaml
        key_line = key_node.start_mark.line
        key_col = key_node.start_mark.column
        above = []
        idx = key_line - 1
        while idx >= 0:
            raw_line = self.lines[idx]
            stripped = raw_line.lstrip(' ')
            indent = len(raw_line) - len(stripped)
            if not stripped or not stripped.startswith('#') or indent != key_col:
                break
            cleaned = stripped.lstrip('#').strip()
            if cleaned and not set(cleaned) <= set('-=_*~#'):
                above.append(cleaned)
            idx -= 1
        above.reverse()

        inline = ''
        if isinstance(value_node, yaml.ScalarNode) and value_node.end_mark.line == key_line:
            line_text = self.lines[key_line] if key_line < len(self.lines) else ''
            tail = line_text[value_node.end_mark.column:].lstrip()
            if tail.startswith('#'):
                inline = tail.lstrip('#').strip()
        elif isinstance(value_node, (yaml.MappingNode, yaml.SequenceNode)):
            target_line = value_node.end_mark.line if value_node.flow_style else key_line
            start_col = value_node.end_mark.column if value_node.flow_style else key_node.end_mark.column
            if target_line == key_line and target_line < len(self.lines):
                tail = self.lines[target_line][start_col:]
                if not value_node.flow_style and ':' in tail:
                    tail = tail.split(':', 1)[1]
                tail = tail.lstrip()
                if tail.startswith('#'):
                    inline = tail.lstrip('#').strip()

        parts = [*above]
        if inline:
            parts.append(inline)
        return '\n'.join(parts) if parts else None

    def _tree(self, node, value, path, suggestion, seen):
        yaml = self.yaml
        if id(node) in seen:
            raise InvalidEdit('配置页暂不支持 YAML 别名。')
        seen.add(id(node))
        if isinstance(node, yaml.MappingNode) and isinstance(value, dict):
            keys = [key.value for key, _ in node.value if key.tag == 'tag:yaml.org,2002:str']
            if len(keys) != len(node.value) or keys != list(value):
                raise InvalidEdit('配置映射需要唯一的文本键。')
            return {'kind': 'map', 'children': [
                {
                    'key': key,
                    'comment': self._extract_comment(key_node, child),
                    'node': self._tree(child, value[key], (*path, key), suggestion_for(key), seen),
                }
                for key, (key_node, child) in zip(keys, node.value)
            ]}
        if isinstance(node, yaml.SequenceNode) and isinstance(value, list):
            return {'kind': 'list', 'children': [
                self._tree(child, item, (*path, index), suggestion, seen)
                for index, (child, item) in enumerate(zip(node.value, value))
            ]}
        kind = SCALAR_TYPES.get(type(value))
        if kind is None:
            raise InvalidEdit('配置含有表单不支持的 YAML 类型。')
        if kind not in {'text', 'null'}:
            suggestion = None
        if kind == 'text' and value:
            if suggestion:
                self.suggestions[suggestion].add(value)
            if Path(value).suffix.lower() in MODEL_EXTENSIONS:
                self.suggestions['model'].add(value)
        identifier = str(len(self.fields))
        token = self.tokens.get(node.end_mark.index)
        self.fields[identifier] = (node, token, path, kind, value)
        return dict(kind=kind, id=identifier, options=suggestion,
                    value=str(value) if kind in NUMBERS else value)

    def render(self, changes):
        if not isinstance(changes, dict) or changes.keys() - self.fields.keys():
            raise InvalidEdit('无效的字段修改，检查配置是否已更新。')
        expected = deepcopy(self.data)
        patches = []
        for identifier, change in changes.items():
            node, token, path, kind, previous = self.fields[identifier]
            value, replacement = scalar_edit(change, kind, node.style, self.yaml)
            if same_value(value, previous):
                continue
            parent = expected
            for component in path[:-1]:
                parent = parent[component]
            parent[path[-1]] = value
            start = (token or node).start_mark.index
            end = node.end_mark.index
            if start == end:
                replacement = ' ' + replacement
                if self.text[end:end + 1] == '#':
                    replacement += ' '
            elif node.style in ('|', '>'):
                # 标量范围包括块结束处的换行，后继键仍须保留在下一行。
                original = self.text[start:end]
                replacement += original[len(original.rstrip('\r\n')):]
            patches.append((start, end, replacement))
        edited = self.text
        for start, end, replacement in sorted(patches, reverse=True):
            edited = edited[:start] + replacement + edited[end:]
        document = ConfigDocument(edited.encode('utf-8'))
        if not same_value(expected, document.data):
            raise InvalidEdit('修改后的 YAML 未能保留字段结构或类型，原文件未改动。')
        return document


class ConfigRegistry:
    def __init__(self, root, locations, paths=(), models=()):
        self.root = root
        self.locations = {}
        self.options = {'path': set(paths), 'model': set(models)}
        for name, location in locations.items():
            path = Path(os.path.abspath(root / location))
            if path.suffix.lower() not in {'.yml', '.yaml'}:
                raise ValueError(f'配置须为工区内的 YAML 文件：{location}')
            self._check(path)
            if path in self.locations.values():
                raise ValueError(f'配置文件已登记：{location}')
            self.locations[name] = path
        if self.locations:
            try:
                import yaml  # noqa: F401
            except ImportError:
                raise ValueError('配置页需要 PyYAML（python3 -m pip install PyYAML==6.0.2）。') from None

    def _check(self, path):
        if (not path.is_relative_to(self.root) or path.resolve(strict=True) != path
                or not path.is_file() or path.stat().st_nlink != 1):
            raise InvalidEdit(f'配置须为工区内独立的普通文件：{path}')
        return path

    def listing(self):
        return [
            {
                'id': name,
                'label': CONFIG_ID_LABELS.get(name, name),
                'path': str(path.relative_to(self.root)),
            }
            for name, path in self.locations.items()
        ]

    def read(self, name):
        return ConfigDocument(self._check(self.locations[name]).read_bytes())

    def snapshot(self, name, document):
        options = {key: set(values) for key, values in self.options.items()}
        for other in self.locations:
            try:
                source = document if other == name else self.read(other)
            except (InvalidEdit, OSError, UnicodeError):
                continue
            for key, values in source.suggestions.items():
                options[key].update(values)
        return dict(revision=document.revision, fields=document.tree,
                    options={key: sorted(values) for key, values in options.items()},
                    ui=build_ui_schema())

    def save(self, name, edit, atomic_write):
        path = self._check(self.locations[name])
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            try:
                flock(fd, LOCK_EX | LOCK_NB)
            except BlockingIOError:
                raise InvalidEdit('另一工作台正在保存此目录中的配置，请重试。') from None
            current = self.read(name)
            if edit.get('revision') != current.revision:
                return current, False, True
            updated = current.render(edit.get('changes'))
            if updated.raw == current.raw:
                return current, False, False
            self._check(path)
            if str(self.root) not in sys.path:
                sys.path.insert(0, str(self.root))
            from core.config_loader import ConfigError, _normalize_demo_path

            try:
                _normalize_demo_path(deepcopy(updated.data))
            except ConfigError as exc:
                msg = str(exc)
                if 'demo path conflict' in msg:
                    raise InvalidEdit(
                        'Demo 解析目录冲突：paths.demo_output_dir 与 demo.parsed_dir 必须一致，请展开高级配置同步修改两者。'
                    ) from None
                raise InvalidEdit(msg) from None
            if path.read_bytes() != current.raw:
                return self.read(name), False, True
            atomic_write(path, updated.raw, mode=S_IMODE(path.stat().st_mode))
            return self.read(name), True, False
        finally:
            os.close(fd)
