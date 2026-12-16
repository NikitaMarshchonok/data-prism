"""Every text the interface may show, from templates and Python sources (used by tests/test_i18n.py)."""
import ast, re
from pathlib import Path

TEMPLATE_CALL = re.compile(r"""\b_\(\s*(['"])((?:(?!\1)[^\\]|\\.)*)\1""")
PLURAL_CALL = re.compile(r"""\bplural\([^,]+,\s*(['"])((?:(?!\1)[^\\]|\\.)*)\1\s*,\s*(['"])((?:(?!\3)[^\\]|\\.)*)\3""")
SCRIPT_CALL = re.compile(r"""\bt\('((?:[^'\\]|\\.)*)'""")

def _unescape(text, quote):
    return text.replace('\\' + quote, quote).replace('\\\\', '\\')

def template_keys(path):
    source = Path(path).read_text(encoding='utf-8')
    keys = {_unescape(m.group(2), m.group(1)) for m in TEMPLATE_CALL.finditer(source)}
    plurals = {_unescape(m.group(4), m.group(3)) for m in PLURAL_CALL.finditer(source)}
    keys |= {m.replace("\\'", "'") for m in SCRIPT_CALL.findall(source)}
    return keys, plurals

def python_keys(path):
    tree = ast.parse(Path(path).read_text(encoding='utf-8'))
    keys, plurals = set(), set()
    def const(node):
        return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, 'attr', '')
            if name in ('_', 'gettext', 'flash', 'N_') and node.args and const(node.args[0]):
                keys.add(const(node.args[0]))
            if name == 'plural' and len(node.args) >= 3 and const(node.args[2]):
                plurals.add(const(node.args[2]))
            for keyword in node.keywords:
                if keyword.arg == 'error' and const(keyword.value):
                    keys.add(const(keyword.value))
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if key is not None and const(key) == 'error' and const(value):
                    keys.add(const(value))
    return keys, plurals
