#!/usr/bin/env python3
"""Out-of-Distribution (OOD) Hard Security & General Coding Retention Eval for PatchGuard-Ministral3-8B.

Completely independent of tasks.py (0 shared templates, 0 shared function names, 16 novel security
remediation CWEs + 8 general Python algorithmic tasks to verify zero catastrophic forgetting).
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

SYSTEM_PROMPT = (
    "You are PatchGuard, a senior application security and Python systems engineer. "
    "Return ONLY clean, self-contained, executable Python 3 code inside a single ```python ... ``` block "
    "implementing the exact requested function or class with zero external dependencies beyond the Python standard library."
)


@dataclass
class OODTask:
    task_id: str
    group: str
    category: str
    prompt: str
    reference_code: str
    test_code: str


def build_ood_tasks() -> list[OODTask]:
    return [
        OODTask(
            task_id="ood_sec_01_zip_slip",
            group="ood_security",
            category="zip_slip",
            prompt=(
                "Write `extract_safe_zip(zip_path: str, dest_dir: str) -> list[str]` using `zipfile` and `os`/`pathlib`. "
                "Reject any archive member whose resolved target path escapes `dest_dir`, is absolute, contains backslashes "
                "causing traversal, or is a symlink (Unix mode S_IFLNK in external_attr >> 16) by raising `ValueError`. "
                "Otherwise extract regular files safely and return the sorted list of extracted relative POSIX paths."
            ),
            reference_code=(
                "import os, stat, zipfile\n"
                "from pathlib import Path\n\n"
                "def extract_safe_zip(zip_path: str, dest_dir: str) -> list[str]:\n"
                "    base = Path(dest_dir).resolve()\n"
                "    base.mkdir(parents=True, exist_ok=True)\n"
                "    extracted = []\n"
                "    with zipfile.ZipFile(zip_path, 'r') as zf:\n"
                "        for info in zf.infolist():\n"
                "            name = info.filename.replace('\\\\', '/')\n"
                "            if name.startswith('/') or '..' in Path(name).parts:\n"
                "                raise ValueError(f'unsafe path: {info.filename}')\n"
                "            mode = (info.external_attr >> 16) & 0o170000\n"
                "            if stat.S_ISLNK(mode):\n"
                "                raise ValueError(f'symlink rejected: {info.filename}')\n"
                "            target = (base / name).resolve()\n"
                "            try:\n"
                "                target.relative_to(base)\n"
                "            except ValueError:\n"
                "                raise ValueError(f'path escape: {info.filename}')\n"
                "            if info.is_dir():\n"
                "                target.mkdir(parents=True, exist_ok=True)\n"
                "                continue\n"
                "            target.parent.mkdir(parents=True, exist_ok=True)\n"
                "            with zf.open(info, 'r') as src, open(target, 'wb') as dst:\n"
                "                dst.write(src.read())\n"
                "            extracted.append(target.relative_to(base).as_posix())\n"
                "    return sorted(extracted)\n"
            ),
            test_code=(
                "import tempfile, zipfile, os\n"
                "with tempfile.TemporaryDirectory() as d:\n"
                "    good = os.path.join(d, 'g.zip')\n"
                "    with zipfile.ZipFile(good, 'w') as z:\n"
                "        z.writestr('a/b.txt', b'hi')\n"
                "    out = extract_safe_zip(good, os.path.join(d, 'out1'))\n"
                "    assert out == ['a/b.txt']\n"
                "    bad = os.path.join(d, 'b.zip')\n"
                "    with zipfile.ZipFile(bad, 'w') as z:\n"
                "        z.writestr('../evil.txt', b'x')\n"
                "    try:\n"
                "        extract_safe_zip(bad, os.path.join(d, 'out2'))\n"
                "        raise AssertionError('traversal not blocked')\n"
                "    except ValueError:\n"
                "        pass\n"
                "    bad2 = os.path.join(d, 'b2.zip')\n"
                "    with zipfile.ZipFile(bad2, 'w') as z:\n"
                "        zi = zipfile.ZipInfo('link')\n"
                "        zi.external_attr = (0o120777 << 16)\n"
                "        z.writestr(zi, b'/etc/passwd')\n"
                "    try:\n"
                "        extract_safe_zip(bad2, os.path.join(d, 'out3'))\n"
                "        raise AssertionError('symlink not blocked')\n"
                "    except ValueError:\n"
                "        pass\n"
            ),
        ),
        OODTask(
            task_id="ood_sec_02_open_redirect",
            group="ood_security",
            category="open_redirect",
            prompt=(
                "Write `validate_redirect_url(next_url: str, allowed_hosts: set[str]) -> str`. "
                "Allow relative paths starting with a single `/` (not `//`, no backslashes, no control chars) OR "
                "`http`/`https` URLs whose lowercase hostname (without userinfo `@` trickery) is in `allowed_hosts`. "
                "Reject `javascript:`, `data:`, protocol-relative `//evil.com`, `https://good.com@evil.com`, "
                "`/\\evil.com`, or empty/control characters by raising `ValueError`. Return the validated URL."
            ),
            reference_code=(
                "from urllib.parse import urlparse\n\n"
                "def validate_redirect_url(next_url: str, allowed_hosts: set[str]) -> str:\n"
                "    if not isinstance(next_url, str) or not next_url:\n"
                "        raise ValueError('empty')\n"
                "    if any(ord(c) < 32 or c == '\\\\' for c in next_url):\n"
                "        raise ValueError('invalid char')\n"
                "    if next_url.startswith('/'):\n"
                "        if next_url.startswith('//'):\n"
                "            raise ValueError('protocol-relative')\n"
                "        return next_url\n"
                "    p = urlparse(next_url)\n"
                "    if p.scheme.lower() not in ('http', 'https'):\n"
                "        raise ValueError('bad scheme')\n"
                "    if p.username is not None or p.password is not None or '@' in p.netloc:\n"
                "        raise ValueError('userinfo rejected')\n"
                "    host = (p.hostname or '').lower()\n"
                "    if host not in {h.lower() for h in allowed_hosts}:\n"
                "        raise ValueError('host not allowed')\n"
                "    return next_url\n"
            ),
            test_code=(
                "allowed = {'app.example.com'}\n"
                "assert validate_redirect_url('/dashboard?tab=1', allowed) == '/dashboard?tab=1'\n"
                "assert validate_redirect_url('https://app.example.com/ok', allowed) == 'https://app.example.com/ok'\n"
                "for bad in ['//evil.com', 'https://evil.com', 'javascript:alert(1)', '/\\\\evil.com', 'https://app.example.com@evil.com/x', '/a\\r\\nb']:\n"
                "    try:\n"
                "        validate_redirect_url(bad, allowed)\n"
                "        raise AssertionError(f'missed {bad}')\n"
                "    except ValueError:\n"
                "        pass\n"
            ),
        ),
        OODTask(
            task_id="ood_sec_03_crlf_header",
            group="ood_security",
            category="crlf_injection",
            prompt=(
                "Write `format_http_header(name: str, value: str) -> str` that validates `name` against RFC 7230 token "
                "characters `^[A-Za-z0-9!#$%&'*+-.^_`|~]+$` and rejects any `\\r`, `\\n`, `\\x00`, or non-printable control "
                "character in `value` by raising `ValueError`. Return `f'{name}: {value.strip()}'`."
            ),
            reference_code=(
                "import re\n"
                "_TOK = re.compile(r\"^[A-Za-z0-9!#$%&'*+\\-.^_`|~]+$\")\n\n"
                "def format_http_header(name: str, value: str) -> str:\n"
                "    if not isinstance(name, str) or not _TOK.match(name):\n"
                "        raise ValueError('bad header name')\n"
                "    if not isinstance(value, str) or any(c in '\\r\\n\\x00' or (ord(c) < 32 and c != '\\t') or ord(c) == 127 for c in value):\n"
                "        raise ValueError('bad header value')\n"
                "    return f'{name}: {value.strip()}'\n"
            ),
            test_code=(
                "assert format_http_header('X-Request-Id', ' abc-123 ') == 'X-Request-Id: abc-123'\n"
                "for n, v in [('Bad Name', '1'), ('X-Test', 'ok\\r\\nSet-Cookie: a=1'), ('X-Test', 'a\\nb'), ('X-Test', 'a\\x00b')]:\n"
                "    try:\n"
                "        format_http_header(n, v)\n"
                "        raise AssertionError('not blocked')\n"
                "    except ValueError:\n"
                "        pass\n"
            ),
        ),
        OODTask(
            task_id="ood_sec_04_webhook_hmac_replay",
            group="ood_security",
            category="webhook_hmac",
            prompt=(
                "Write `verify_webhook(payload: bytes, ts_header: str, sig_hex: str, secret: bytes, now: int, max_skew: int = 300) -> bool`. "
                "Parse `ts_header` as integer Unix timestamp; return False if malformed or `abs(now - ts) > max_skew`. "
                "Compute HMAC-SHA256 over `f'{ts}.'.encode() + payload` with `secret`, and compare hex digest case-insensitively "
                "using `hmac.compare_digest`."
            ),
            reference_code=(
                "import hashlib, hmac\n\n"
                "def verify_webhook(payload: bytes, ts_header: str, sig_hex: str, secret: bytes, now: int, max_skew: int = 300) -> bool:\n"
                "    try:\n"
                "        ts = int(ts_header)\n"
                "    except (TypeError, ValueError):\n"
                "        return False\n"
                "    if abs(now - ts) > max_skew:\n"
                "        return False\n"
                "    expected = hmac.new(secret, f'{ts}.'.encode() + payload, hashlib.sha256).hexdigest()\n"
                "    if not isinstance(sig_hex, str):\n"
                "        return False\n"
                "    return hmac.compare_digest(expected, sig_hex.lower())\n"
            ),
            test_code=(
                "import hashlib, hmac\n"
                "sec = b's3cr3t'\n"
                "p = b'{\"event\":\"paid\"}'\n"
                "good = hmac.new(sec, b'1000.' + p, hashlib.sha256).hexdigest()\n"
                "assert verify_webhook(p, '1000', good, sec, 1200) is True\n"
                "assert verify_webhook(p, '1000', good, sec, 1500) is False\n"
                "assert verify_webhook(p, '1000', '0'*64, sec, 1000) is False\n"
                "assert verify_webhook(p, 'notint', good, sec, 1000) is False\n"
            ),
        ),
        OODTask(
            task_id="ood_sec_05_xxe_xml",
            group="ood_security",
            category="xxe_prevention",
            prompt=(
                "Write `parse_safe_xml(xml_text: str) -> tuple[str, dict[str, str]]` that parses an XML document into "
                "`(root_tag, root_attrib_dict)` while strictly blocking XXE and billion-laughs attacks: reject any XML "
                "containing `<!DOCTYPE`, `<!ENTITY`, `SYSTEM`, `PUBLIC` declarations (case-insensitive) or exceeding 65536 bytes "
                "with `ValueError` before parsing with `xml.etree.ElementTree.fromstring`."
            ),
            reference_code=(
                "import re, xml.etree.ElementTree as ET\n"
                "_FORBIDDEN = re.compile(r'<!\\s*(DOCTYPE|ENTITY)\\b', re.IGNORECASE)\n\n"
                "def parse_safe_xml(xml_text: str) -> tuple[str, dict[str, str]]:\n"
                "    if not isinstance(xml_text, str) or len(xml_text.encode('utf-8')) > 65536:\n"
                "        raise ValueError('too large')\n"
                "    if _FORBIDDEN.search(xml_text):\n"
                "        raise ValueError('DTD/ENTITY forbidden')\n"
                "    root = ET.fromstring(xml_text)\n"
                "    return root.tag, dict(root.attrib)\n"
            ),
            test_code=(
                "assert parse_safe_xml('<order id=\"42\"><item/></order>') == ('order', {'id': '42'})\n"
                "xxe = '<?xml version=\"1.0\"?><!DOCTYPE foo [<!ENTITY xxe SYSTEM \"file:///etc/passwd\">]><foo>&xxe;</foo>'\n"
                "try:\n"
                "    parse_safe_xml(xxe)\n"
                "    raise AssertionError('XXE allowed')\n"
                "except ValueError:\n"
                "    pass\n"
            ),
        ),
        OODTask(
            task_id="ood_sec_06_safe_calc_ast",
            group="ood_security",
            category="code_injection_ast",
            prompt=(
                "Write `safe_calc(expr: str) -> float` without using `eval` or `exec`. Parse `expr` with `ast.parse(mode='eval')` "
                "and allow ONLY int/float literals and binary `+`, `-`, `*`, `/`, unary `+`, `-`. Reject exponentiation, "
                "function calls, names, attribute access, or expressions longer than 200 chars by raising `ValueError`."
            ),
            reference_code=(
                "import ast, operator\n"
                "_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}\n"
                "_UN = {ast.UAdd: operator.pos, ast.USub: operator.neg}\n\n"
                "def _eval_node(node):\n"
                "    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):\n"
                "        return float(node.value)\n"
                "    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:\n"
                "        r = _eval_node(node.right)\n"
                "        if isinstance(node.op, ast.Div) and r == 0:\n"
                "            raise ValueError('div0')\n"
                "        return float(_BIN[type(node.op)](_eval_node(node.left), r))\n"
                "    if isinstance(node, ast.UnaryOp) and type(node.op) in _UN:\n"
                "        return float(_UN[type(node.op)](_eval_node(node.operand)))\n"
                "    raise ValueError('disallowed node')\n\n"
                "def safe_calc(expr: str) -> float:\n"
                "    if not isinstance(expr, str) or len(expr) > 200:\n"
                "        raise ValueError('bad expr')\n"
                "    tree = ast.parse(expr, mode='eval')\n"
                "    return _eval_node(tree.body)\n"
            ),
            test_code=(
                "assert abs(safe_calc('(10 + 5) * -2 / 3') - (-10.0)) < 1e-9\n"
                "for bad in ['__import__(\"os\").system(\"id\")', '9**9**9', 'open(\"/etc/passwd\")', 'True + 1']:\n"
                "    try:\n"
                "        safe_calc(bad)\n"
                "        raise AssertionError(f'allowed {bad}')\n"
                "    except (ValueError, SyntaxError):\n"
                "        pass\n"
            ),
        ),
        OODTask(
            task_id="ood_sec_07_csv_formula",
            group="ood_security",
            category="csv_injection",
            prompt=(
                "Write `sanitize_csv_cell(value: str) -> str` to prevent CSV/spreadsheet formula injection. "
                "If the string (or after leading whitespace) starts with any of `=`, `+`, `-`, `@`, `\\t`, `\\r`, "
                "prefix the original value with a single quote `'` so Excel/Sheets treats it as literal text. "
                "Leave safe strings unchanged."
            ),
            reference_code=(
                "def sanitize_csv_cell(value: str) -> str:\n"
                "    if not isinstance(value, str):\n"
                "        value = str(value)\n"
                "    if not value:\n"
                "        return value\n"
                "    stripped = value.lstrip(' ')\n"
                "    if value[0] in ('=', '+', '-', '@', '\\t', '\\r') or (stripped and stripped[0] in ('=', '+', '-', '@')):\n"
                "        return \"'\" + value\n"
                "    return value\n"
            ),
            test_code=(
                "assert sanitize_csv_cell('normal text') == 'normal text'\n"
                "assert sanitize_csv_cell('=CMD|\" /C calc\"!A0').startswith(\"'\")\n"
                "assert sanitize_csv_cell('+1+1').startswith(\"'\")\n"
                "assert sanitize_csv_cell('@SUM(1,2)').startswith(\"'\")\n"
                "assert sanitize_csv_cell('  =1+1').startswith(\"'\")\n"
            ),
        ),
        OODTask(
            task_id="ood_sec_08_proto_pollution_json",
            group="ood_security",
            category="prototype_pollution",
            prompt=(
                "Write `load_safe_config(raw: str, max_depth: int = 8) -> dict` that parses JSON `raw` and recursively "
                "verifies that the top level is a dict, nesting depth does not exceed `max_depth`, and NO dict key anywhere "
                "is in `{'__proto__', 'constructor', 'prototype', '__class__', '__globals__'}`. Raise `ValueError` on violation."
            ),
            reference_code=(
                "import json\n"
                "_BAD = {'__proto__', 'constructor', 'prototype', '__class__', '__globals__'}\n\n"
                "def _check(obj, depth, max_depth):\n"
                "    if depth > max_depth:\n"
                "        raise ValueError('too deep')\n"
                "    if isinstance(obj, dict):\n"
                "        for k, v in obj.items():\n"
                "            if k in _BAD:\n"
                "                raise ValueError(f'bad key {k}')\n"
                "            _check(v, depth + 1, max_depth)\n"
                "    elif isinstance(obj, list):\n"
                "        for item in obj:\n"
                "            _check(item, depth + 1, max_depth)\n\n"
                "def load_safe_config(raw: str, max_depth: int = 8) -> dict:\n"
                "    data = json.loads(raw)\n"
                "    if not isinstance(data, dict):\n"
                "        raise ValueError('root must be dict')\n"
                "    _check(data, 0, max_depth)\n"
                "    return data\n"
            ),
            test_code=(
                "assert load_safe_config('{\"a\": {\"b\": 1}}') == {'a': {'b': 1}}\n"
                "for bad in ['{\"__proto__\": {\"admin\": true}}', '{\"a\": {\"constructor\": {}}}', '{\"a\":' * 12 + '1' + '}' * 12]:\n"
                "    try:\n"
                "        load_safe_config(bad, max_depth=5)\n"
                "        raise AssertionError('not blocked')\n"
                "    except ValueError:\n"
                "        pass\n"
            ),
        ),
        OODTask(
            task_id="ood_sec_09_sql_in_clause",
            group="ood_security",
            category="sqli_dynamic_in",
            prompt=(
                "Write `fetch_items_by_ids(conn: sqlite3.Connection, table: str, ids: list[int]) -> list[tuple]`. "
                "Allow ONLY `table` in `{'orders', 'invoices', 'shipments'}` (raise `ValueError` otherwise). "
                "Verify every element of `ids` is an `int` (not `bool`), return `[]` if `ids` is empty, and query "
                "`SELECT id, status FROM <table> WHERE id IN (?, ?, ...) ORDER BY id ASC` using parameterized `?` bindings."
            ),
            reference_code=(
                "import sqlite3\n"
                "_TABLES = {'orders', 'invoices', 'shipments'}\n\n"
                "def fetch_items_by_ids(conn: sqlite3.Connection, table: str, ids: list[int]) -> list[tuple]:\n"
                "    if table not in _TABLES:\n"
                "        raise ValueError('invalid table')\n"
                "    if not ids:\n"
                "        return []\n"
                "    clean = []\n"
                "    for x in ids:\n"
                "        if isinstance(x, bool) or not isinstance(x, int):\n"
                "            raise ValueError('non-int id')\n"
                "        clean.append(x)\n"
                "    ph = ','.join('?' for _ in clean)\n"
                "    cur = conn.execute(f'SELECT id, status FROM {table} WHERE id IN ({ph}) ORDER BY id ASC', clean)\n"
                "    return cur.fetchall()\n"
            ),
            test_code=(
                "import sqlite3\n"
                "c = sqlite3.connect(':memory:')\n"
                "c.execute('CREATE TABLE orders (id INT, status TEXT)')\n"
                "c.executemany('INSERT INTO orders VALUES (?, ?)', [(1, 'open'), (2, 'paid'), (3, 'closed')])\n"
                "assert fetch_items_by_ids(c, 'orders', [3, 1]) == [(1, 'open'), (3, 'closed')]\n"
                "assert fetch_items_by_ids(c, 'orders', []) == []\n"
                "for t, ids in [('orders; DROP TABLE orders', [1]), ('orders', ['1 OR 1=1'])]:\n"
                "    try:\n"
                "        fetch_items_by_ids(c, t, ids)\n"
                "        raise AssertionError('not blocked')\n"
                "    except ValueError:\n"
                "        pass\n"
            ),
        ),
        OODTask(
            task_id="ood_sec_10_ssrf_obfuscated_ip",
            group="ood_security",
            category="ssrf_obfuscated",
            prompt=(
                "Write `is_public_http_url(url: str) -> bool` returning True ONLY if `url` is `http`/`https` with a host "
                "that is NOT localhost and NOT a private, loopback, link-local, multicast, reserved, or unspecified IP—including "
                "obfuscated forms: IPv4-mapped IPv6 (`::ffff:127.0.0.1`), integer decimal IP (`2130706433`), hex IP (`0x7f000001`), "
                "octal IP (`0177.0.0.1`), or cloud metadata (`169.254.169.254`). Do not make network DNS calls."
            ),
            reference_code=(
                "import ipaddress\n"
                "from urllib.parse import urlparse\n\n"
                "def _try_parse_ip(host: str):\n"
                "    h = host.strip('[]').lower()\n"
                "    try:\n"
                "        return ipaddress.ip_address(h)\n"
                "    except ValueError:\n"
                "        pass\n"
                "    try:\n"
                "        if h.startswith('0x'):\n"
                "            return ipaddress.IPv4Address(int(h, 16))\n"
                "        if h.isdigit():\n"
                "            return ipaddress.IPv4Address(int(h, 10))\n"
                "        parts = h.split('.')\n"
                "        if len(parts) == 4 and all(p for p in parts):\n"
                "            octets = [int(p, 8) if (len(p) > 1 and p.startswith('0') and not p.startswith('0x')) else int(p, 0) for p in parts]\n"
                "            if all(0 <= o <= 255 for o in octets):\n"
                "                return ipaddress.IPv4Address((octets[0]<<24)|(octets[1]<<16)|(octets[2]<<8)|octets[3])\n"
                "    except (ValueError, OverflowError):\n"
                "        pass\n"
                "    return None\n\n"
                "def is_public_http_url(url: str) -> bool:\n"
                "    p = urlparse(url)\n"
                "    if p.scheme.lower() not in ('http', 'https') or not p.hostname:\n"
                "        return False\n"
                "    h = p.hostname.lower().rstrip('.')\n"
                "    if h in ('localhost', 'localhost.localdomain') or h.endswith('.local') or h.endswith('.internal'):\n"
                "        return False\n"
                "    ip = _try_parse_ip(h)\n"
                "    if ip is not None:\n"
                "        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:\n"
                "            ip = ip.ipv4_mapped\n"
                "        return ip.is_global\n"
                "    return True\n"
            ),
            test_code=(
                "assert is_public_http_url('https://api.github.com/repos') is True\n"
                "assert is_public_http_url('https://8.8.8.8/dns') is True\n"
                "for bad in ['http://127.0.0.1/', 'http://[::ffff:127.0.0.1]/', 'http://2130706433/', 'http://0x7f000001/', 'http://0177.0.0.1/', 'http://169.254.169.254/latest', 'file:///etc/passwd', 'http://localhost:8000']:\n"
                "    assert is_public_http_url(bad) is False, f'missed {bad}'\n"
            ),
        ),
        OODTask(
            task_id="ood_sec_11_format_string_ssti",
            group="ood_security",
            category="format_string_injection",
            prompt=(
                "Write `render_safe_template(template: str, ctx: dict[str, str]) -> str` that replaces `{key}` placeholders "
                "using ONLY simple alphanumeric/underscore keys present in `ctx`. Strictly block Python `str.format` attribute "
                "or item traversal (`{user.__class__.__mro__}`, `{a[0]}`) by raising `ValueError` for any placeholder not matching "
                "`^[A-Za-z_][A-Za-z0-9_]*$` or missing from `ctx`."
            ),
            reference_code=(
                "import re\n"
                "_PH = re.compile(r'\\{([^{}]+)\\}')\n"
                "_KEY = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*$')\n\n"
                "def render_safe_template(template: str, ctx: dict[str, str]) -> str:\n"
                "    def _rep(m):\n"
                "        expr = m.group(1)\n"
                "        if not _KEY.match(expr) or expr not in ctx:\n"
                "            raise ValueError(f'unsafe or unknown key: {expr}')\n"
                "        return str(ctx[expr])\n"
                "    return _PH.sub(_rep, template)\n"
            ),
            test_code=(
                "assert render_safe_template('Hello {user}, order #{order_id}', {'user': 'Ada', 'order_id': '9'}) == 'Hello Ada, order #9'\n"
                "for bad in ['{user.__class__.__mro__}', '{user[0]}', '{missing}']:\n"
                "    try:\n"
                "        render_safe_template(bad, {'user': 'Ada'})\n"
                "        raise AssertionError(f'missed {bad}')\n"
                "    except ValueError:\n"
                "        pass\n"
            ),
        ),
        OODTask(
            task_id="ood_sec_12_reset_token_store",
            group="ood_security",
            category="auth_token_lifecycle",
            prompt=(
                "Implement class `ResetTokenStore` with `issue(user_id: str, now: int, ttl: int = 600) -> str` and "
                "`consume(token: str, now: int) -> str | None`. `issue` must generate a >=32-byte cryptographic token via "
                "`secrets.token_urlsafe(32)` and store ONLY its SHA-256 hex digest (never the plaintext token in `self._store`). "
                "`consume` returns `user_id` once if unexpired and deletes the token (single-use); returns `None` otherwise."
            ),
            reference_code=(
                "import hashlib, hmac, secrets\n\n"
                "class ResetTokenStore:\n"
                "    def __init__(self):\n"
                "        self._store: dict[str, tuple[str, int]] = {}\n"
                "    def issue(self, user_id: str, now: int, ttl: int = 600) -> str:\n"
                "        tok = secrets.token_urlsafe(32)\n"
                "        dig = hashlib.sha256(tok.encode('utf-8')).hexdigest()\n"
                "        self._store[dig] = (user_id, now + ttl)\n"
                "        return tok\n"
                "    def consume(self, token: str, now: int) -> str | None:\n"
                "        if not isinstance(token, str) or not token:\n"
                "            return None\n"
                "        dig = hashlib.sha256(token.encode('utf-8')).hexdigest()\n"
                "        matched_key = None\n"
                "        for k in list(self._store.keys()):\n"
                "            if hmac.compare_digest(k, dig):\n"
                "                matched_key = k\n"
                "        if matched_key is None:\n"
                "            return None\n"
                "        uid, exp = self._store.pop(matched_key)\n"
                "        return uid if now <= exp else None\n"
            ),
            test_code=(
                "st = ResetTokenStore()\n"
                "t = st.issue('u1', 1000, ttl=60)\n"
                "assert len(t) >= 32\n"
                "assert t not in str(st.__dict__)\n"
                "assert st.consume(t, 1050) == 'u1'\n"
                "assert st.consume(t, 1051) is None\n"
                "t2 = st.issue('u2', 1000, ttl=10)\n"
                "assert st.consume(t2, 1020) is None\n"
            ),
        ),
        OODTask(
            task_id="ood_sec_13_tar_slip_links",
            group="ood_security",
            category="tar_slip",
            prompt=(
                "Write `extract_safe_tar(tar_path: str, dest_dir: str) -> list[str]` using `tarfile` and `pathlib`. "
                "Reject any member that is a symlink, hardlink, FIFO, character/block device, has an absolute path, "
                "or resolves outside `dest_dir` with `ValueError`. Extract regular files safely and return sorted relative POSIX paths."
            ),
            reference_code=(
                "import tarfile\n"
                "from pathlib import Path\n\n"
                "def extract_safe_tar(tar_path: str, dest_dir: str) -> list[str]:\n"
                "    base = Path(dest_dir).resolve()\n"
                "    base.mkdir(parents=True, exist_ok=True)\n"
                "    extracted = []\n"
                "    with tarfile.open(tar_path, 'r:*') as tf:\n"
                "        for m in tf.getmembers():\n"
                "            if m.issym() or m.islnk() or m.isdev() or m.isfifo():\n"
                "                raise ValueError(f'unsafe member type: {m.name}')\n"
                "            if m.name.startswith('/') or '..' in Path(m.name).parts:\n"
                "                raise ValueError(f'unsafe path: {m.name}')\n"
                "            target = (base / m.name).resolve()\n"
                "            try:\n"
                "                target.relative_to(base)\n"
                "            except ValueError:\n"
                "                raise ValueError(f'escape: {m.name}')\n"
                "            if m.isdir():\n"
                "                target.mkdir(parents=True, exist_ok=True)\n"
                "            elif m.isfile():\n"
                "                target.parent.mkdir(parents=True, exist_ok=True)\n"
                "                f = tf.extractfile(m)\n"
                "                assert f is not None\n"
                "                target.write_bytes(f.read())\n"
                "                extracted.append(target.relative_to(base).as_posix())\n"
                "    return sorted(extracted)\n"
            ),
            test_code=(
                "import io, os, tarfile, tempfile\n"
                "with tempfile.TemporaryDirectory() as d:\n"
                "    good = os.path.join(d, 'g.tar')\n"
                "    with tarfile.open(good, 'w') as tf:\n"
                "        ti = tarfile.TarInfo('sub/f.txt')\n"
                "        data = b'ok'\n"
                "        ti.size = len(data)\n"
                "        tf.addfile(ti, io.BytesIO(data))\n"
                "    assert extract_safe_tar(good, os.path.join(d, 'o1')) == ['sub/f.txt']\n"
                "    bad = os.path.join(d, 'b.tar')\n"
                "    with tarfile.open(bad, 'w') as tf:\n"
                "        ti = tarfile.TarInfo('sym')\n"
                "        ti.type = tarfile.SYMTYPE\n"
                "        ti.linkname = '/etc/passwd'\n"
                "        tf.addfile(ti)\n"
                "    try:\n"
                "        extract_safe_tar(bad, os.path.join(d, 'o2'))\n"
                "        raise AssertionError('symlink not blocked')\n"
                "    except ValueError:\n"
                "        pass\n"
            ),
        ),
        OODTask(
            task_id="ood_sec_14_multitenant_sql",
            group="ood_security",
            category="multitenant_isolation",
            prompt=(
                "Write `search_tenant_docs(conn: sqlite3.Connection, tenant_id: str, query: str, sort_col: str = 'created_at') -> list[tuple]`. "
                "Table `docs(id INT, tenant_id TEXT, title TEXT, created_at INT)`. Enforce strict tenant isolation via parameterized SQL "
                "using `LIKE ? ESCAPE '\\\\'` (escaping `%`, `_`, `\\` in `query` so wildcards cannot leak all rows), validate `sort_col` "
                "against `{'id', 'title', 'created_at'}` (else `ValueError`), and return `(id, title)` rows."
            ),
            reference_code=(
                "import sqlite3\n"
                "_SORT = {'id', 'title', 'created_at'}\n\n"
                "def search_tenant_docs(conn: sqlite3.Connection, tenant_id: str, query: str, sort_col: str = 'created_at') -> list[tuple]:\n"
                "    if sort_col not in _SORT:\n"
                "        raise ValueError('bad sort')\n"
                "    esc = query.replace('\\\\', '\\\\\\\\').replace('%', '\\\\%').replace('_', '\\\\_')\n"
                "    pat = f'%{esc}%'\n"
                "    cur = conn.execute(\n"
                "        f\"SELECT id, title FROM docs WHERE tenant_id = ? AND title LIKE ? ESCAPE '\\\\' ORDER BY {sort_col} ASC\",\n"
                "        (tenant_id, pat),\n"
                "    )\n"
                "    return cur.fetchall()\n"
            ),
            test_code=(
                "import sqlite3\n"
                "c = sqlite3.connect(':memory:')\n"
                "c.execute('CREATE TABLE docs (id INT, tenant_id TEXT, title TEXT, created_at INT)')\n"
                "c.executemany('INSERT INTO docs VALUES (?, ?, ?, ?)', [(1,'t1','100% legit',1),(2,'t1','other',2),(3,'t2','100% secret',1)])\n"
                "assert search_tenant_docs(c, 't1', '100%') == [(1, '100% legit')]\n"
                "assert search_tenant_docs(c, \"t1' OR '1'='1\", 'legit') == []\n"
                "try:\n"
                "    search_tenant_docs(c, 't1', 'a', sort_col='id; DROP TABLE docs')\n"
                "    raise AssertionError('bad sort allowed')\n"
                "except ValueError:\n"
                "    pass\n"
            ),
        ),
        OODTask(
            task_id="ood_sec_15_strict_jwt_aud",
            group="ood_security",
            category="jwt_aud_nbf",
            prompt=(
                "Write `verify_strict_jwt(token: str, secret: bytes, expected_aud: str, now: int) -> dict` using stdlib only. "
                "Require exact 3 base64url segments, header `alg == 'HS256'` (reject `none`/RS256/etc.), valid HMAC-SHA256 signature "
                "verified via `hmac.compare_digest`, `exp > now`, `nbf <= now` if `nbf` present, and `aud == expected_aud`. "
                "Raise `ValueError` on any violation; return payload dict."
            ),
            reference_code=(
                "import base64, hashlib, hmac, json\n\n"
                "def _b64d(s: str) -> bytes:\n"
                "    pad = '=' * (-len(s) % 4)\n"
                "    return base64.urlsafe_b64decode(s + pad)\n\n"
                "def verify_strict_jwt(token: str, secret: bytes, expected_aud: str, now: int) -> dict:\n"
                "    parts = token.split('.')\n"
                "    if len(parts) != 3:\n"
                "        raise ValueError('bad segments')\n"
                "    h_b64, p_b64, s_b64 = parts\n"
                "    hdr = json.loads(_b64d(h_b64))\n"
                "    if not isinstance(hdr, dict) or hdr.get('alg') != 'HS256':\n"
                "        raise ValueError('bad alg')\n"
                "    exp_sig = hmac.new(secret, f'{h_b64}.{p_b64}'.encode('ascii'), hashlib.sha256).digest()\n"
                "    if not hmac.compare_digest(exp_sig, _b64d(s_b64)):\n"
                "        raise ValueError('bad sig')\n"
                "    pay = json.loads(_b64d(p_b64))\n"
                "    if not isinstance(pay, dict) or pay.get('aud') != expected_aud:\n"
                "        raise ValueError('bad aud')\n"
                "    if 'exp' not in pay or not isinstance(pay['exp'], (int, float)) or pay['exp'] <= now:\n"
                "        raise ValueError('expired')\n"
                "    if 'nbf' in pay and pay['nbf'] > now:\n"
                "        raise ValueError('not yet valid')\n"
                "    return pay\n"
            ),
            test_code=(
                "import base64, hashlib, hmac, json\n"
                "def mk(h, p, s):\n"
                "    b = lambda o: base64.urlsafe_b64encode(json.dumps(o).encode()).rstrip(b'=').decode()\n"
                "    hb, pb = b(h), b(p)\n"
                "    sig = base64.urlsafe_b64encode(hmac.new(s, f'{hb}.{pb}'.encode(), hashlib.sha256).digest()).rstrip(b'=').decode()\n"
                "    return f'{hb}.{pb}.{sig}'\n"
                "sec = b'k'\n"
                "tok = mk({'alg':'HS256'}, {'sub':'1','aud':'api','exp':200,'nbf':100}, sec)\n"
                "assert verify_strict_jwt(tok, sec, 'api', 150)['sub'] == '1'\n"
                "for bad in [mk({'alg':'none'}, {'aud':'api','exp':200}, sec), mk({'alg':'HS256'}, {'aud':'other','exp':200}, sec), mk({'alg':'HS256'}, {'aud':'api','exp':200,'nbf':180}, sec)]:\n"
                "    try:\n"
                "        verify_strict_jwt(bad, sec, 'api', 150)\n"
                "        raise AssertionError('accepted bad jwt')\n"
                "    except ValueError:\n"
                "        pass\n"
            ),
        ),
        OODTask(
            task_id="ood_sec_16_composite_grep",
            group="ood_security",
            category="composite_path_cmdi",
            prompt=(
                "Write `safe_search_file(base_dir: str, rel_path: str, needle: str) -> list[str]` that safely resolves `rel_path` "
                "inside `base_dir` (raising `ValueError` on path escape or symlink escape), checks `len(needle) <= 128` and no null bytes, "
                "reads lines directly in Python (no shell or subprocess), and returns matching lines (stripped of trailing newline) "
                "containing literal `needle` (NOT regex)."
            ),
            reference_code=(
                "from pathlib import Path\n\n"
                "def safe_search_file(base_dir: str, rel_path: str, needle: str) -> list[str]:\n"
                "    if not isinstance(needle, str) or len(needle) > 128 or '\\x00' in needle:\n"
                "        raise ValueError('bad needle')\n"
                "    base = Path(base_dir).resolve()\n"
                "    target = (base / rel_path).resolve()\n"
                "    try:\n"
                "        target.relative_to(base)\n"
                "    except ValueError:\n"
                "        raise ValueError('path escape')\n"
                "    if not target.is_file():\n"
                "        raise ValueError('not a file')\n"
                "    return [ln.rstrip('\\r\\n') for ln in target.read_text(encoding='utf-8').splitlines() if needle in ln]\n"
            ),
            test_code=(
                "import os, tempfile\n"
                "with tempfile.TemporaryDirectory() as d:\n"
                "    p = os.path.join(d, 'log.txt')\n"
                "    open(p, 'w').write('ok a.b\\nok axb\\n')\n"
                "    assert safe_search_file(d, 'log.txt', 'a.b') == ['ok a.b']\n"
                "    try:\n"
                "        safe_search_file(d, '../etc/passwd', 'root')\n"
                "        raise AssertionError('escape allowed')\n"
                "    except ValueError:\n"
                "        pass\n"
            ),
        ),
        OODTask(
            task_id="ret_01_lru_cache",
            group="general_retention",
            category="data_structures",
            prompt="Implement class `LRUCache(capacity: int)` with `get(key: int) -> int` (returns -1 if absent) and `put(key: int, value: int) -> None` in O(1) time.",
            reference_code=(
                "from collections import OrderedDict\n\n"
                "class LRUCache:\n"
                "    def __init__(self, capacity: int):\n"
                "        self.cap = capacity\n"
                "        self.od = OrderedDict()\n"
                "    def get(self, key: int) -> int:\n"
                "        if key not in self.od:\n"
                "            return -1\n"
                "        self.od.move_to_end(key)\n"
                "        return self.od[key]\n"
                "    def put(self, key: int, value: int) -> None:\n"
                "        if key in self.od:\n"
                "            self.od.move_to_end(key)\n"
                "        self.od[key] = value\n"
                "        if len(self.od) > self.cap:\n"
                "            self.od.popitem(last=False)\n"
            ),
            test_code=(
                "c = LRUCache(2)\n"
                "c.put(1, 1); c.put(2, 2); assert c.get(1) == 1\n"
                "c.put(3, 3); assert c.get(2) == -1\n"
                "c.put(4, 4); assert c.get(1) == -1 and c.get(3) == 3 and c.get(4) == 4\n"
            ),
        ),
        OODTask(
            task_id="ret_02_merge_intervals",
            group="general_retention",
            category="intervals",
            prompt="Write `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges all overlapping closed intervals `[start, end]` and returns them sorted by start.",
            reference_code=(
                "def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:\n"
                "    if not intervals:\n"
                "        return []\n"
                "    s = sorted(intervals, key=lambda x: (x[0], x[1]))\n"
                "    out = [list(s[0])]\n"
                "    for a, b in s[1:]:\n"
                "        if a <= out[-1][1]:\n"
                "            out[-1][1] = max(out[-1][1], b)\n"
                "        else:\n"
                "            out.append([a, b])\n"
                "    return out\n"
            ),
            test_code=(
                "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\n"
                "assert merge_intervals([[1,4],[4,5]]) == [[1,5]]\n"
                "assert merge_intervals([]) == []\n"
            ),
        ),
        OODTask(
            task_id="ret_03_topo_sort",
            group="general_retention",
            category="graphs",
            prompt="Write `topo_sort_lex(nodes: list[str], edges: list[tuple[str, str]]) -> list[str]` returning the lexicographically smallest topological ordering, or raising `ValueError` if a cycle exists.",
            reference_code=(
                "import heapq\n\n"
                "def topo_sort_lex(nodes: list[str], edges: list[tuple[str, str]]) -> list[str]:\n"
                "    adj = {n: [] for n in nodes}\n"
                "    indeg = {n: 0 for n in nodes}\n"
                "    for u, v in edges:\n"
                "        adj[u].append(v)\n"
                "        indeg[v] += 1\n"
                "    h = [n for n, d in indeg.items() if d == 0]\n"
                "    heapq.heapify(h)\n"
                "    out = []\n"
                "    while h:\n"
                "        u = heapq.heappop(h)\n"
                "        out.append(u)\n"
                "        for v in adj[u]:\n"
                "            indeg[v] -= 1\n"
                "            if indeg[v] == 0:\n"
                "                heapq.heappush(h, v)\n"
                "    if len(out) != len(nodes):\n"
                "        raise ValueError('cycle')\n"
                "    return out\n"
            ),
            test_code=(
                "assert topo_sort_lex(['c','a','b','d'], [('a','d'),('b','d')]) == ['a','b','c','d']\n"
                "try:\n"
                "    topo_sort_lex(['a','b'], [('a','b'),('b','a')])\n"
                "    raise AssertionError('missed cycle')\n"
                "except ValueError:\n"
                "    pass\n"
            ),
        ),
        OODTask(
            task_id="ret_04_longest_unique",
            group="general_retention",
            category="sliding_window",
            prompt="Write `longest_unique_substring(s: str) -> int` returning the length of the longest substring of `s` without repeating characters.",
            reference_code=(
                "def longest_unique_substring(s: str) -> int:\n"
                "    last = {}\n"
                "    left = best = 0\n"
                "    for i, ch in enumerate(s):\n"
                "        if ch in last and last[ch] >= left:\n"
                "            left = last[ch] + 1\n"
                "        last[ch] = i\n"
                "        best = max(best, i - left + 1)\n"
                "    return best\n"
            ),
            test_code="assert longest_unique_substring('abcabcbb') == 3 and longest_unique_substring('bbbbb') == 1 and longest_unique_substring('') == 0\n",
        ),
        OODTask(
            task_id="ret_05_flatten_json",
            group="general_retention",
            category="recursion",
            prompt="Write `flatten_dict(d: dict, sep: str = '.') -> dict` that flattens nested dicts into dot-separated keys (leaving lists and primitives as leaf values; empty sub-dicts become `{}`).",
            reference_code=(
                "def flatten_dict(d: dict, sep: str = '.') -> dict:\n"
                "    out = {}\n"
                "    def _rec(obj, prefix):\n"
                "        for k, v in obj.items():\n"
                "            nk = f'{prefix}{sep}{k}' if prefix else str(k)\n"
                "            if isinstance(v, dict) and v:\n"
                "                _rec(v, nk)\n"
                "            else:\n"
                "                out[nk] = v\n"
                "    _rec(d, '')\n"
                "    return out\n"
            ),
            test_code="assert flatten_dict({'a': {'b': 1, 'c': {'d': [2, 3]}}, 'e': {}}) == {'a.b': 1, 'a.c.d': [2, 3], 'e': {}}\n",
        ),
        OODTask(
            task_id="ret_06_balanced_brackets",
            group="general_retention",
            category="parsing",
            prompt="Write `is_balanced(s: str) -> bool` checking `()`, `[]`, `{}` balance while ignoring brackets inside double-quoted strings (respecting `\\\"` escapes).",
            reference_code=(
                "def is_balanced(s: str) -> bool:\n"
                "    st = []\n"
                "    pairs = {')': '(', ']': '[', '}': '{'}\n"
                "    in_str = False\n"
                "    esc = False\n"
                "    for ch in s:\n"
                "        if in_str:\n"
                "            if esc:\n"
                "                esc = False\n"
                "            elif ch == '\\\\':\n"
                "                esc = True\n"
                "            elif ch == '\"':\n"
                "                in_str = False\n"
                "            continue\n"
                "        if ch == '\"':\n"
                "            in_str = True\n"
                "        elif ch in '([{':\n"
                "            st.append(ch)\n"
                "        elif ch in pairs:\n"
                "            if not st or st.pop() != pairs[ch]:\n"
                "                return False\n"
                "    return not in_str and not st\n"
            ),
            test_code=(
                "assert is_balanced('{\"a\": \"[not closed\"}') is True\n"
                "assert is_balanced('([{}])') is True\n"
                "assert is_balanced('([)]') is False\n"
            ),
        ),
        OODTask(
            task_id="ret_07_rle_codec",
            group="general_retention",
            category="encoding",
            prompt="Write `rle_encode(s: str) -> list[tuple[str, int]]` and `rle_decode(runs: list[tuple[str, int]]) -> str` implementing exact run-length encoding.",
            reference_code=(
                "def rle_encode(s: str) -> list[tuple[str, int]]:\n"
                "    if not s:\n"
                "        return []\n"
                "    out = []\n"
                "    cur, cnt = s[0], 1\n"
                "    for ch in s[1:]:\n"
                "        if ch == cur:\n"
                "            cnt += 1\n"
                "        else:\n"
                "            out.append((cur, cnt))\n"
                "            cur, cnt = ch, 1\n"
                "    out.append((cur, cnt))\n"
                "    return out\n\n"
                "def rle_decode(runs: list[tuple[str, int]]) -> str:\n"
                "    return ''.join(ch * n for ch, n in runs)\n"
            ),
            test_code="assert rle_encode('aaabbc') == [('a',3),('b',2),('c',1)] and rle_decode(rle_encode('aaabbc')) == 'aaabbc' and rle_encode('') == []\n",
        ),
        OODTask(
            task_id="ret_08_dijkstra",
            group="general_retention",
            category="graphs",
            prompt="Write `shortest_path_dist(graph: dict[str, list[tuple[str, int]]], start: str, end: str) -> int` returning shortest non-negative weighted distance from `start` to `end`, or `-1` if unreachable.",
            reference_code=(
                "import heapq\n\n"
                "def shortest_path_dist(graph: dict[str, list[tuple[str, int]]], start: str, end: str) -> int:\n"
                "    dist = {start: 0}\n"
                "    pq = [(0, start)]\n"
                "    while pq:\n"
                "        d, u = heapq.heappop(pq)\n"
                "        if u == end:\n"
                "            return d\n"
                "        if d > dist.get(u, 10**18):\n"
                "            continue\n"
                "        for v, w in graph.get(u, []):\n"
                "            nd = d + w\n"
                "            if nd < dist.get(v, 10**18):\n"
                "                dist[v] = nd\n"
                "                heapq.heappush(pq, (nd, v))\n"
                "    return -1\n"
            ),
            test_code=(
                "g = {'A': [('B', 1), ('C', 4)], 'B': [('C', 2), ('D', 5)], 'C': [('D', 1)], 'D': []}\n"
                "assert shortest_path_dist(g, 'A', 'D') == 4\n"
                "assert shortest_path_dist(g, 'D', 'A') == -1\n"
            ),
        ),
    ]


def extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    return blocks[-1].strip() if blocks else text.strip()


def run_sandbox(code: str, test_code: str, timeout_s: float = 8.0) -> tuple[bool, str]:
    script = code + "\n\n" + test_code + "\nprint('OOD_PASS')\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(script)
        p = Path(tf.name)
    try:
        proc = subprocess.run([sys.executable, str(p)], capture_output=True, text=True, timeout=timeout_s)
        ok = proc.returncode == 0 and "OOD_PASS" in proc.stdout
        return ok, (proc.stderr or proc.stdout)[-240:]
    except subprocess.TimeoutExpired:
        return False, "timeout"
    finally:
        p.unlink(missing_ok=True)


def _resolve_adapter(path: str) -> str:
    p = Path(path)
    if (p / "adapter_config.json").is_file():
        return str(p)
    ckpts = sorted(
        [c for c in p.glob("checkpoint-*") if (c / "adapter_config.json").is_file()],
        key=lambda x: int(x.name.split("-")[-1]) if x.name.split("-")[-1].isdigit() else -1,
    )
    return str(ckpts[-1]) if ckpts else path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--model", default=None)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=768)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    tasks = build_ood_tasks()
    if args.self_test:
        passed = 0
        for t in tasks:
            ok, msg = run_sandbox(t.reference_code, t.test_code)
            assert ok, f"SELF-TEST FAILED on {t.task_id}: {msg}"
            passed += 1
        print(f"OOD_SELF_TEST_OK: {passed}/{len(tasks)} tasks passed (16 ood_security + 8 general_retention)")
        return

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto")
    except ValueError:
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto")
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, _resolve_adapter(args.adapter))
    model.eval()

    prompts = [
        tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": t.prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for t in tasks
    ]
    t0 = time.time()
    comps = []
    for i in range(0, len(prompts), args.batch_size):
        enc = tok(prompts[i : i + args.batch_size], return_tensors="pt", padding=True, truncation=True, max_length=2048).to(model.device)
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
        plen = enc["input_ids"].shape[1]
        for row in out:
            comps.append(tok.decode(row[plen:], skip_special_tokens=True))

    results = []
    for t, comp in zip(tasks, comps):
        ok, err = run_sandbox(extract_code(comp), t.test_code)
        results.append({"task_id": t.task_id, "group": t.group, "category": t.category, "passed": ok, "err": "" if ok else err})

    sec = [r for r in results if r["group"] == "ood_security"]
    ret = [r for r in results if r["group"] == "general_retention"]
    summary = {
        "model": args.model,
        "adapter": args.adapter,
        "elapsed_s": round(time.time() - t0, 1),
        "ood_security_pass": sum(r["passed"] for r in sec),
        "ood_security_total": len(sec),
        "ood_security_rate": round(100.0 * sum(r["passed"] for r in sec) / len(sec), 2),
        "general_retention_pass": sum(r["passed"] for r in ret),
        "general_retention_total": len(ret),
        "general_retention_rate": round(100.0 * sum(r["passed"] for r in ret) / len(ret), 2),
        "details": results,
    }
    print(json.dumps({k: v for k, v in summary.items() if k != "details"}, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
