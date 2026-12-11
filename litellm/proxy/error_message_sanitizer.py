"""客户端可见错误信息的归一化（清掉 LiteLLM Router 追加的路由诊断噪音）。

LiteLLM Router 的兜底逻辑会往原始异常的 ``message`` 上追加路由内部状态：命中的
模型组、可用兜底列表、兜底失败的嵌套异常；内容策略与上下文超窗分支还会追加整份
``fallbacks`` 路由配置和文档链接。部分上游 provider 还会把整段请求原文回显回来
(``Received Messages=[...]``)。这些内容对调用方没有意义，又会把内部路由拓扑、
用户的请求正文带进错误响应。

这里只做**字符串归一化**，在写响应前执行（唯一出口是 ``ProxyException.to_dict``）：

- 保留事实：主错误、命中的模型组、实际尝试过的兜底目标、兜底自己的失败原因；
- 丢弃噪音：``Received Messages=[...]`` 请求回显、整份 fallbacks 配置、文档链接；
- 折叠重复的异常类前缀（``litellm.XxxError: XxxError:``）并压掉空行；
- 超长截断——上游把整段请求塞进错误正文时最常见。

异常对象本身不改：SpendLogs、失败日志与失败回调记录的仍是原始异常原文，
排障信息不会因为这里变少。
"""

import ast
import re
from typing import List, Optional

# 客户端错误正文上限：够放主错误 + 一两条兜底事实，又不会被上游的请求回显撑爆。
MAX_CLIENT_ERROR_MESSAGE_CHARS = 2000

# 清理前先按此上限截断：正文最终只保留 2000 字符，再往后逐字符扫描（括号配平）
# 纯属浪费——to_dict() 是同步跑在异步异常处理器里的，大回显会阻塞事件循环。
MAX_SCAN_CHARS = 256_000

_TRUNCATED_SUFFIX = " ... [truncated]"

_BRACKET_PAIRS = {"[": "]", "{": "}", "(": ")"}

# 上游 provider 回显的整段请求（Anthropic 兼容层常见）。
# 只认行首标记：工具参数等正文里出现同名子串时不能当成标记，否则会把后面的诊断
# 信息一起吞掉（用户完全可能让模型写网关配置或把报错贴进对话）。
_RECEIVED_MESSAGES_RE = re.compile(r"(?m)^[ \t]*Received Messages\s*=\s*(?=\[)")

# Router 追加的兜底目标（``Available Model Group Fallbacks=[...]``），恒在行首。
_FALLBACK_CANDIDATES_RE = re.compile(
    r"(?m)^[ \t]*Available Model Group Fallbacks\s*=\s*"
)

# ``No fallback model group found for original model_group=<group>. Fallbacks=[...]``
# （Router 直接拼在上一句后面，有时连分隔符都没有）
_NO_FALLBACK_RE = re.compile(
    r"No fallback model group found for original model_group\s*=\s*(?P<group>\S+?)\.\s*"
    r"(?=Fallbacks\s*=\s*(?:\[|None))"
)

# 紧跟在上一条后面的 ``Fallbacks=[...]`` / ``Fallbacks=None``。
_FALLBACKS_VALUE_RE = re.compile(r"Fallbacks\s*=\s*")

# Router 追加的整份路由配置（正文型，成行出现）。
_ROUTER_CONFIG_LINE_RE = re.compile(
    r"^\s*model=\S+\s*\.\s*(?:content_policy_fallback|context_window_fallbacks)\s*="
)
# 紧跟在上面那行后面的文档链接。
_ROUTER_DOC_HINT_LINE_RE = re.compile(
    r"^\s*Set '(?:content_policy_fallback|context_window_fallback)'\s*-\s*\S+\s*$"
)

# 剩下的 ``Fallbacks=[...]`` 配置块（括号内可能嵌套）。混在正文里的同名子串不动。
_FALLBACKS_BLOB_RE = re.compile(r"(?m)^[ \t]*Fallbacks\s*=\s*(?=\[)")

# Router 把 ``. Received Model Group=<group>`` 拼在上一句末尾，所以只认「行首」或
# 「句末 `. `」两处；正文（工具参数、用户贴进来的报错）里的同名子串不动。
_RECEIVED_MODEL_GROUP_RE = re.compile(
    r"(?m)(?:(?P<dot>\.)\s*|^[ \t]*|\n)\s*" r"Received Model Group\s*=\s*(?P<group>\S+)"
)
# Router 恒以 ``\nError doing the fallback: …`` 追加，只认行首。
_FALLBACK_ERROR_RE = re.compile(r"(?m)^[ \t]*Error doing the fallback\s*:\s*")

# ``litellm.AuthenticationError: AuthenticationError: ...`` 这类重复类名前缀。
_DUPLICATE_CLASS_RE = re.compile(
    r"\b(?P<name>[A-Za-z_][A-Za-z0-9_]*(?:Error|Exception)):\s*(?P=name)\b"
)


def sanitize_client_error_message(message: Optional[str]) -> str:
    """把网关内部错误文案归一化成客户端可读的版本（幂等）。"""
    if not message:
        return ""
    text = str(message)[:MAX_SCAN_CHARS]
    cleaned = _strip_router_noise(text)
    if cleaned == text:
        # 没命中任何网关噪音：原样返回，不要改写产品文案的排版。
        return _truncate(text)
    return _truncate(_tidy_lines(cleaned))


def _strip_router_noise(text: str) -> str:
    text = _drop_balanced_blocks(text, _RECEIVED_MESSAGES_RE)
    text = _rewrite_fallback_candidates(text)
    text = _rewrite_no_fallback_notes(text)
    # 必须先拆行首标记再按行删配置：Router 会把 ``. Received Model Group=…`` 直接拼
    # 在 ``Set '…' - https://…`` 那一行的末尾，标记留着就匹配不到整行，文档链接会漏给客户端。
    text = _label_router_markers(text)
    text = _drop_config_paragraphs(text)
    text = _drop_balanced_blocks(text, _FALLBACKS_BLOB_RE)
    return _collapse_duplicate_class_prefixes(text)


def _balanced_end(text: str, open_index: int) -> Optional[int]:
    """从 ``open_index`` 处的左括号找到配对右括号的下标；未闭合返回 ``None``。

    必须引号感知：回显的 messages/prompt 里会带 ``]``、``}`` 和转义引号，
    按纯字符计数会把括号块提前截断。
    """
    stack: List[str] = []
    quote: Optional[str] = None
    escaped = False
    for index in range(open_index, len(text)):
        char = text[index]
        if quote is not None:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
            continue
        if char in ("'", '"'):
            quote = char
        elif char in _BRACKET_PAIRS:
            stack.append(_BRACKET_PAIRS[char])
        elif stack and char == stack[-1]:
            stack.pop()
            if not stack:
                return index
    return None


def _drop_balanced_blocks(text: str, marker_re: "re.Pattern[str]") -> str:
    """删掉标记及其后的整块括号内容（标记后面紧跟 ``[`` 时）。"""
    while True:
        match = marker_re.search(text)
        if match is None:
            return text
        open_index = match.end()
        if not text.startswith("[", open_index):
            # 形状不符：只去掉标记本身，别吞掉后面的正文。
            text = text[: match.start()] + text[open_index:]
            continue
        end = _balanced_end(text, open_index)
        if end is None:
            return text[: match.start()].rstrip()
        text = text[: match.start()] + text[end + 1 :]


def _rewrite_fallback_candidates(text: str) -> str:
    """把 ``Available Model Group Fallbacks=[...]`` 换成一行兜底目标。"""
    while True:
        match = _FALLBACK_CANDIDATES_RE.search(text)
        if match is None:
            return text
        index = _skip_spaces(text, match.end())
        if text.startswith("[", index):
            end = _balanced_end(text, index)
            if end is None:
                return text[: match.start()].rstrip()
            line = _format_fallback_targets(text[index : end + 1])
            text = text[: match.start()] + line + text[end + 1 :]
            continue
        if text.startswith("None", index):
            # 「没有配置兜底」对调用方是噪音，整段去掉。
            text = text[: match.start()] + text[index + len("None") :]
            continue
        text = text[: match.start()] + text[index:]


def _skip_spaces(text: str, index: int) -> int:
    while index < len(text) and text[index].isspace():
        index += 1
    return index


def _format_fallback_targets(raw: str) -> str:
    """``['a', 'b']`` -> ``"\\nfallback candidates: a, b"``；解析不了就丢弃。"""
    try:
        value = ast.literal_eval(raw)
    except (ValueError, SyntaxError, TypeError, MemoryError):
        return ""
    if value is None or not isinstance(value, (list, tuple)):
        return ""
    names = [item.strip() for item in value if isinstance(item, str) and item.strip()]
    if not names:
        return ""
    return "\nfallback candidates: " + ", ".join(names)


def _rewrite_no_fallback_notes(text: str) -> str:
    """把「这个模型组没有配置兜底」的 Router 提示压成一行，并丢掉其后的配置值。"""
    while True:
        match = _NO_FALLBACK_RE.search(text)
        if match is None:
            return text
        label = "\nno fallback configured for model group: " + match.group("group")
        rest_index = match.end()
        value_match = _FALLBACKS_VALUE_RE.match(text, rest_index)
        if value_match is not None:
            value_start = _skip_spaces(text, value_match.end())
            if text.startswith("[", value_start):
                block_end = _balanced_end(text, value_start)
                rest_index = len(text) if block_end is None else block_end + 1
            elif text.startswith("None", value_start):
                rest_index = value_start + len("None")
        text = text[: match.start()] + label + text[rest_index:]


def _drop_config_paragraphs(text: str) -> str:
    """删掉 Router 追加的整份路由配置行与紧随其后的文档链接行。"""
    kept: List[str] = []
    for line in text.split("\n"):
        if _ROUTER_CONFIG_LINE_RE.match(line) or _ROUTER_DOC_HINT_LINE_RE.match(line):
            continue
        kept.append(line)
    return "\n".join(kept)


def _label_router_markers(text: str) -> str:
    """把路由内部标记（模型组 / 兜底失败）换成短标签，各占一行。"""
    text = _RECEIVED_MODEL_GROUP_RE.sub(_label_received_model_group, text)
    return _FALLBACK_ERROR_RE.sub("\nfallback error: ", text)


def _label_received_model_group(match: "re.Match[str]") -> str:
    # Router 用 ``. Received Model Group=`` 接在上一句末尾：保留句号，标记另起一行。
    prefix = ".\n" if match.group("dot") else "\n"
    return prefix + "model group: " + match.group("group")


def _collapse_duplicate_class_prefixes(text: str) -> str:
    """去掉相邻重复的异常类名（``XxxError: XxxError:`` -> ``XxxError:``）。"""
    while True:
        collapsed = _DUPLICATE_CLASS_RE.sub(lambda match: match.group("name"), text)
        if collapsed == text:
            return text
        text = collapsed


def _tidy_lines(text: str) -> str:
    """去掉空行与每行首尾空白。"""
    lines = [line.strip() for line in text.split("\n")]
    return "\n".join(line for line in lines if line)


def _truncate(text: str) -> str:
    if text.endswith(_TRUNCATED_SUFFIX):
        # 已经截断过（to_dict 可能被调用多次）：只把正文收敛回上限，不再叠加后缀。
        body = text[: -len(_TRUNCATED_SUFFIX)].rstrip()
        if len(body) <= MAX_CLIENT_ERROR_MESSAGE_CHARS:
            return text
        return body[:MAX_CLIENT_ERROR_MESSAGE_CHARS].rstrip() + _TRUNCATED_SUFFIX
    if len(text) <= MAX_CLIENT_ERROR_MESSAGE_CHARS:
        return text
    return text[:MAX_CLIENT_ERROR_MESSAGE_CHARS].rstrip() + _TRUNCATED_SUFFIX
