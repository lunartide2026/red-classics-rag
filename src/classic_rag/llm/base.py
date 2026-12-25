"""Unified LLM & Embedding provider protocols, shared prompts, presets, SSRF guards, and helpers."""

from __future__ import annotations

import asyncio
import ipaddress
import json
import math
import re
import socket
import urllib.parse
from collections.abc import AsyncGenerator, Callable, Iterable
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol, runtime_checkable

import httpcore
import httpx

DEFAULT_FALLBACK_CONTEXT_WINDOW = 128_000
DEFAULT_GEMINI_MAX_VECTOR_DISTANCE = 0.45
DEFAULT_BGE_MAX_VECTOR_DISTANCE = 0.50
NON_GEMINI_DEFAULT_MAX_VECTOR_DISTANCE = 0.60
MAX_HALFVEC_ABS_VALUE = 65_504.0


class ProviderAuthError(RuntimeError):
    """Missing or invalid API credentials (maps to HTTP 401)."""


class ProviderRateLimitError(RuntimeError):
    """Upstream API rate limit / quota exceeded (maps to HTTP 429)."""


class ProviderUpstreamError(RuntimeError):
    """Upstream LLM/Embedding gateway or transport error (maps to HTTP 502)."""


class ProviderBadRequestError(ValueError):
    """Invalid model parameter, dimension mismatch, or disallowed Base URL (maps to HTTP 400)."""


_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)[^/\s:@]+:[^/\s@]+@"), r"\1***:***@"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b"), "sk-***"),
    (re.compile(r"\bAIza[A-Za-z0-9_-]{10,}\b"), "AIza***"),
    (re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9_]{16,}|github_pat_[A-Za-z0-9_]{16,})\b"), "gh_***"),
    (re.compile(r"\b[0-9a-fA-F]{24,40}\.[A-Za-z0-9]{12,32}\b"), "zhipu-***"),
    (re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._\-]{8,}"), r"\1***"),
    (re.compile(r"(?i)([?&](?:api_key|key|access_token|token)=)[^&\s\"']+"), r"\1***"),
)

_NONSTANDARD_IPV4_LABEL_RE = re.compile(r"^(?:0x[0-9a-f]+|\d+)$", re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", flags=re.DOTALL | re.IGNORECASE)

_METADATA_HOSTS = frozenset(
    {
        "169.254.169.254",
        "100.100.100.200",
        "metadata.google.internal",
        "metadata.goog",
        "fd00:ec2::254",
    }
)

_OLLAMA_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "host.docker.internal"})

_RFC1918_V4 = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
)


def sanitize_error_message(raw: object) -> str:
    """Scrub echoed API keys, bearer tokens, query-param keys, and proxy credentials from errors."""
    text = str(raw or "").strip()
    for pat, repl in _SECRET_PATTERNS:
        text = pat.sub(repl, text)
    return text


def unwrap_provider_error(exc: BaseException) -> BaseException:
    """Unwrap ProviderBadRequestError / ProviderAuthError / ProviderRateLimitError wrapped by SDK transport errors."""
    cur: BaseException | None = exc
    for _ in range(5):
        if isinstance(
            cur,
            (ProviderBadRequestError, ProviderAuthError, ProviderRateLimitError),
        ):
            return cur
        nxt = cur.__cause__ or cur.__context__ if cur is not None else None
        if nxt is None or nxt is cur:
            break
        cur = nxt
    return exc


def _is_metadata_or_link_local_ip(addr: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    target = addr.ipv4_mapped if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped else addr
    if str(target) in _METADATA_HOSTS:
        return True
    return bool(target.is_link_local or target.is_unspecified or target.is_multicast)


def _is_private_or_loopback_ip(
    addr: ipaddress.IPv4Address | ipaddress.IPv6Address,
    *,
    is_domain_resolution: bool = False,
) -> bool:
    target = addr.ipv4_mapped if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped else addr
    if _is_metadata_or_link_local_ip(target):
        return True
    if target.is_loopback:
        return True
    if isinstance(target, ipaddress.IPv4Address):
        if any(target in net for net in _RFC1918_V4):
            return True
        # Allow 198.18.0.0/15 ONLY when resolving a domain name (Clash / Mihomo Fake-IP TUN compatibility),
        # while still blocking direct literal requests to 198.18.x.x or reserved IPs.
        if is_domain_resolution and target in ipaddress.ip_network("198.18.0.0/15"):
            return False
        return bool(target.is_private or target.is_reserved)
    return bool(target.is_private or target.is_reserved)


def _looks_like_nonstandard_ip_host(host: str) -> bool:
    """Catch shorthand/octal/hex dotted IPv4 notations like 127.1 or 0177.0.0.1 rejected by ipaddress."""
    parts = [p for p in (host or "").strip(".").split(".") if p]
    if not parts:
        return False
    return all(_NONSTANDARD_IPV4_LABEL_RE.fullmatch(p) is not None for p in parts)


def is_loopback_url(url: str) -> bool:
    try:
        host = (urllib.parse.urlsplit(url).hostname or "").strip().lower()
    except Exception:
        return False
    if host in _OLLAMA_LOCAL_HOSTS:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def is_allowed_local_ollama_target(
    host: str,
    port: int,
    *,
    provider_id: str,
    allow_local_ollama: bool,
) -> bool:
    return (
        allow_local_ollama
        and provider_id == "ollama"
        and host.lower() in _OLLAMA_LOCAL_HOSTS
        and port == 11434
    )


def validate_custom_base_url(
    url: str,
    *,
    provider_id: str,
    allow_local_ollama: bool = True,
    allow_private_base_url: bool = False,
) -> str:
    """Validate an outbound LLM/Embedding Base URL against SSRF, scheme abuse, and port scanning."""
    cleaned = (url or "").strip().rstrip("/")
    if not cleaned:
        raise ProviderBadRequestError(
            "使用自定义 OpenAI 兼容端点时必须填写 Base URL（例如 https://api.openai.com/v1）。"
        )

    try:
        parsed = urllib.parse.urlsplit(cleaned)
    except Exception as exc:
        raise ProviderBadRequestError(f"无效的 Base URL 格式：{cleaned}") from exc

    if parsed.scheme not in ("http", "https"):
        raise ProviderBadRequestError("Base URL 仅支持 https:// 或 http:// 协议。")
    if parsed.username or parsed.password:
        raise ProviderBadRequestError("Base URL 不允许包含内嵌账号或密码。")

    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ProviderBadRequestError("Base URL 缺少有效的主机名。")

    try:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
    except ValueError as exc:
        raise ProviderBadRequestError("Base URL 端口号无效。") from exc

    if host in _METADATA_HOSTS:
        raise ProviderBadRequestError("安全拦截：禁止将 Base URL 指向云实例元数据服务地址。")

    # Parse literal IP if present
    literal_ip: ipaddress.IPv4Address | ipaddress.IPv6Address | None = None
    try:
        literal_ip = ipaddress.ip_address(host)
    except ValueError:
        literal_ip = None

    if literal_ip is None and _looks_like_nonstandard_ip_host(host):
        raise ProviderBadRequestError("安全拦截：禁止在 Base URL 中使用非标准编码的 IP 地址格式。")

    if literal_ip is not None and _is_metadata_or_link_local_ip(literal_ip):
        raise ProviderBadRequestError("安全拦截：禁止将 Base URL 指向链路本地、未指定或元数据网段。")

    if is_allowed_local_ollama_target(
        host,
        port,
        provider_id=provider_id,
        allow_local_ollama=allow_local_ollama,
    ):
        return cleaned

    if allow_private_base_url:
        return cleaned

    if literal_ip is not None:
        if _is_private_or_loopback_ip(literal_ip, is_domain_resolution=False):
            raise ProviderBadRequestError(
                "安全拦截：禁止将 Base URL 指向本机回环或私有内网 IP（本地 Ollama 仅限使用 localhost:11434；如需连接内网推理网关，请在服务端 .env 开启 ALLOW_PRIVATE_BASE_URL=true）。"
            )
        return cleaned

    # Hostname checks when private base URLs are disallowed:
    if (
        host in _OLLAMA_LOCAL_HOSTS
        or host.endswith((".localhost", ".internal"))
        or "." not in host
    ):
        raise ProviderBadRequestError(
            "安全拦截：禁止将 Base URL 指向本机非 Ollama 端口或容器内网主机名。"
        )

    return cleaned


REWRITE_SYSTEM_PROMPT = """你是一位精通马克思主义政治经济学、列宁主义与毛泽东思想的文献检索专家。
你的任务是将用户的当前提问（结合近期对话上下文，先完成代词与指代消解）转译为经典原著中最可能出现的理论术语与独立完整的检索查询句，以便在向量库和关键词库中精准召回原文。

要求：
1. 若当前提问包含“这个问题”“那毛泽东呢”“上面第二点”等指代，必须结合对话历史还原成完整、独立的检索问句。
2. 提取 3-6 个经典理论核心关键词（如：相对过剩人口、产业后备军、绝对剩余价值、计件工资、异化劳动、金融资本、主要矛盾、人民内部矛盾、官僚主义等）。
3. 生成一句适合语义向量检索的经典理论风格改写问句（rewritten_query）。
4. 如果当前提问明显指向特定作者（马克思/恩格斯/列宁/毛泽东），可在 inferred_authors 中列出，否则返回空数组 []。
5. 严格只输出合法 JSON，不要输出任何额外解释或 markdown 代码块：
{"keywords": ["词1", "词2"], "rewritten_query": "...", "inferred_authors": []}
"""

COMPACT_SYSTEM_PROMPT = """你是一个严谨的对话上下文压缩助手。请把下面的早期对话历史（以及可能存在的旧摘要）压缩为一份高密度、结构清晰的中文摘要，供后续多轮对话继续作为背景上下文使用。

要求：
1. 保留用户讨论过的核心社会问题、追问方向、已明确的前提/筛选偏好、以及已经达成的关键理论结论与涉及的经典著作脉络。
2. 去除寒暄、重复表述和冗长展开，力求精炼准确（控制在 400-800 字以内）。
3. 绝不编造对话中未出现过的观点或引文。
4. 直接输出整理后的摘要正文，不要输出多余客套话。
"""


@dataclass
class RewriteResult:
    keywords: list[str] = field(default_factory=list)
    rewritten_query: str = ""
    inferred_authors: list[str] = field(default_factory=list)


@dataclass
class TokenUsage:
    prompt_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0


@dataclass
class StreamEvent:
    text: str = ""
    usage: TokenUsage | None = None


@dataclass
class ChatModelOption:
    id: str
    display_name: str
    input_token_limit: int
    supported_efforts: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ProviderPreset:
    id: str
    label: str
    protocol: str  # "gemini" | "openai" | "anthropic"
    default_base_url: str
    supports_chat: bool
    supports_embedding: bool
    requires_api_key: bool
    default_chat_model: str
    default_embed_model: str
    chat_model_suggestions: tuple[str, ...] = ()
    embed_model_suggestions: tuple[str, ...] = ()
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["chat_model_suggestions"] = list(self.chat_model_suggestions)
        d["embed_model_suggestions"] = list(self.embed_model_suggestions)
        return d


PROVIDER_PRESETS: tuple[ProviderPreset, ...] = (
    ProviderPreset(
        id="gemini",
        label="Google Gemini（原生）",
        protocol="gemini",
        default_base_url="",
        supports_chat=True,
        supports_embedding=True,
        requires_api_key=True,
        default_chat_model="gemini-2.5-flash",
        default_embed_model="gemini-embedding-001",
        chat_model_suggestions=("gemini-2.5-flash", "gemini-2.5-pro"),
        embed_model_suggestions=("gemini-embedding-001",),
        notes="支持原生长上下文、动态思考强度与 1024 维 Matryoshka 向量化",
    ),
    ProviderPreset(
        id="openai",
        label="OpenAI（GPT / o 系列）",
        protocol="openai",
        default_base_url="https://api.openai.com/v1",
        supports_chat=True,
        supports_embedding=True,
        requires_api_key=True,
        default_chat_model="gpt-4o",
        default_embed_model="text-embedding-3-small",
        embed_model_suggestions=("text-embedding-3-small", "text-embedding-3-large"),
        notes="官方 OpenAI API，支持对话与 1024 维 text-embedding-3",
    ),
    ProviderPreset(
        id="zhipu",
        label="智谱 GLM（BigModel）",
        protocol="openai",
        default_base_url="https://open.bigmodel.cn/api/paas/v4",
        supports_chat=True,
        supports_embedding=True,
        requires_api_key=True,
        default_chat_model="glm-5.3-flash",
        default_embed_model="embedding-3",
        chat_model_suggestions=("glm-5.3-flash", "glm-5.4", "glm-5.3", "glm-4.5", "glm-4.5-air"),
        embed_model_suggestions=("embedding-3",),
        notes="国内单 Key 一站式支持 GLM 对话与 1024 维 embedding-3 向量化",
    ),
    ProviderPreset(
        id="deepseek",
        label="DeepSeek（深度求索）",
        protocol="openai",
        default_base_url="https://api.deepseek.com/v1",
        supports_chat=True,
        supports_embedding=False,
        requires_api_key=True,
        default_chat_model="deepseek-chat",
        default_embed_model="",
        chat_model_suggestions=("deepseek-chat", "deepseek-reasoner"),
        notes="官方无 Embedding 接口，需单独搭配向量化服务商（国内推荐硅基流动 / 智谱 / 阿里百炼）",
    ),
    ProviderPreset(
        id="kimi",
        label="Kimi（月之暗面 Moonshot）",
        protocol="openai",
        default_base_url="https://api.moonshot.cn/v1",
        supports_chat=True,
        supports_embedding=False,
        requires_api_key=True,
        default_chat_model="kimi-k3.1-pro",
        default_embed_model="",
        chat_model_suggestions=("kimi-k3.1-pro", "kimi-k3.1-pro-highspeed", "kimi-k3"),
        notes="官方无 Embedding 接口，需单独搭配向量化服务商（国内推荐硅基流动 / 智谱 / 阿里百炼）",
    ),
    ProviderPreset(
        id="dashscope",
        label="阿里百炼（通义千问）",
        protocol="openai",
        default_base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        supports_chat=True,
        supports_embedding=True,
        requires_api_key=True,
        default_chat_model="qwen-plus",
        default_embed_model="text-embedding-v3",
        embed_model_suggestions=("text-embedding-v3", "text-embedding-v4"),
        notes="支持通义千问对话与 1024 维 text-embedding-v3/v4",
    ),
    ProviderPreset(
        id="siliconflow",
        label="硅基流动（SiliconFlow）",
        protocol="openai",
        default_base_url="https://api.siliconflow.cn/v1",
        supports_chat=True,
        supports_embedding=True,
        requires_api_key=True,
        default_chat_model="deepseek-ai/DeepSeek-V3",
        default_embed_model="BAAI/bge-m3",
        embed_model_suggestions=("BAAI/bge-m3", "BAAI/bge-large-zh-v1.5"),
        notes="支持主流开源大模型及原生 1024 维 BGE-M3 中文向量化",
    ),
    ProviderPreset(
        id="openrouter",
        label="OpenRouter（聚合网关）",
        protocol="openai",
        default_base_url="https://openrouter.ai/api/v1",
        supports_chat=True,
        supports_embedding=False,
        requires_api_key=True,
        default_chat_model="openai/gpt-4o-mini",
        default_embed_model="",
        notes="聚合多厂商对话模型，需单独选择向量化服务商",
    ),
    ProviderPreset(
        id="anthropic",
        label="Anthropic Claude（原生）",
        protocol="anthropic",
        default_base_url="https://api.anthropic.com",
        supports_chat=True,
        supports_embedding=False,
        requires_api_key=True,
        default_chat_model="claude-sonnet-4-20250514",
        default_embed_model="",
        notes="原生支持 Claude 流式与 Extended Thinking；无 Embedding 接口，需单独配置向量化服务商",
    ),
    ProviderPreset(
        id="ollama",
        label="本地 Ollama（免费本地）",
        protocol="openai",
        default_base_url="http://localhost:11434/v1",
        supports_chat=True,
        supports_embedding=True,
        requires_api_key=False,
        default_chat_model="qwen2.5:7b",
        default_embed_model="bge-m3",
        embed_model_suggestions=("bge-m3", "mxbai-embed-large"),
        notes="连接本地 Ollama（无需 API Key），推荐拉取 bge-m3 做本地 1024 维向量化",
    ),
    ProviderPreset(
        id="openai_compatible",
        label="自定义 OpenAI 兼容端点",
        protocol="openai",
        default_base_url="",
        supports_chat=True,
        supports_embedding=True,
        requires_api_key=True,
        default_chat_model="",
        default_embed_model="text-embedding-3-small",
        embed_model_suggestions=("text-embedding-3-small", "BAAI/bge-m3", "embedding-3", "gemini-embedding-001"),
        notes="兼容任意 One-API / New-API / vLLM / Gemini OpenAI 兼容地址",
    ),
)

PROVIDER_PRESET_MAP: dict[str, ProviderPreset] = {p.id: p for p in PROVIDER_PRESETS}

_TRUSTED_PRESET_HOSTS: frozenset[str] = frozenset(
    h
    for p in PROVIDER_PRESETS
    if p.default_base_url and p.id != "ollama"
    for h in [(urllib.parse.urlsplit(p.default_base_url).hostname or "").lower()]
    if h
) | frozenset({"generativelanguage.googleapis.com"})

_SHARED_HTTP_CLIENTS: dict[tuple[str, bool, bool], httpx.AsyncClient] = {}


def get_provider_preset(provider_id: str) -> ProviderPreset | None:
    return PROVIDER_PRESET_MAP.get((provider_id or "").strip().lower())


class _SSRFPinnedNetworkBackend(httpcore.AsyncNetworkBackend):
    """Resolve DNS once at socket connect time and pin TCP connection to the validated IP (defeats DNS Rebinding)."""

    def __init__(
        self,
        inner: httpcore.AsyncNetworkBackend,
        *,
        allow_local_ollama: bool,
        allow_private_base_url: bool,
    ) -> None:
        self._inner = inner
        self._allow_local_ollama = allow_local_ollama
        self._allow_private_base_url = allow_private_base_url

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Iterable[tuple[int, int, int | bytes]] | None = None,
    ) -> httpcore.AsyncNetworkStream:
        clean_host = (host or "").strip().lower().rstrip(".")
        if (
            not clean_host
            or clean_host in _TRUSTED_PRESET_HOSTS
            or (self._allow_local_ollama and clean_host in _OLLAMA_LOCAL_HOSTS and port == 11434)
            or self._allow_private_base_url
        ):
            return await self._inner.connect_tcp(
                host,
                port,
                timeout=timeout,
                local_address=local_address,
                socket_options=socket_options,
            )

        if clean_host in _METADATA_HOSTS:
            raise ProviderBadRequestError("安全拦截：禁止访问云实例元数据服务。")

        try:
            lit = ipaddress.ip_address(clean_host)
            if _is_private_or_loopback_ip(lit, is_domain_resolution=False):
                raise ProviderBadRequestError("安全拦截：目标 IP 属于受保护的回环或内网地址。")
            return await self._inner.connect_tcp(
                str(lit),
                port,
                timeout=timeout,
                local_address=local_address,
                socket_options=socket_options,
            )
        except ValueError:
            if _looks_like_nonstandard_ip_host(clean_host):
                raise ProviderBadRequestError("安全拦截：禁止使用非标准编码的 IP 地址格式。") from None

        if (
            clean_host in _OLLAMA_LOCAL_HOSTS
            or clean_host.endswith((".localhost", ".internal"))
            or "." not in clean_host
        ):
            raise ProviderBadRequestError("安全拦截：目标主机名属于受保护的本机或内网地址。")

        loop = asyncio.get_running_loop()
        infos = await loop.getaddrinfo(clean_host, port, type=socket.SOCK_STREAM)
        validated_ips: list[str] = []
        for info in infos:
            ip_str = info[4][0]
            try:
                resolved_ip = ipaddress.ip_address(ip_str)
            except ValueError:
                continue
            if _is_private_or_loopback_ip(resolved_ip, is_domain_resolution=True):
                raise ProviderBadRequestError(
                    f"安全拦截：域名 {clean_host} 解析到了受保护的内网或回环地址，请求已阻断。"
                )
            if ip_str not in validated_ips:
                validated_ips.append(ip_str)

        if not validated_ips:
            raise OSError(f"Unable to resolve host: {clean_host}")

        last_err: Exception | None = None
        for pinned_ip in validated_ips:
            try:
                return await self._inner.connect_tcp(
                    pinned_ip,
                    port,
                    timeout=timeout,
                    local_address=local_address,
                    socket_options=socket_options,
                )
            except Exception as exc:
                last_err = exc
        if last_err is not None:
            raise last_err
        raise OSError(f"Failed to connect to {clean_host}")

    async def connect_unix_socket(
        self,
        path: str,
        timeout: float | None = None,
        socket_options: Iterable[tuple[int, int, int | bytes]] | None = None,
    ) -> httpcore.AsyncNetworkStream:
        return await self._inner.connect_unix_socket(
            path, timeout=timeout, socket_options=socket_options
        )

    async def sleep(self, seconds: float) -> None:
        await self._inner.sleep(seconds)


def get_shared_async_http_client(
    *,
    proxy: str | None,
    allow_local_ollama: bool = True,
    allow_private_base_url: bool = False,
) -> httpx.AsyncClient:
    """Return a shared pooled AsyncClient with DNS-rebinding SSRF protection."""
    clean_proxy = (proxy or "").strip()
    cache_key = (clean_proxy, allow_local_ollama, allow_private_base_url)
    existing = _SHARED_HTTP_CLIENTS.get(cache_key)
    if existing is not None and not existing.is_closed:
        return existing

    async def _ssrf_request_guard(request: httpx.Request) -> None:
        host = (request.url.host or "").strip().lower().rstrip(".")
        port = request.url.port or (443 if request.url.scheme == "https" else 80)
        if not host or host in _TRUSTED_PRESET_HOSTS:
            return
        if host in _METADATA_HOSTS:
            raise ProviderBadRequestError("安全拦截：禁止访问云实例元数据服务。")
        if allow_local_ollama and host in _OLLAMA_LOCAL_HOSTS and port == 11434:
            return
        if allow_private_base_url:
            return
        try:
            lit = ipaddress.ip_address(host)
            if _is_private_or_loopback_ip(lit, is_domain_resolution=False):
                raise ProviderBadRequestError("安全拦截：目标 IP 属于受保护的回环或内网地址。")
            return
        except ValueError:
            if _looks_like_nonstandard_ip_host(host):
                raise ProviderBadRequestError("安全拦截：禁止使用非标准编码的 IP 地址格式。") from None

        if host in _OLLAMA_LOCAL_HOSTS or host.endswith((".localhost", ".internal")) or "." not in host:
            raise ProviderBadRequestError("安全拦截：目标主机名属于受保护的本机或内网地址。")

        # Always run pre-flight DNS inspection (even when a proxy is set) to block wildcard DNS
        # reflection domains (e.g. 127.0.0.1.nip.io / localtest.me) resolving to private/loopback IPs.
        loop = asyncio.get_running_loop()
        try:
            infos = await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except OSError:
            # Let httpx / remote proxy report standard connection error if host cannot be resolved locally
            return
        for info in infos:
            ip_str = info[4][0]
            try:
                resolved_ip = ipaddress.ip_address(ip_str)
            except ValueError:
                continue
            if _is_private_or_loopback_ip(resolved_ip, is_domain_resolution=True):
                raise ProviderBadRequestError(
                    f"安全拦截：域名 {host} 解析到了受保护的内网或回环地址，请求已阻断。"
                )

    transport: httpx.AsyncBaseTransport | None = None
    if not clean_proxy:
        base_transport = httpx.AsyncHTTPTransport()
        inner_pool = getattr(base_transport, "_pool", None)
        inner_backend = getattr(inner_pool, "_network_backend", None)
        if isinstance(inner_backend, httpcore.AsyncNetworkBackend):
            inner_pool._network_backend = _SSRFPinnedNetworkBackend(
                inner_backend,
                allow_local_ollama=allow_local_ollama,
                allow_private_base_url=allow_private_base_url,
            )
            transport = base_transport

    client_kwargs: dict[str, Any] = {
        "timeout": httpx.Timeout(60.0, connect=15.0),
        "follow_redirects": False,
        "event_hooks": {"request": [_ssrf_request_guard]},
    }
    if transport is not None:
        client_kwargs["transport"] = transport
    elif clean_proxy:
        client_kwargs["proxy"] = clean_proxy

    client = httpx.AsyncClient(**client_kwargs)
    _SHARED_HTTP_CLIENTS[cache_key] = client
    return client


async def close_shared_http_clients() -> None:
    """Close all pooled outbound httpx clients cleanly on application shutdown."""
    clients = list(_SHARED_HTTP_CLIENTS.values())
    _SHARED_HTTP_CLIENTS.clear()
    for c in clients:
        if not c.is_closed:
            await c.aclose()


def recommended_distance_for_embedding(signature: str) -> float:
    """Return calibrated default max cosine distance threshold per embedding model family."""
    lower = (signature or "").strip().lower()
    if lower.startswith("gemini:") or "gemini-embedding" in lower:
        return DEFAULT_GEMINI_MAX_VECTOR_DISTANCE
    if "bge-" in lower or "mxbai-" in lower:
        return DEFAULT_BGE_MAX_VECTOR_DISTANCE
    return NON_GEMINI_DEFAULT_MAX_VECTOR_DISTANCE


def strip_thinking_blocks(text: str) -> str:
    """Remove inline <think>...</think> reasoning blocks emitted by some OpenAI-compatible gateways."""
    if not text or "<think>" not in text.lower():
        return text
    return _THINK_BLOCK_RE.sub("", text).strip()


def parse_rewrite_json(raw_text: str, fallback_question: str) -> RewriteResult:
    without_think = strip_thinking_blocks(raw_text)
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", without_think.strip(), flags=re.DOTALL)
    # Extract first valid JSON object if model wrapped it with brief prose
    if not cleaned.startswith("{"):
        m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if m:
            cleaned = m.group(0)
    try:
        data = json.loads(cleaned)
        if not isinstance(data, dict):
            return RewriteResult(keywords=[], rewritten_query=fallback_question, inferred_authors=[])
        keywords = [str(k).strip() for k in data.get("keywords", []) if str(k).strip()]
        rewritten = str(data.get("rewritten_query", "")).strip() or fallback_question
        authors = [str(a).strip() for a in data.get("inferred_authors", []) if str(a).strip()]
        return RewriteResult(
            keywords=keywords,
            rewritten_query=rewritten,
            inferred_authors=authors,
        )
    except Exception:
        return RewriteResult(keywords=[], rewritten_query=fallback_question, inferred_authors=[])


def format_rewrite_prompt(question: str, history: list[dict[str, str]] | None = None) -> str:
    if not history:
        return question
    recent = history[-6:]
    hist_lines = []
    for m in recent:
        label = "用户" if m["role"] == "user" else "助手"
        snippet = m.get("content", "").strip()[:300]
        hist_lines.append(f"{label}：{snippet}")
    return (
        "近期对话上下文：\n"
        + "\n".join(hist_lines)
        + f"\n\n当前用户新提问：{question}\n请结合上下文还原指代并输出 JSON："
    )


def format_compact_prompt(
    existing_summary: str | None,
    messages_to_compact: list[dict[str, str]],
) -> str:
    parts = []
    if existing_summary:
        parts.append(f"【已有早期摘要】\n{existing_summary.strip()}")
    transcript = "\n\n".join(
        f"{'用户' if m['role'] == 'user' else '助手'}：{m['content']}"
        for m in messages_to_compact
    )
    parts.append(f"【需要合并压缩的对话内容】\n{transcript}")
    return "\n\n---\n\n".join(parts)


def estimate_tokens_heuristic(system_prompt: str, history: list[dict[str, str]]) -> int:
    total_chars = len(system_prompt or "") + sum(len(m.get("content", "")) for m in history)
    if total_chars <= 0:
        return 0
    return max(1, int(total_chars * 0.7))


def infer_context_window_for_model(model_id: str, provider_id: str = "") -> int:
    lower = (model_id or "").strip().lower()
    pid = (provider_id or "").strip().lower()

    # Honor explicit context window suffixes first (e.g. moonshot-v1-8k, moonshot-v1-32k, qwen-long-1m)
    if re.search(r"(?:^|[-_:/])8k(?:$|[-_])", lower):
        return 8_192
    if re.search(r"(?:^|[-_:/])16k(?:$|[-_])", lower):
        return 16_384
    if re.search(r"(?:^|[-_:/])32k(?:$|[-_])", lower):
        return 32_768
    if re.search(r"(?:^|[-_:/])64k(?:$|[-_])", lower):
        return 65_536
    if re.search(r"(?:^|[-_:/])128k(?:$|[-_])", lower):
        return 128_000
    if re.search(r"(?:^|[-_:/])200k(?:$|[-_])", lower):
        return 200_000
    if re.search(r"(?:^|[-_:/])1m(?:$|[-_])", lower) or "qwen-long" in lower:
        return 1_000_000

    if "gemma" in lower:
        if "gemma-2" in lower or "gemma-7b" in lower or "gemma-2b" in lower:
            return 8_192
        return 128_000
    if "gemini" in lower:
        return 1_048_576
    if any(k in lower for k in ("glm-5", "kimi-k3")):
        return 1_000_000
    if "claude" in lower:
        return 200_000
    if any(k in lower for k in ("gpt-5", "gpt-4.1", "o3", "o4")):
        return 200_000
    if pid == "ollama":
        return 32_768
    if any(k in lower for k in ("gpt-4o", "gpt-4-turbo", "o1", "qwen", "deepseek", "glm-4", "kimi", "moonshot")):
        return 128_000
    return DEFAULT_FALLBACK_CONTEXT_WINDOW


def validate_embedding_vectors(
    vectors: list[list[float]],
    expected_dim: int,
    signature: str,
) -> list[list[float]]:
    """Ensure every returned embedding matches PostgreSQL halfvec(1024) schema & float16 bounds."""
    for vec in vectors:
        if len(vec) != expected_dim:
            raise ProviderBadRequestError(
                f"向量模型 {signature} 返回了 {len(vec)} 维向量，但数据库要求固定 {expected_dim} 维。"
                f"请改用支持 1024 维输出的模型（如 gemini-embedding-001、text-embedding-3-small、embedding-3、text-embedding-v3 或 BAAI/bge-m3）。"
            )
        for val in vec:
            try:
                fval = float(val)
            except (TypeError, ValueError) as exc:
                raise ProviderBadRequestError(
                    f"向量模型 {signature} 返回了非数值分量。"
                ) from exc
            if not math.isfinite(fval) or abs(fval) > MAX_HALFVEC_ABS_VALUE:
                raise ProviderBadRequestError(
                    f"向量模型 {signature} 返回的向量包含无效数值（NaN/Inf 或超出 halfvec float16 上限 ±65504）。"
                )
    return vectors


@runtime_checkable
class ChatProvider(Protocol):
    provider_id: str

    def validate_credentials(self) -> None: ...

    async def get_context_window_limit(self, model_override: str | None = None) -> int: ...

    async def list_chat_models(self) -> list[ChatModelOption]: ...

    async def count_chat_tokens(
        self,
        system_prompt: str,
        history: list[dict[str, str]],
        model_override: str | None = None,
    ) -> int: ...

    async def rewrite_query(
        self,
        question: str,
        history: list[dict[str, str]] | None = None,
        model_override: str | None = None,
    ) -> RewriteResult: ...

    async def generate_answer(
        self,
        system_prompt: str,
        user_prompt: str,
        model_override: str | None = None,
        thinking_level_override: str | None = None,
    ) -> str: ...

    def stream_chat(
        self,
        system_prompt: str,
        history: list[dict[str, str]],
        current_user_prompt: str,
        model_override: str | None = None,
        thinking_level_override: str | None = None,
    ) -> AsyncGenerator[StreamEvent, None]: ...

    async def compact_history(
        self,
        existing_summary: str | None,
        messages_to_compact: list[dict[str, str]],
        model_override: str | None = None,
    ) -> str: ...


@runtime_checkable
class EmbeddingProvider(Protocol):
    provider_id: str

    @property
    def embedding_signature(self) -> str: ...

    @property
    def recommended_max_vector_distance(self) -> float: ...

    def validate_credentials(self) -> None: ...

    async def embed_texts(
        self,
        texts: list[str],
        task_type: str = "RETRIEVAL_DOCUMENT",
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> list[list[float]]: ...

    async def embed_query(self, query: str) -> list[float]: ...
