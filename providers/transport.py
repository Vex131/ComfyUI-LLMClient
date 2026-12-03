"""Shared provider URL, credential and HTTP transport primitives."""
import ipaddress
from urllib.parse import urlsplit
import aiohttp
from .errors import provider_http_error
try:
    from ..core.security import credstore
except ImportError:
    from core.security import credstore


_PRIVATE_HOSTS = ("127.0.0.1", "localhost", "::1")

# Explicit allowlist; the standard library also treats documentation prefixes as private.
_PRIVATE_NETWORKS = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("100.64.0.0/10"),
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("fc00::/7"),
    ipaddress.ip_network("fe80::/10"),
)


def normalize_root(base_url: str) -> str:
    root = base_url.rstrip("/")
    if "://" not in root:
        root = "http://" + root
    if not root.endswith("/v1"):
        root += "/v1"
    return root


def _host_is_private(url: str) -> bool:
    host = (urlsplit(url).hostname or "").strip("[]").lower()
    if host in _PRIVATE_HOSTS:
        return True
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return False
    return addr.is_loopback or any(addr in network for network in _PRIVATE_NETWORKS)


def transport_is_safe(base_url: str) -> bool:
    root = normalize_root(base_url)
    return urlsplit(root).scheme.lower() == "https" or _host_is_private(root)


def resolve_key(base_url: str) -> str:
    root = normalize_root(base_url)
    vault_key = credstore.get_secret("llm." + root)
    if vault_key and urlsplit(root).scheme.lower() != "https" and not _host_is_private(root):
        raise ValueError(
            "refusing to send credentials over plaintext HTTP to a public host: {}".format(root))
    return vault_key or ""


def origin_root(base_url: str) -> str:
    if "://" not in base_url:
        base_url = "http://" + base_url
    parts = urlsplit(base_url)
    return "{}://{}".format(parts.scheme, parts.netloc)


def _headers(api_key: str) -> dict:
    headers = {}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    return headers


async def _get_json(session, url: str, headers: dict):
    try:
        async with session.get(url, headers=headers, timeout=aiohttp.ClientTimeout(total=3),
                               allow_redirects=False) as resp:
            if resp.status != 200:
                return None
            return await resp.json(content_type=None)
    except (aiohttp.ClientError, ValueError, TimeoutError):
        return None


async def _post(session, url: str, headers: dict, json_body: dict = None, read_json=False):
    async with session.post(url, headers=headers, json=json_body, allow_redirects=False) as resp:
        if resp.status in (301, 302, 303, 307, 308):
            raise RuntimeError("HTTP {} redirect from {} not followed for credentialed requests".format(
                resp.status, url))
        if resp.status != 200:
            raise provider_http_error(resp.status, await resp.text())
        if read_json:
            return await resp.json(content_type=None)
