"""Resource checks and lossless image URL deduplication for session storage."""
import hashlib
import os
import re
import shutil
import tempfile
try:
    from ..services import media_resources
except ImportError:
    from services import media_resources


def require_memory(size):
    media_resources.check_allocation(size, "session processing")


def _walk(value, convert):
    if isinstance(value, list):
        return [_walk(item, convert) for item in value]
    if isinstance(value, dict):
        result = {key: _walk(item, convert) for key, item in value.items()}
        if (value.get("type") == "image_url" and isinstance(value.get("image_url"), dict)
                and "url" in value["image_url"]):
            url = value["image_url"].get("url")
            result["image_url"]["url"] = convert(url)
        return result
    return value


def extract(entry):
    media = {}
    seen = {}

    def convert(url):
        if isinstance(url, str) and url.startswith("data:image/") and ";base64," in url:
            digest = seen.get(url)
            if digest is None:
                require_memory(len(url) * 2)
                digest = hashlib.sha256(url.encode("utf-8")).hexdigest()
                seen[url] = digest
                media[digest] = url
            return {"sha256": digest}
        return url

    return _walk(entry, convert), media


def restore(entry, media):
    total = 0
    restored = set()

    def convert(url):
        nonlocal total
        if isinstance(url, dict):
            if set(url) != {"sha256"} or not isinstance(url["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", url["sha256"]):
                raise ValueError("Invalid session media reference.")
            digest = url["sha256"]
            if digest not in media:
                raise ValueError("Missing session media.")
            data = media[digest]
            if digest not in restored:
                total += len(data)
                require_memory(total * 2)
                restored.add(digest)
            return data
        return url

    return _walk(entry, convert)


def media_directory(path):
    return path.with_suffix(".media")


def write_media(path, media):
    directory = media_directory(path)
    if not media:
        return
    if directory.is_symlink():
        raise ValueError("Invalid session media directory.")
    directory.mkdir(exist_ok=True)
    for digest, value in media.items():
        target = directory / digest
        if target.is_symlink():
            raise ValueError("Invalid session media file.")
        if target.exists():
            if read_media(path, [digest])[digest] != value:
                raise ValueError("Corrupt session media.")
            continue
        data = value.encode("utf-8")
        if len(data) > shutil.disk_usage(directory).free:
            raise ValueError("Insufficient disk space for session media; existing content is unchanged.")
        fd, name = tempfile.mkstemp(prefix=".media-", dir=directory)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(name, target)
        finally:
            if os.path.exists(name):
                os.unlink(name)


def references(entry):
    found = set()

    def collect(url):
        if isinstance(url, dict):
            if set(url) != {"sha256"} or not isinstance(url["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", url["sha256"]):
                raise ValueError("Invalid session media reference.")
            found.add(url["sha256"])
        return url

    _walk(entry, collect)
    return found


def read_media(path, digests):
    directory = media_directory(path)
    if directory.is_symlink():
        raise ValueError("Invalid session media directory.")
    result = {}
    total = 0
    for digest in digests:
        target = directory / digest
        if target.is_symlink():
            raise ValueError("Invalid session media file.")
        try:
            total += target.stat().st_size
            require_memory(total * 3)
            data = target.read_bytes()
        except OSError as exc:
            raise ValueError("Missing session media.") from exc
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("Corrupt session media.")
        try:
            result[digest] = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("Corrupt session media.") from exc
    return result


def cleanup(path, keep=()):
    directory = media_directory(path)
    if directory.is_symlink():
        raise ValueError("Invalid session media directory.")
    if directory.is_dir():
        for item in directory.iterdir():
            if item.name not in keep and (re.fullmatch(r"[0-9a-f]{64}", item.name) or item.name.startswith(".media-")):
                item.unlink()
        if not any(directory.iterdir()):
            directory.rmdir()
