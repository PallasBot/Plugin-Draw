import asyncio
import base64
import json
import re
import shutil
import tempfile
from pathlib import Path
from urllib.parse import urljoin

import httpx
from curl_cffi import CurlMime
from curl_cffi.requests import AsyncSession as CffiAsyncSession
from curl_cffi.requests import RequestsError as CffiRequestsError
from nonebot import logger
from nonebot.adapters.onebot.v11 import Message, MessageSegment
from pallas.api.media import (
    ReferenceResolveResult,
    bytes_from_reference_token,
    decode_inline_image_reference,
    draw_reference_download_options,
    resolve_reference_inline_urls,
    strip_data_url_base64,
)
from pallas.api.messages import user_failure_reply
from pallas.core.foundation.logging import log_rate_limited

from .config import ImageApiBackend, image_gen_config
from .draw_progress import Stage, draw_stage
from .draw_route_observation import (
    record_draw_delivered,
    record_draw_failure,
    record_draw_processed,
)
from .image_request_options import ImageGenRequestOptions
from .replies import DRAW_VAGUE_REPLY


def schedule_persist_generated_draw(
    data: bytes,
    group_id: int,
    user_id: int,
    *,
    bot_id: int = 0,
    request_id: str | None = None,
    submitted_at: float | None = None,
) -> None:
    """后台归档，避免阻塞发图。"""

    from .draw_archive import archive_identity, persist_generated_draw

    if not request_id and (identity := archive_identity.get()) is not None:
        bot_id, request_id, submitted_at = identity

    async def job() -> None:
        try:
            await persist_generated_draw(
                data, group_id, user_id, bot_id=bot_id, request_id=request_id, submitted_at=submitted_at
            )
        except Exception as e:
            logger.warning("出图归档持久化失败，群 [{}]：{}", group_id, e)

    asyncio.create_task(job(), name=f"pallas_draw_archive:{group_id}:{user_id}")


def image_api_base(backend: ImageApiBackend) -> str:
    base = (backend.base_url or "").strip()
    if not base:
        return ""
    return base if base.endswith("/") else base + "/"


def image_gen_endpoint(backend: ImageApiBackend) -> str:
    b = image_api_base(backend)
    return urljoin(b, "v1/images/generations") if b else ""


def image_edits_endpoint(backend: ImageApiBackend) -> str:
    b = image_api_base(backend)
    return urljoin(b, "v1/images/edits") if b else ""


def image_gen_optional_headers() -> dict[str, str]:
    ua = (image_gen_config.http_user_agent or "").strip()
    return {"User-Agent": ua} if ua else {}


def effective_http_transport() -> str:
    raw = (image_gen_config.http_transport or "auto").strip().lower()
    if raw in ("", "auto"):
        return "auto"
    if raw in ("httpx", "curl", "cffi"):
        return raw
    logger.warning("未知图片 HTTP 传输方式 [{}]，已回退到 auto", raw)
    return "auto"


def effective_request_timeout(override: float | None = None) -> float:
    """单次 POST 超时；override 通常为画画总超时剩余秒数。"""
    base = image_gen_config.request_timeout
    if override is None:
        return base
    return max(1.0, min(base, override))


def request_timeout_for_deadline(remaining_seconds: float) -> float:
    return effective_request_timeout(remaining_seconds)


_MIN_BACKEND_ATTEMPT_TIMEOUT = 20.0


def request_timeout_for_backend_attempt(
    remaining_seconds: float,
    *,
    backends_remaining: int,
    param_attempts_remaining: int,
    primary_backend: bool = False,
) -> float:
    """单次上游 POST 超时。

    仅一个网关时用满请求超时；有备线时为主网关预留后续预算，避免一次读超时耗尽总超时。
    备用网关按剩余预算均分。
    """
    base = effective_request_timeout(remaining_seconds)
    if backends_remaining <= 1 and primary_backend:
        return base
    if primary_backend and backends_remaining > 1:
        # 主网关不套用 backend_attempt_timeout 硬顶，只预留备线最低预算。
        reserve = _MIN_BACKEND_ATTEMPT_TIMEOUT * (backends_remaining - 1)
        available = max(_MIN_BACKEND_ATTEMPT_TIMEOUT, remaining_seconds - reserve)
        return min(base, available)
    attempts_left = max(1, backends_remaining) * max(1, param_attempts_remaining)
    if attempts_left <= 1:
        return base
    fair_share = max(_MIN_BACKEND_ATTEMPT_TIMEOUT, remaining_seconds / attempts_left)
    hard_cap = image_gen_config.backend_attempt_timeout
    if hard_cap > 0:
        fair_share = min(fair_share, hard_cap)
    return min(base, fair_share)


def cffi_error_is_timeout(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "(28)" in msg or "timed out" in msg or "timeout" in msg


_EOF_FAILURE_RE = re.compile(
    r"\b(?:eof|end of file|end of stream|end of response|incomplete chunked read|"
    r"incomplete message body|incomplete read|peer closed connection|"
    r"server disconnected without sending a response|transfer closed with outstanding read data)\b",
    re.IGNORECASE,
)


def is_eof_failure(value: str | BaseException) -> bool:
    if isinstance(value, BaseException):
        message = str(value)
    else:
        try:
            data = json.loads(value)
        except (TypeError, json.JSONDecodeError):
            message = value
        else:
            error = data.get("error") if isinstance(data, dict) else None
            if isinstance(error, dict):
                message = " ".join(str(error.get(key) or "") for key in ("message", "type", "code"))
            elif isinstance(error, str):
                message = error
            else:
                message = ""
    return bool(_EOF_FAILURE_RE.search(message))


def httpx_cap_after_cffi_timeout(req_timeout_cap: float | None) -> float | None:
    """cffi 读超时后若预算仍够，给 httpx 一段独立时间再试。"""
    budget = effective_request_timeout(req_timeout_cap)
    if budget < 50:
        return None
    fallback = max(45.0, min(image_gen_config.request_timeout, budget * 0.55))
    return fallback if fallback >= 45 else None


async def try_httpx_after_cffi_timeout(
    exc: BaseException,
    req_timeout_cap: float | None,
    httpx_call,
) -> tuple[int, str] | None:
    if not cffi_error_is_timeout(exc):
        return None
    cap = httpx_cap_after_cffi_timeout(req_timeout_cap)
    if cap is None:
        return None
    log_rate_limited(
        logger,
        "info",
        "draw.cffi_timeout_retry",
        "Cffi request timed out while reading the image, retrying via httpx with a [{}] seconds cap "
        "to prioritize image delivery",
        f"{cap:.0f}",
    )
    return await httpx_call(cap)


def image_gen_auth_headers_json(backend: ImageApiBackend) -> dict[str, str]:
    h = {
        "Authorization": f"Bearer {backend.api_key}",
        "Content-Type": "application/json",
    }
    h.update(image_gen_optional_headers())
    return h


def image_gen_auth_headers_multipart(backend: ImageApiBackend) -> dict[str, str]:
    h = {"Authorization": f"Bearer {backend.api_key}"}
    h.update(image_gen_optional_headers())
    return h


async def httpx_post_generations(
    client: httpx.AsyncClient,
    url: str,
    headers: dict[str, str],
    payload: dict[str, object],
    *,
    req_timeout_cap: float | None = None,
) -> tuple[int, str]:
    req_timeout = effective_request_timeout(req_timeout_cap)
    r = await client.post(
        url,
        headers=headers,
        json=payload,
        timeout=httpx.Timeout(req_timeout, connect=min(30.0, req_timeout)),
    )
    return r.status_code, r.text


async def curl_cffi_post_generations(
    url: str,
    headers: dict[str, str],
    payload: dict[str, object],
    *,
    req_timeout_cap: float | None = None,
) -> tuple[int, str]:
    cfg = image_gen_config
    impersonate = (cfg.tls_impersonate or "").strip()
    if not impersonate:
        raise ValueError("tls_impersonate 为空")
    req_timeout = effective_request_timeout(req_timeout_cap)
    async with CffiAsyncSession() as session:
        r = await session.post(
            url,
            headers=headers,
            json=payload,
            impersonate=impersonate,
            timeout=req_timeout,
        )
        return r.status_code, r.text


async def curl_post_generations(
    url: str,
    headers: dict[str, str],
    payload: dict[str, object],
    *,
    req_timeout_cap: float | None = None,
) -> tuple[int, str]:
    if not shutil.which("curl"):
        raise RuntimeError("未找到 curl 可执行文件，请安装 curl 或将 pallas_image_http_transport 设为 httpx")
    timeout_s = int(max(10, min(effective_request_timeout(req_timeout_cap), 600)))
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".json", delete=False) as tf:
        json.dump(payload, tf, ensure_ascii=False)
        body_path = tf.name
    try:
        args: list[str] = [
            "curl",
            "-sS",
            "-m",
            str(timeout_s),
            "--connect-timeout",
            "30",
            "-X",
            "POST",
            url,
            "-w",
            "\n%{http_code}",
        ]
        for k, v in headers.items():
            args.extend(["-H", f"{k}: {v}"])
        args.extend(["--data-binary", f"@{body_path}"])
        proc = await asyncio.create_subprocess_exec(
            *args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await proc.communicate()
        if proc.returncode != 0:
            err = stderr.decode("utf-8", errors="replace")[:800]
            raise RuntimeError(f"curl 退出码 {proc.returncode}: {err}")
        raw = stdout.decode("utf-8", errors="replace")
        if "\n" not in raw:
            return 0, raw
        body, code_line = raw.rsplit("\n", 1)
        try:
            return int(code_line.strip()), body
        except ValueError:
            return 0, raw
    finally:

        def unlink_body() -> None:
            Path(body_path).unlink(missing_ok=True)

        try:
            await asyncio.to_thread(unlink_body)
        except OSError:
            pass


async def post_generations_with_transport(
    client: httpx.AsyncClient,
    url: str,
    headers: dict[str, str],
    payload: dict[str, object],
    *,
    req_timeout_cap: float | None = None,
    eof_retry: bool = False,
) -> tuple[int, str]:
    mode = effective_http_transport()
    cfg = image_gen_config
    if eof_retry and mode == "auto" and (cfg.tls_impersonate or "").strip():
        return await httpx_post_generations(
            client,
            url,
            headers,
            payload,
            req_timeout_cap=req_timeout_cap,
        )
    if mode == "curl":
        return await curl_post_generations(url, headers, payload, req_timeout_cap=req_timeout_cap)
    if mode == "httpx":
        return await httpx_post_generations(client, url, headers, payload, req_timeout_cap=req_timeout_cap)
    if mode == "cffi":
        return await curl_cffi_post_generations(url, headers, payload, req_timeout_cap=req_timeout_cap)
    tcap = req_timeout_cap
    if (cfg.tls_impersonate or "").strip():
        try:
            return await curl_cffi_post_generations(url, headers, payload, req_timeout_cap=tcap)
        except (CffiRequestsError, OSError, ValueError) as e:
            if is_eof_failure(e):
                raise
            ret = await try_httpx_after_cffi_timeout(
                e,
                tcap,
                lambda cap: httpx_post_generations(client, url, headers, payload, req_timeout_cap=cap),
            )
            if ret is not None:
                return ret
            if cffi_error_is_timeout(e):
                raise
            log_rate_limited(
                logger,
                "warning",
                "draw.generations_cffi_fallback",
                "Image generations via cffi transport failed, falling back to httpx [{}]",
                type(e).__name__,
            )
    try:
        return await httpx_post_generations(client, url, headers, payload, req_timeout_cap=tcap)
    except httpx.ConnectError as e:
        log_rate_limited(
            logger,
            "warning",
            "draw.generations_connect_fallback",
            "Image generations failed to connect via httpx, falling back to curl [{}]",
            type(e).__name__,
        )
        return await curl_post_generations(url, headers, payload, req_timeout_cap=req_timeout_cap)


def should_send_response_format(backend: ImageApiBackend, opts: ImageGenRequestOptions) -> bool:
    if backend.omit_response_format:
        return False
    return bool(opts.response_format)


def edit_request_fields(
    prompt: str,
    backend: ImageApiBackend,
    *,
    options: ImageGenRequestOptions | None = None,
) -> dict[str, str]:
    opts = options or ImageGenRequestOptions.from_config()
    data: dict[str, str] = {"prompt": prompt, "model": backend.model}
    if opts.size:
        data["size"] = opts.size
    elif opts.aspect_ratio:
        data["aspect_ratio"] = opts.aspect_ratio
    if opts.quality:
        data["quality"] = opts.quality
    if should_send_response_format(backend, opts):
        data["response_format"] = opts.response_format
    return data


async def httpx_post_edits(
    client: httpx.AsyncClient,
    image_blobs: list[bytes],
    prompt: str,
    backend: ImageApiBackend,
    *,
    options: ImageGenRequestOptions | None = None,
    req_timeout_cap: float | None = None,
) -> tuple[int, str]:
    endpoint = image_edits_endpoint(backend)
    headers = image_gen_auth_headers_multipart(backend)
    files: list[tuple[str, tuple[str, bytes, str]]] = []
    for i, blob in enumerate(image_blobs):
        files.append(("image", (f"ref_{i}.png", blob, "image/png")))
    data = edit_request_fields(prompt, backend, options=options)
    req_timeout = effective_request_timeout(req_timeout_cap)
    r = await client.post(
        endpoint,
        headers=headers,
        files=files,
        data=data,
        timeout=httpx.Timeout(req_timeout, connect=min(30.0, req_timeout)),
    )
    return r.status_code, r.text


async def curl_cffi_post_edits(
    image_blobs: list[bytes],
    prompt: str,
    backend: ImageApiBackend,
    *,
    options: ImageGenRequestOptions | None = None,
    req_timeout_cap: float | None = None,
) -> tuple[int, str]:
    cfg = image_gen_config
    impersonate = (cfg.tls_impersonate or "").strip()
    if not impersonate:
        raise ValueError("tls_impersonate 为空")
    endpoint = image_edits_endpoint(backend)
    headers = image_gen_auth_headers_multipart(backend)
    mp = CurlMime()
    for i, blob in enumerate(image_blobs):
        mp.addpart("image", data=blob, filename=f"ref_{i}.png", content_type="image/png")
    data = edit_request_fields(prompt, backend, options=options)
    req_timeout = effective_request_timeout(req_timeout_cap)
    async with CffiAsyncSession() as session:
        r = await session.post(
            endpoint,
            headers=headers,
            multipart=mp,
            data=data,
            impersonate=impersonate,
            timeout=req_timeout,
        )
        return r.status_code, r.text


async def curl_post_edits(
    image_blobs: list[bytes],
    prompt: str,
    backend: ImageApiBackend,
    *,
    options: ImageGenRequestOptions | None = None,
    req_timeout_cap: float | None = None,
) -> tuple[int, str]:
    if not shutil.which("curl"):
        raise RuntimeError("未找到 curl 可执行文件")
    endpoint = image_edits_endpoint(backend)
    headers = image_gen_auth_headers_multipart(backend)
    timeout_s = int(max(10, min(effective_request_timeout(req_timeout_cap), 600)))
    with tempfile.TemporaryDirectory() as td:
        args: list[str] = [
            "curl",
            "-sS",
            "-m",
            str(timeout_s),
            "--connect-timeout",
            "30",
            "-X",
            "POST",
            endpoint,
            "-w",
            "\n%{http_code}",
        ]
        for k, v in headers.items():
            args.extend(["-H", f"{k}: {v}"])
        for i, blob in enumerate(image_blobs):
            p = Path(td) / f"ref_{i}.png"
            await asyncio.to_thread(p.write_bytes, blob)
            args.extend(["-F", f"image=@{p};type=image/png"])
        form = edit_request_fields(prompt, backend, options=options)
        for key, value in form.items():
            args.extend(["--form-string", f"{key}={value}"])
        proc = await asyncio.create_subprocess_exec(
            *args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await proc.communicate()
        if proc.returncode != 0:
            err = stderr.decode("utf-8", errors="replace")[:800]
            raise RuntimeError(f"curl 退出码 {proc.returncode}: {err}")
        raw = stdout.decode("utf-8", errors="replace")
        if "\n" not in raw:
            return 0, raw
        body, code_line = raw.rsplit("\n", 1)
        try:
            return int(code_line.strip()), body
        except ValueError:
            return 0, raw


async def post_edits_with_transport(
    client: httpx.AsyncClient,
    image_blobs: list[bytes],
    prompt: str,
    backend: ImageApiBackend,
    *,
    options: ImageGenRequestOptions | None = None,
    req_timeout_cap: float | None = None,
    eof_retry: bool = False,
) -> tuple[int, str]:
    mode = effective_http_transport()
    cfg = image_gen_config
    tcap = req_timeout_cap
    if eof_retry and mode == "auto" and (cfg.tls_impersonate or "").strip():
        return await httpx_post_edits(
            client,
            image_blobs,
            prompt,
            backend,
            options=options,
            req_timeout_cap=tcap,
        )
    if mode == "curl":
        return await curl_post_edits(image_blobs, prompt, backend, options=options, req_timeout_cap=tcap)
    if mode == "httpx":
        return await httpx_post_edits(client, image_blobs, prompt, backend, options=options, req_timeout_cap=tcap)
    if mode == "cffi":
        return await curl_cffi_post_edits(image_blobs, prompt, backend, options=options, req_timeout_cap=tcap)
    if (cfg.tls_impersonate or "").strip():
        try:
            return await curl_cffi_post_edits(image_blobs, prompt, backend, options=options, req_timeout_cap=tcap)
        except (CffiRequestsError, OSError, ValueError) as e:
            if is_eof_failure(e):
                raise
            ret = await try_httpx_after_cffi_timeout(
                e,
                tcap,
                lambda cap: httpx_post_edits(
                    client,
                    image_blobs,
                    prompt,
                    backend,
                    options=options,
                    req_timeout_cap=cap,
                ),
            )
            if ret is not None:
                return ret
            if cffi_error_is_timeout(e):
                raise
            log_rate_limited(
                logger,
                "warning",
                "draw.edits_cffi_fallback",
                "Image edits via cffi transport failed, falling back to httpx [{}]",
                type(e).__name__,
            )
    try:
        return await httpx_post_edits(client, image_blobs, prompt, backend, options=options, req_timeout_cap=tcap)
    except httpx.ConnectError as e:
        log_rate_limited(
            logger,
            "warning",
            "draw.edits_connect_fallback",
            "Image edits failed to connect via httpx, falling back to curl [{}]",
            type(e).__name__,
        )
        return await curl_post_edits(image_blobs, prompt, backend, options=options, req_timeout_cap=tcap)


MIN_GENERATED_IMAGE_BYTES = 64


def is_valid_generated_image(data: bytes) -> bool:
    """校验上游返回的图片字节：magic + 最小长度，过滤 HTML/空包等伪 200。"""
    if not data or len(data) < MIN_GENERATED_IMAGE_BYTES:
        return False
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return True
    if data.startswith(b"\xff\xd8\xff"):
        return True
    if data.startswith((b"GIF87a", b"GIF89a")):
        return True
    if len(data) >= 12 and data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return True
    return False


def image_bytes_from_payload_field(url: str | None, b64: str | None) -> tuple[str | None, bytes | None]:
    if isinstance(b64, str) and b64.strip():
        try:
            return None, base64.b64decode(strip_data_url_base64(b64))
        except Exception:
            return None, None
    if isinstance(url, str) and url.strip():
        u = url.strip()
        inline = decode_inline_image_reference(u)
        if inline is not None:
            return None, inline
        return u, None
    return None, None


def extract_image_from_generation_payload(
    data: object,
) -> tuple[str | None, bytes | None]:
    if not isinstance(data, dict):
        return None, None
    items = data.get("data")
    if isinstance(items, list) and items:
        first = items[0]
        if isinstance(first, dict):
            remote, raw = image_bytes_from_payload_field(first.get("url"), first.get("b64_json"))
            if raw or remote:
                return remote, raw
    inner = data.get("data")
    if isinstance(inner, dict):
        remote, raw = image_bytes_from_payload_field(inner.get("url"), inner.get("b64_json"))
        if raw or remote:
            return remote, raw
    return image_bytes_from_payload_field(
        data.get("url") if isinstance(data.get("url"), str) else None,
        data.get("b64_json") if isinstance(data.get("b64_json"), str) else None,
    )


async def resolve_reference_urls_for_upstream(
    client: httpx.AsyncClient,
    ref_urls: list[str],
    *,
    download_timeout: float | None = None,
) -> ReferenceResolveResult:
    return await resolve_reference_inline_urls(
        client,
        ref_urls,
        options=draw_reference_download_options(image_gen_config),
        download_timeout=download_timeout,
    )


async def bytes_from_image_reference(
    client: httpx.AsyncClient,
    url: str,
    *,
    download_timeout: float | None = None,
) -> bytes | None:
    return await bytes_from_reference_token(
        client,
        url,
        options=draw_reference_download_options(image_gen_config),
        download_timeout=download_timeout,
    )


async def download_reference_images(
    client: httpx.AsyncClient,
    ref_urls: list[str],
    *,
    download_timeout: float | None = None,
) -> list[tuple[str, bytes]]:
    if not ref_urls:
        return []
    ref_timeout = download_timeout if download_timeout is not None else image_gen_config.ref_download_timeout

    async def one(url: str) -> bytes | None:
        return await bytes_from_image_reference(client, url, download_timeout=ref_timeout)

    results = await asyncio.gather(*(one(u) for u in ref_urls))
    return [(url, b) for url, b in zip(ref_urls, results, strict=True) if b]


def generations_payload(
    prompt: str,
    ref_urls: list[str],
    *,
    model: str,
    backend: ImageApiBackend,
    options: ImageGenRequestOptions | None = None,
) -> dict[str, object]:
    opts = options or ImageGenRequestOptions.from_config()
    body: dict[str, object] = {
        "model": model,
        "prompt": prompt,
    }
    if opts.size:
        body["size"] = opts.size
    elif opts.aspect_ratio:
        body["aspect_ratio"] = opts.aspect_ratio
    if opts.quality:
        body["quality"] = opts.quality
    if should_send_response_format(backend, opts):
        body["response_format"] = opts.response_format
    merge = image_gen_config.merge_reference_urls_into_prompt
    images = [url for url in ref_urls if not merge or url.startswith("data:")]
    if images and opts.include_ref_images:
        body["image"] = images
    return body


def message_at_user(user_id: int, tail: str | Message | MessageSegment) -> Message:
    """群内回复前 @ 指定成员，便于指向发起命令的用户。"""
    head = MessageSegment.at(user_id)
    space = MessageSegment.text(" ")
    if isinstance(tail, str):
        return head + space + MessageSegment.text(tail)
    if isinstance(tail, Message):
        return head + space + tail
    return head + space + tail


def optional_message_at_user(
    user_id: int | None, tail: str | Message | MessageSegment
) -> str | Message | MessageSegment:
    if user_id is None:
        return tail
    return message_at_user(user_id, tail)


def image_api_body_issue_label(body_text: str) -> str | None:
    """HTTP 200 时正文是否可发图；不可用时返回简短原因。"""
    try:
        data = json.loads(body_text)
    except Exception:
        return "invalid_json"
    if not isinstance(data, dict):
        return "invalid_shape"
    if data.get("error") is not None:
        return "upstream_error"
    remote_url, raw = extract_image_from_generation_payload(data)
    if raw:
        return None if is_valid_generated_image(raw) else "invalid_image"
    if remote_url:
        return None
    return "no_image"


async def reply_from_image_api_json(
    matcher,
    client: httpx.AsyncClient,
    body_text: str,
    at_user_id: int | None = None,
    persist_draw: tuple[int, int] | None = None,
    *,
    finish_on_error: bool = True,
    route_backend: ImageApiBackend | None = None,
    generation_stage: Stage | None = None,
) -> bool:
    try:
        data = json.loads(body_text)
    except Exception:
        record_draw_failure("invalid_upstream_response")
        log_rate_limited(logger, "warning", "draw.invalid_json", "Image API returned invalid JSON")
        if finish_on_error:
            await matcher.finish(optional_message_at_user(at_user_id, DRAW_VAGUE_REPLY))
        return False

    if not isinstance(data, dict):
        record_draw_failure("invalid_upstream_response")
        if finish_on_error:
            await matcher.finish(optional_message_at_user(at_user_id, DRAW_VAGUE_REPLY))
        return False

    if data.get("error") is not None:
        # Reuse the HTTP error classifier only for the explicit error body;
        # successful image payloads need not be parsed or decoded twice.
        from .draw_attempts import classify_http_failure

        record_draw_failure(classify_http_failure(200, body_text))
        if finish_on_error:
            await matcher.finish(
                optional_message_at_user(
                    at_user_id,
                    user_failure_reply(body_text, vague_reply=DRAW_VAGUE_REPLY),
                )
            )
        return False

    remote_url, raw = extract_image_from_generation_payload(data)

    async def send_validated_image(image_bytes: bytes) -> bool:
        if not is_valid_generated_image(image_bytes):
            record_draw_failure("invalid_upstream_response")
            log_rate_limited(
                logger,
                "warning",
                "draw.image_rejected",
                "Generated image was rejected because it is not a valid image: length [{}] bytes",
                len(image_bytes),
            )
            return False
        if generation_stage:
            await generation_stage.finish()
        record_draw_processed(data.get("model"), route_backend)
        try:
            async with draw_stage("draw_delivery"):
                await matcher.send(optional_message_at_user(at_user_id, MessageSegment.image(image_bytes)))
        except Exception:
            record_draw_failure("delivery_failed")
            raise
        if persist_draw:
            schedule_persist_generated_draw(image_bytes, persist_draw[0], persist_draw[1])
        record_draw_delivered()
        return True

    if raw:
        if await send_validated_image(raw):
            return True
        if finish_on_error:
            await matcher.finish(optional_message_at_user(at_user_id, DRAW_VAGUE_REPLY))
        return False
    if remote_url:
        inline = decode_inline_image_reference(remote_url)
        if inline is not None:
            if await send_validated_image(inline):
                return True
            if finish_on_error:
                await matcher.finish(optional_message_at_user(at_user_id, DRAW_VAGUE_REPLY))
            return False
        try:
            async with draw_stage("draw_download") as stage:
                img_resp = await client.get(remote_url)
                stage.failed = img_resp.status_code != 200
        except httpx.HTTPError:
            img_resp = None
        if img_resp is not None and img_resp.status_code == 200:
            if await send_validated_image(img_resp.content):
                return True
        else:
            record_draw_failure("download_failed")
        log_rate_limited(logger, "warning", "draw.download_failed", "Failed to download the generated image")
        if finish_on_error:
            await matcher.finish(optional_message_at_user(at_user_id, DRAW_VAGUE_REPLY))
        return False
    record_draw_failure("invalid_upstream_response")
    log_rate_limited(logger, "warning", "draw.no_image", "Image API response is missing an image URL or base64 payload")
    if finish_on_error:
        await matcher.finish(optional_message_at_user(at_user_id, DRAW_VAGUE_REPLY))
    return False


async def reply_generated_image_bytes(
    matcher,
    image_bytes: bytes,
    *,
    at_user_id: int | None = None,
    persist_draw: tuple[int, int] | None = None,
) -> bool:
    if not is_valid_generated_image(image_bytes):
        log_rate_limited(
            logger,
            "warning",
            "draw.image_rejected",
            "Generated image was rejected because it is not a valid image: length [{}] bytes",
            len(image_bytes),
        )
        return False
    await matcher.send(optional_message_at_user(at_user_id, MessageSegment.image(image_bytes)))
    if persist_draw:
        schedule_persist_generated_draw(image_bytes, persist_draw[0], persist_draw[1])
    return True
