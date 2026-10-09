"""Read one still frame from the configured ESP32-CAM endpoint."""

from __future__ import annotations

from dataclasses import dataclass
from ipaddress import ip_address, ip_network
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


class CameraCaptureError(RuntimeError):
    """The camera is not configured, unreachable, or returned no frame."""


@dataclass(frozen=True)
class CameraFrame:
    data: bytes
    media_type: str | None
    source_url: str


JPEG_START = b"\xff\xd8"
JPEG_END = b"\xff\xd9"


class _RejectRedirects(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        # urllib follows redirects by default, even to a public host or a
        # different private service after the original URL passed validation.
        raise CameraCaptureError("ESP32-CAM перенаправила запрос на другой адрес.")


DEFAULT_NETWORKS = "192.168.0.0/16,10.0.0.0/8"
DEFAULT_PORTS = "80,81,443,8080"


def _validated_local_camera_url(
    value: str, *, allowed_networks: str = DEFAULT_NETWORKS, allowed_ports: str = DEFAULT_PORTS
) -> str:
    """Accept only a literal private camera IP inside the allowed networks and ports.

    The operator may supply the URL from the browser, but the API must not
    become a general server-side URL fetcher — in particular not one that
    reaches the infrastructure next to it (database, queue, object storage) or
    a cloud metadata address (audit S04).
    """

    url = value.strip()
    if not url:
        raise CameraCaptureError(
            "Введите адрес потока ESP32-CAM, например "
            "http://192.168.4.1:81/stream."
        )

    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise CameraCaptureError("Адрес ESP32-CAM должен быть полным HTTP(S) URL.")
    if parsed.username or parsed.password:
        raise CameraCaptureError("Логин и пароль нельзя встраивать в адрес ESP32-CAM.")

    try:
        address = ip_address(parsed.hostname)
    except ValueError as error:
        raise CameraCaptureError(
            "Используйте локальный IP камеры, например 192.168.4.1, а не имя сайта."
        ) from error
    if (
        address.version != 4
        or not (address.is_private or address.is_link_local)
        or address.is_loopback
        or address.is_multicast
        or address.is_unspecified
    ):
        raise CameraCaptureError("Адрес камеры должен быть локальным IPv4-адресом.")

    networks = [ip_network(item.strip(), strict=False) for item in allowed_networks.split(",") if item.strip()]
    if not any(address in network for network in networks):
        raise CameraCaptureError(
            "Адрес камеры вне разрешённых сетей ("
            + ", ".join(str(n) for n in networks)
            + "). Разрешённые сети задаёт администратор развёртывания."
        )
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    ports = {int(item) for item in allowed_ports.split(",") if item.strip()}
    if port not in ports:
        raise CameraCaptureError(
            f"Порт {port} не разрешён для камеры (разрешены: {', '.join(map(str, sorted(ports)))})."
        )

    return url


def _read_first_jpeg(response, *, max_bytes: int) -> bytes:
    """Extract one complete JPEG from an MJPEG response."""

    buffer = bytearray()
    scan_limit = max_bytes + 512 * 1024

    while len(buffer) < scan_limit:
        chunk = response.read(min(64 * 1024, scan_limit - len(buffer)))
        if not chunk:
            break
        buffer.extend(chunk)

        start = buffer.find(JPEG_START)
        if start < 0:
            if len(buffer) > 512 * 1024:
                raise CameraCaptureError("В потоке ESP32-CAM не найден JPEG-кадр.")
            continue

        end = buffer.find(JPEG_END, start + len(JPEG_START))
        if end >= 0:
            frame = bytes(buffer[start : end + len(JPEG_END)])
            if len(frame) > max_bytes:
                raise CameraCaptureError(
                    "JPEG-кадр ESP32-CAM превышает разрешённый размер."
                )
            return frame

        if len(buffer) - start > max_bytes:
            raise CameraCaptureError(
                "JPEG-кадр ESP32-CAM превышает разрешённый размер."
            )

    raise CameraCaptureError("Поток ESP32-CAM завершился без полного JPEG-кадра.")


def fetch_camera_frame(
    *,
    capture_url: str,
    timeout_seconds: float,
    max_bytes: int,
    allowed_networks: str = DEFAULT_NETWORKS,
    allowed_ports: str = DEFAULT_PORTS,
) -> CameraFrame:
    """Fetch a bounded image payload from one fixed, configured URL."""

    url = _validated_local_camera_url(
        capture_url, allowed_networks=allowed_networks, allowed_ports=allowed_ports
    )

    request = Request(
        url,
        headers={
            "Accept": "image/jpeg,image/png,image/tiff",
            "User-Agent": "HemoScan-ESP32-CAM/1.0",
        },
        method="GET",
    )
    try:
        with build_opener(_RejectRedirects()).open(
            request, timeout=timeout_seconds
        ) as response:
            content_type = response.headers.get_content_type()
            if content_type.startswith("image/"):
                payload = response.read(max_bytes + 1)
                media_type = content_type
            else:
                payload = _read_first_jpeg(response, max_bytes=max_bytes)
                media_type = "image/jpeg"
    except HTTPError as error:
        raise CameraCaptureError(
            f"ESP32-CAM ответила HTTP {error.code}. Проверьте capture URL."
        ) from error
    except (URLError, TimeoutError, OSError) as error:
        reason = getattr(error, "reason", error)
        raise CameraCaptureError(f"ESP32-CAM недоступна: {reason}") from error

    if len(payload) > max_bytes:
        raise CameraCaptureError(
            f"Кадр ESP32-CAM превышает разрешённый размер {max_bytes // (1024 * 1024)} МБ."
        )
    if not payload:
        raise CameraCaptureError("ESP32-CAM вернула пустой кадр.")

    return CameraFrame(
        data=payload,
        media_type=media_type,
        source_url=url,
    )
