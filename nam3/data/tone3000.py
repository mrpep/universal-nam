"""TONE3000 API v1 client and resumable .nam capture downloader.

Supports:
- OAuth 2.0 Device Authorization Grant (RFC 8628) — ideal for Google Colab / headless runs.
- Direct Bearer access token (via env var TONE3000_ACCESS_TOKEN or --access-token).
- Automatic token caching and refresh.
- Respectful rate-limiting and exponential backoff on HTTP 429 / 5xx.
- Resumable downloads with a JSONL manifest preserving Tone3000 metadata (gear type,
  architecture, calibration, tags, creator, etc.).
- Optional zero-auth download of public GitHub community .nam packs for quick testing.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.parse
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import requests

API_BASE = "https://www.tone3000.com/api/v1"
DEVICE_GRANT_TYPE = "urn:ietf:params:oauth:grant-type:device_code"


def _sanitize_filename(name: str, max_len: int = 80) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip()).strip("._-")
    return (cleaned or "model")[:max_len]


@dataclass
class TokenBundle:
    access_token: str
    refresh_token: str | None = None
    expires_at: float | None = None
    token_type: str = "Bearer"
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def is_expired(self) -> bool:
        if self.expires_at is None:
            return False
        # Refresh 60s early to avoid mid-request expiry
        return time.time() >= (self.expires_at - 60.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "access_token": self.access_token,
            "refresh_token": self.refresh_token,
            "expires_at": self.expires_at,
            "token_type": self.token_type,
        }

    @classmethod
    def from_oauth_response(cls, payload: dict[str, Any]) -> "TokenBundle":
        expires_in = payload.get("expires_in")
        expires_at = time.time() + float(expires_in) if expires_in is not None else None
        return cls(
            access_token=payload["access_token"],
            refresh_token=payload.get("refresh_token"),
            expires_at=expires_at,
            token_type=payload.get("token_type", "Bearer"),
            raw=payload,
        )

    @classmethod
    def from_file(cls, path: Path) -> "TokenBundle":
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            access_token=data["access_token"],
            refresh_token=data.get("refresh_token"),
            expires_at=data.get("expires_at"),
            token_type=data.get("token_type", "Bearer"),
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


class Tone3000Client:
    """Thin, resilient Python client for the TONE3000 API v1."""

    def __init__(
        self,
        access_token: str | None = None,
        client_id: str | None = None,
        token_cache_path: Path | None = None,
        min_request_interval: float = 0.75,
        timeout: float = 30.0,
        api_base: str = API_BASE,
    ) -> None:
        self.api_base = api_base.rstrip("/")
        self.client_id = client_id or os.environ.get("TONE3000_CLIENT_ID")
        self.token_cache_path = token_cache_path
        self.min_request_interval = min_request_interval
        self.timeout = timeout
        self._last_request_ts = 0.0
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "nam3-research-downloader/0.1"})

        self.token: TokenBundle | None = None
        secret_key = access_token or os.environ.get("TONE3000_SECRET_KEY") or os.environ.get("TONE3000_ACCESS_TOKEN")
        if secret_key:
            self.token = TokenBundle(access_token=secret_key)
        elif token_cache_path and token_cache_path.exists():
            self.token = TokenBundle.from_file(token_cache_path)

    # ------------------------------------------------------------------
    # Authentication (OAuth 2.0 Device Flow + Refresh)
    # ------------------------------------------------------------------
    def authenticate_device_flow(
        self,
        client_id: str | None = None,
        scope: str = "read",
    ) -> TokenBundle:
        """Run RFC 8628 OAuth 2.0 Device Authorization Grant interactively."""
        cid = client_id or self.client_id
        if not cid:
            raise ValueError(
                "TONE3000 publishable client_id is required for Device Flow. "
                "Set TONE3000_CLIENT_ID or pass client_id=..."
            )
        self.client_id = cid

        resp = self.session.post(
            f"{self.api_base}/oauth/device_authorization",
            data={"client_id": cid, "scope": scope},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        auth_data = resp.json()

        verification_uri = auth_data.get(
            "verification_uri_complete",
            auth_data.get("verification_uri", "https://www.tone3000.com/activate"),
        )
        user_code = auth_data.get("user_code", "")
        device_code = auth_data["device_code"]
        interval = float(auth_data.get("interval", 5))
        expires_in = float(auth_data.get("expires_in", 600))

        print("\n=== TONE3000 Device Authorization ===")
        print(f"1. Open: {verification_uri}")
        if user_code:
            print(f"2. Enter code: {user_code}")
        print("Waiting for authorization...\n", flush=True)

        deadline = time.time() + expires_in
        while time.time() < deadline:
            time.sleep(interval)
            token_resp = self.session.post(
                f"{self.api_base}/oauth/token",
                data={
                    "grant_type": DEVICE_GRANT_TYPE,
                    "device_code": device_code,
                    "client_id": cid,
                },
                timeout=self.timeout,
            )
            if token_resp.status_code == 200:
                self.token = TokenBundle.from_oauth_response(token_resp.json())
                if self.token_cache_path:
                    self.token.save(self.token_cache_path)
                print("Authenticated with TONE3000!", flush=True)
                return self.token

            try:
                err = token_resp.json().get("error", "")
            except Exception:
                err = token_resp.text

            if err == "authorization_pending":
                continue
            if err == "slow_down":
                interval += 5.0
                continue
            if err in ("expired_token", "access_denied"):
                raise RuntimeError(f"TONE3000 device authorization failed: {err}")
            token_resp.raise_for_status()

        raise TimeoutError("TONE3000 device authorization timed out.")

    def refresh_access_token(self) -> TokenBundle:
        if not self.token or not self.token.refresh_token:
            raise RuntimeError("No refresh_token available; please re-authenticate.")
        if not self.client_id:
            raise RuntimeError("client_id is required to refresh the access token.")

        resp = self.session.post(
            f"{self.api_base}/oauth/token",
            data={
                "grant_type": "refresh_token",
                "refresh_token": self.token.refresh_token,
                "client_id": self.client_id,
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        new_bundle = TokenBundle.from_oauth_response(resp.json())
        if not new_bundle.refresh_token:
            new_bundle.refresh_token = self.token.refresh_token
        self.token = new_bundle
        if self.token_cache_path:
            self.token.save(self.token_cache_path)
        return self.token

    def _ensure_auth_headers(self) -> dict[str, str]:
        if self.token is None:
            raise RuntimeError(
                "Not authenticated. Pass access_token, set TONE3000_ACCESS_TOKEN, "
                "or call authenticate_device_flow()."
            )
        if self.token.is_expired and self.token.refresh_token and self.client_id:
            self.refresh_access_token()
        return {"Authorization": f"{self.token.token_type} {self.token.access_token}"}

    # ------------------------------------------------------------------
    # Low-level HTTP with rate-limiting & retry
    # ------------------------------------------------------------------
    def _request(
        self,
        method: str,
        url: str,
        params: dict[str, Any] | None = None,
        stream: bool = False,
        max_retries: int = 5,
    ) -> requests.Response:
        full_url = url if url.startswith("http") else f"{self.api_base}/{url.lstrip('/')}"

        for attempt in range(max_retries):
            elapsed = time.time() - self._last_request_ts
            if elapsed < self.min_request_interval:
                time.sleep(self.min_request_interval - elapsed)

            headers = self._ensure_auth_headers()
            self._last_request_ts = time.time()
            resp = self.session.request(
                method=method,
                url=full_url,
                params=params,
                headers=headers,
                stream=stream,
                timeout=self.timeout,
            )

            if resp.status_code == 401 and self.token and self.token.refresh_token and self.client_id:
                self.refresh_access_token()
                continue

            if resp.status_code in (429, 500, 502, 503, 504):
                retry_after = resp.headers.get("Retry-After")
                wait = float(retry_after) if retry_after and retry_after.isdigit() else (2.0 ** attempt) * 2.0
                print(
                    f"[HTTP {resp.status_code}] Rate-limited/transient error on {full_url}. "
                    f"Sleeping {wait:.1f}s (attempt {attempt + 1}/{max_retries})...",
                    flush=True,
                )
                time.sleep(wait)
                continue

            resp.raise_for_status()
            return resp

        raise RuntimeError(f"Failed request after {max_retries} retries: {full_url}")

    # ------------------------------------------------------------------
    # Catalog & Download Endpoints
    # ------------------------------------------------------------------
    def search_tones(
        self,
        *,
        query: str = "",
        page: int = 1,
        page_size: int = 25,
        sort: str | None = None,
        gears: str | None = None,
        tags: str | None = None,
        makes: str | None = None,
        creators: str | None = None,
        fmt: str = "nam",
        architecture: int | None = 2,
        calibrated: bool | None = None,
        verified: bool | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "page": page,
            "page_size": min(page_size, 25),
            "format": fmt,
        }
        if query:
            params["query"] = query
        if sort:
            params["sort"] = sort
        if gears:
            params["gears"] = gears
        if tags:
            params["tags"] = tags
        if makes:
            params["makes"] = makes
        if creators:
            params["creators"] = creators
        if architecture is not None:
            params["architecture"] = architecture
        if calibrated is not None:
            params["calibrated"] = str(calibrated).lower()
        if verified is not None:
            params["verified"] = str(verified).lower()

        return self._request("GET", "/tones/search", params=params).json()

    def list_models_for_tone(self, tone_id: int | str, architecture: int | None = None) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"tone_id": tone_id}
        if architecture is not None:
            params["architecture"] = architecture
        payload = self._request("GET", "/models", params=params).json()
        return _extract_items(payload)

    def download_model_bytes(
        self,
        model_id: int | str,
        model_url: str | None = None,
        architecture: int | None = None,
    ) -> tuple[bytes, str | None]:
        url = model_url or f"/models/{model_id}/download"
        params = {"architecture": architecture} if (architecture is not None and not model_url) else None
        resp = self._request("GET", url, params=params, stream=True)
        filename = _parse_content_disposition(resp.headers.get("Content-Disposition"))
        content = resp.content
        return content, filename


def _extract_items(payload: Any) -> list[dict[str, Any]]:
    """Tolerate slight schema variations (data / tones / models / results / list)."""
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("data", "tones", "models", "results", "items"):
            val = payload.get(key)
            if isinstance(val, list):
                return val
    return []


def _extract_pagination(payload: Any) -> tuple[int | None, int | None]:
    if not isinstance(payload, dict):
        return None, None
    pag = payload.get("pagination") or payload.get("meta") or payload
    if not isinstance(pag, dict):
        return None, None
    total_pages = pag.get("total_pages") or pag.get("totalPages")
    total_items = pag.get("total_items") or pag.get("totalItems") or pag.get("total")
    return (
        int(total_pages) if total_pages is not None else None,
        int(total_items) if total_items is not None else None,
    )


def _parse_content_disposition(header: str | None) -> str | None:
    if not header:
        return None
    match = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";]+)"?', header, flags=re.IGNORECASE)
    if match:
        return urllib.parse.unquote(match.group(1).strip())
    return None


def load_existing_manifest(manifest_path: Path) -> tuple[set[str], set[str]]:
    """Return sets of already-downloaded model IDs and content hashes from manifest.jsonl."""
    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()
    if not manifest_path.exists():
        return seen_ids, seen_hashes
    with manifest_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if rec.get("model_id") is not None:
                    seen_ids.add(str(rec["model_id"]))
                if rec.get("content_hash"):
                    seen_hashes.add(str(rec["content_hash"]))
            except json.JSONDecodeError:
                continue
    return seen_ids, seen_hashes


def _flatten_named_list(items: Any) -> list[str]:
    if not isinstance(items, list):
        return []
    out: list[str] = []
    for item in items:
        if isinstance(item, dict) and item.get("name"):
            out.append(str(item["name"]))
        elif isinstance(item, str):
            out.append(item)
    return out


def download_from_tone3000(
    client: Tone3000Client,
    output_dir: Path,
    *,
    gears: list[str] | None = None,
    architecture: int | None = 2,
    calibrated: bool | None = None,
    verified: bool | None = None,
    sort: str = "trending",
    query: str = "",
    max_models: int = 200,
    max_models_per_tone: int | None = None,
    max_pages_per_gear: int = 20,
    page_size: int = 25,
) -> dict[str, int]:
    """Download .nam captures from TONE3000 into output_dir with resume & dedup support."""
    output_dir = Path(output_dir)
    models_dir = output_dir / "nam_files"
    models_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.jsonl"

    downloaded_ids, seen_hashes = load_existing_manifest(manifest_path)
    gear_list: list[str | None] = list(gears) if gears else [None]

    stats = {
        "downloaded": 0,
        "skipped_existing": 0,
        "skipped_duplicate_hash": 0,
        "failed": 0,
        "tones_seen": 0,
    }

    with manifest_path.open("a", encoding="utf-8") as manifest_fh:
        for gear in gear_list:
            if stats["downloaded"] >= max_models:
                break
            gear_label = gear or "all"
            print(
                f"\n--- Searching gear={gear_label}, arch={architecture}, sort={sort}, calibrated={calibrated} ---",
                flush=True,
            )

            for page in range(1, max_pages_per_gear + 1):
                if stats["downloaded"] >= max_models:
                    break

                payload = client.search_tones(
                    query=query,
                    page=page,
                    page_size=page_size,
                    sort=sort,
                    gears=gear,
                    fmt="nam",
                    architecture=architecture,
                    calibrated=calibrated,
                    verified=verified,
                )
                tones = _extract_items(payload)
                total_pages, _ = _extract_pagination(payload)
                if not tones:
                    break

                for tone in tones:
                    if stats["downloaded"] >= max_models:
                        break
                    stats["tones_seen"] += 1
                    tone_id = tone.get("id")
                    tone_title = tone.get("title") or tone.get("name") or f"tone_{tone_id}"
                    tone_gear = tone.get("gear") or gear_label

                    # Skip tones with 0 matching models when count is reported
                    if architecture == 2 and tone.get("a2_models_count") == 0:
                        continue
                    if architecture == 1 and tone.get("a1_models_count") == 0:
                        continue

                    models = tone.get("models")
                    if not isinstance(models, list) or not models:
                        try:
                            models = client.list_models_for_tone(tone_id, architecture=architecture)
                        except Exception as exc:
                            print(f"  [warn] Failed listing models for tone {tone_id}: {exc}", flush=True)
                            stats["failed"] += 1
                            continue

                    tone_downloaded = 0
                    for model in models:
                        if stats["downloaded"] >= max_models:
                            break
                        if max_models_per_tone is not None and tone_downloaded >= max_models_per_tone:
                            break
                        model_id = model.get("id")
                        if model_id is None:
                            continue
                        if str(model_id) in downloaded_ids:
                            stats["skipped_existing"] += 1
                            continue

                        content_hash = model.get("content_hash")
                        if content_hash and str(content_hash) in seen_hashes:
                            stats["skipped_duplicate_hash"] += 1
                            continue

                        model_fmt = (model.get("format") or tone.get("format") or "nam").lower()
                        model_url = model.get("model_url") or model.get("url")
                        if model_fmt != "nam":
                            continue
                        if isinstance(model_url, str) and model_url.lower().endswith(".wav"):
                            continue

                        try:
                            data, remote_name = client.download_model_bytes(
                                model_id=model_id,
                                model_url=model_url,
                                architecture=architecture,
                            )
                        except Exception as exc:
                            print(f"  [warn] Failed downloading model {model_id}: {exc}", flush=True)
                            stats["failed"] += 1
                            continue

                        # Verify it parses as JSON (.nam files are JSON)
                        try:
                            json.loads(data.decode("utf-8"))
                        except Exception:
                            print(f"  [warn] Model {model_id} is not valid JSON (.nam); skipping.", flush=True)
                            stats["failed"] += 1
                            continue

                        sub_dir = models_dir / _sanitize_filename(str(tone_gear))
                        sub_dir.mkdir(parents=True, exist_ok=True)
                        base_name = _sanitize_filename(
                            model.get("name") or remote_name or tone_title
                        )
                        if not base_name.endswith(".nam"):
                            base_name = f"{base_name}.nam"
                        out_path = sub_dir / f"{tone_id}_{model_id}_{base_name}"
                        out_path.write_bytes(data)

                        user_obj = tone.get("user") if isinstance(tone.get("user"), dict) else {}
                        creator_obj = tone.get("creator") if isinstance(tone.get("creator"), dict) else {}
                        creator_name = (
                            user_obj.get("username")
                            or user_obj.get("display_name")
                            or creator_obj.get("name")
                            or (tone.get("creator") if isinstance(tone.get("creator"), str) else None)
                        )

                        record = {
                            "source": "tone3000",
                            "tone_id": tone_id,
                            "model_id": model_id,
                            "tone_title": tone_title,
                            "tone_description": tone.get("description"),
                            "model_name": model.get("name"),
                            "model_metadata": model.get("metadata"),
                            "gear": tone_gear,
                            "architecture_requested": architecture,
                            "architecture_reported": (
                                model.get("architecture_version")
                                or model.get("architecture")
                                or tone.get("architecture")
                            ),
                            "model_size_label": model.get("size"),
                            "content_hash": content_hash,
                            "verified": user_obj.get("is_verified", tone.get("verified")),
                            "calibrated": tone.get("calibrated"),
                            "downloads_count": tone.get("downloads_count"),
                            "favorites_count": tone.get("favorites_count"),
                            "tags": _flatten_named_list(tone.get("tags")),
                            "makes": _flatten_named_list(tone.get("makes")),
                            "creator": creator_name,
                            "tone_url": tone.get("url"),
                            "rel_path": str(out_path.relative_to(output_dir)),
                            "file_size_bytes": len(data),
                        }
                        manifest_fh.write(json.dumps(record) + "\n")
                        manifest_fh.flush()

                        downloaded_ids.add(str(model_id))
                        if content_hash:
                            seen_hashes.add(str(content_hash))
                        stats["downloaded"] += 1
                        tone_downloaded += 1
                        if stats["downloaded"] % 10 == 0 or stats["downloaded"] == 1:
                            print(
                                f"  Downloaded {stats['downloaded']}/{max_models}: {out_path.name}",
                                flush=True,
                            )

                if total_pages is not None and page >= total_pages:
                    break

    return stats


def download_github_pack(
    output_dir: Path,
    repo: str = "pelennor2170/NAM_models",
    branch: str = "main",
    max_files: int | None = None,
) -> dict[str, int]:
    """Download .nam files from a public GitHub repo zipball (zero-auth starter pack)."""
    output_dir = Path(output_dir)
    models_dir = output_dir / "nam_files" / f"github_{_sanitize_filename(repo)}"
    models_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.jsonl"

    zip_url = f"https://github.com/{repo}/archive/refs/heads/{branch}.zip"
    print(f"Downloading GitHub archive: {zip_url}", flush=True)
    resp = requests.get(zip_url, timeout=120)
    resp.raise_for_status()

    tmp_zip = output_dir / f"_tmp_{_sanitize_filename(repo)}.zip"
    tmp_zip.write_bytes(resp.content)

    stats = {"downloaded": 0, "skipped_existing": 0, "failed": 0}
    try:
        with zipfile.ZipFile(tmp_zip, "r") as zf, manifest_path.open("a", encoding="utf-8") as manifest_fh:
            nam_members = [m for m in zf.infolist() if not m.is_dir() and m.filename.lower().endswith(".nam")]
            if max_files is not None:
                nam_members = nam_members[:max_files]

            for idx, member in enumerate(nam_members):
                # Strip top-level repo folder
                parts = Path(member.filename).parts[1:]
                rel_inner = Path(*parts) if parts else Path(member.filename)
                out_path = models_dir / rel_inner
                out_path.parent.mkdir(parents=True, exist_ok=True)

                if out_path.exists():
                    stats["skipped_existing"] += 1
                    continue

                data = zf.read(member)
                try:
                    json.loads(data.decode("utf-8"))
                except Exception:
                    stats["failed"] += 1
                    continue

                out_path.write_bytes(data)
                record = {
                    "source": f"github:{repo}",
                    "model_id": f"gh:{repo}:{rel_inner.as_posix()}",
                    "tone_title": rel_inner.stem,
                    "gear": rel_inner.parts[0] if len(rel_inner.parts) > 1 else "unknown",
                    "rel_path": str(out_path.relative_to(output_dir)),
                    "file_size_bytes": len(data),
                }
                manifest_fh.write(json.dumps(record) + "\n")
                stats["downloaded"] += 1
    finally:
        if tmp_zip.exists():
            tmp_zip.unlink()

    print(f"GitHub pack done: {stats}", flush=True)
    return stats


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download .nam captures from TONE3000 or GitHub.")
    sub = parser.add_subparsers(dest="command", required=True)

    t3k = sub.add_parser("tone3000", help="Download from TONE3000 API v1")
    t3k.add_argument("--output-dir", type=Path, required=True)
    t3k.add_argument("--client-id", type=str, default=None, help="TONE3000 publishable key (t3k_pub_...) for Device Flow")
    t3k.add_argument(
        "--secret-key",
        "--access-token",
        dest="access_token",
        type=str,
        default=None,
        help="TONE3000 secret key (t3k_cs_...) or OAuth Bearer access token",
    )
    t3k.add_argument("--token-cache", type=Path, default=None, help="Path to cache OAuth tokens")
    t3k.add_argument("--gears", nargs="*", default=["amp", "amp-cab"], help="Gear types to query (amp, amp-cab, pedal, ...)")
    t3k.add_argument("--architecture", type=int, default=2, help="NAM architecture (1=A1, 2=A2)")
    t3k.add_argument("--calibrated-only", action="store_true")
    t3k.add_argument("--verified-only", action="store_true")
    t3k.add_argument("--sort", type=str, default="trending")
    t3k.add_argument("--query", type=str, default="")
    t3k.add_argument("--max-models", type=int, default=200)
    t3k.add_argument("--max-models-per-tone", type=int, default=None, help="Cap models downloaded per tone for diversity")
    t3k.add_argument("--max-pages", type=int, default=20)
    t3k.add_argument("--delay", type=float, default=0.75, help="Min seconds between requests")

    gh = sub.add_parser("github", help="Download a zero-auth GitHub .nam starter pack")
    gh.add_argument("--output-dir", type=Path, required=True)
    gh.add_argument("--repo", type=str, default="pelennor2170/NAM_models")
    gh.add_argument("--branch", type=str, default="main")
    gh.add_argument("--max-files", type=int, default=None)

    return parser


def main(argv: Iterable[str] | None = None) -> None:
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "github":
        download_github_pack(
            output_dir=args.output_dir,
            repo=args.repo,
            branch=args.branch,
            max_files=args.max_files,
        )
        return

    token_cache = args.token_cache or (args.output_dir / ".tone3000_token.json")
    client = Tone3000Client(
        access_token=args.access_token,
        client_id=args.client_id,
        token_cache_path=token_cache,
        min_request_interval=args.delay,
    )
    if client.token is None:
        client.authenticate_device_flow()

    stats = download_from_tone3000(
        client=client,
        output_dir=args.output_dir,
        gears=args.gears,
        architecture=args.architecture,
        calibrated=True if args.calibrated_only else None,
        verified=True if args.verified_only else None,
        sort=args.sort,
        query=args.query,
        max_models=args.max_models,
        max_models_per_tone=args.max_models_per_tone,
        max_pages_per_gear=args.max_pages,
    )
    print(f"\nDone! Summary: {stats}")


if __name__ == "__main__":
    main()
