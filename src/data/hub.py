"""Small helpers for reading public Hugging Face datasets without downloading whole files.

Each file costs one request to huggingface.co (which limits request counts); the bytes then
come from its CDN in ranges, so the label columns can be read without the audio.
"""

from __future__ import annotations

import io
import json
import os
import time
import urllib.error
import urllib.request

HUB = "https://huggingface.co"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def _hub_request(url: str, method: str = "GET") -> urllib.request.Request:
    token = os.environ.get("HF_TOKEN")
    return urllib.request.Request(url, method=method, headers={"Authorization": f"Bearer {token}"} if token else {})


def list_files(repo: str, revision: str, suffix: str = "") -> list[str]:
    with urllib.request.urlopen(_hub_request(f"{HUB}/api/datasets/{repo}/revision/{revision}"), timeout=60) as r:
        return sorted(f["rfilename"] for f in json.load(r)["siblings"] if f["rfilename"].endswith(suffix))


def resolve(repo: str, revision: str, name: str, tries: int = 6) -> tuple[str, int]:
    """CDN address and size of one file. Waits when the Hub asks us to slow down."""
    opener = urllib.request.build_opener(_NoRedirect)
    url = f"{HUB}/datasets/{repo}/resolve/{revision}/{name}"
    for attempt in range(tries):
        try:
            with opener.open(_hub_request(url, "HEAD"), timeout=60) as r:
                return url, int(r.headers["Content-Length"])   # small files are served directly
        except urllib.error.HTTPError as e:
            if e.code in (301, 302, 303, 307, 308):
                return e.headers["Location"], int(e.headers["X-Linked-Size"])
            if e.code != 429 and e.code < 500:
                raise
            time.sleep(int(e.headers.get("Retry-After") or 10 * (attempt + 1)))
    raise RuntimeError(f"{HUB} kept refusing {repo}/{name}; try again later or set HF_TOKEN.")


class RemoteFile(io.RawIOBase):
    """A read-only, seekable view of a file on the CDN."""

    def __init__(self, url: str, size: int):
        self.url, self.size, self.pos = url, size, 0

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def readinto(self, buffer):
        n = min(len(buffer), self.size - self.pos)
        if n <= 0:
            return 0
        for attempt in range(5):
            try:
                request = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"})
                with urllib.request.urlopen(request, timeout=120) as r:
                    data = r.read()
                if len(data) == n:
                    break
            except (urllib.error.URLError, OSError) as e:
                if isinstance(e, urllib.error.HTTPError) and e.code in (401, 403):
                    raise   # the signed address has expired; the caller resolves it again
            time.sleep(2 ** attempt)
        else:
            raise OSError(f"Could not read {n} bytes at {self.pos} after 5 tries.")
        buffer[:n] = data
        self.pos += n
        return n
