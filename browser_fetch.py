"""Real-browser fetch transport for Forebet.

curl_cffi (TLS impersonation) normally passes Cloudflare, but under sustained
scraping Forebet starts challenging every automated client on the IP — curl and
headless browsers get "Just a moment...", while a *real* headed Chrome passes
automatically (it solves the managed challenge and gets a cf_clearance cookie).

This module provides a fallback that fetches pages through real Google Chrome
via undetected-chromedriver (stealth-patched chromedriver launched headed).
A persistent profile is reused so once Chrome has solved the challenge it stays
trusted across runs.

Only available on machines with a display (DISPLAY or WAYLAND_DISPLAY on
Linux); otherwise it reports unavailability and callers keep using the fast
client.
"""

import os
import sys
import shutil
import re
import time
import json
import atexit
import glob
import subprocess
import threading
import signal
import urllib.request
import zipfile
import io
import platform

# Gitignored so the profile/harvested cookies never enter the repo.
_PROFILE_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "data", "browser_profile"
)

_driver = None
# Guards the _driver lifecycle (launch / quit / read) only; it is held for the
# whole Chrome startup, so it must not be the same lock as _fetch_lock.
_driver_lock = threading.Lock()
# One WebDriver session is shared by every caller, and a WebDriver is NOT
# thread-safe: the scraper's --workers N prefetch threads all fall back here at
# once, and without this lock one thread's relaunch/quit killed the window
# another thread was navigating — "no such window: target window already
# closed" and "Connection refused" on the dead chromedriver's port, i.e. every
# browser-fallback fetch failing and its matches printing "[Skipped — no data]".
# Serialising the fallback costs nothing: the fast curl path stays concurrent,
# and the browser path is only reached when Cloudflare has blocked it.
_fetch_lock = threading.Lock()


def _display_backend() -> str:
    """The display server a headed Chrome should target: x11, wayland or ''.

    A Wayland session often has no XWayland, so ``DISPLAY`` is unset while
    Chrome runs natively. Treating that as "no display" disabled the browser
    fallback exactly when Cloudflare had to be solved, so a fresh clone on a
    Wayland-only machine was blocked while the same checkout under X11 worked.
    """
    if not sys.platform.startswith("linux"):
        return ""
    if os.environ.get("DISPLAY"):
        return "x11"
    if os.environ.get("WAYLAND_DISPLAY"):
        return "wayland"
    return ""


def _has_display() -> bool:
    """True when a headed Chrome can attach to the session's display."""
    if not sys.platform.startswith("linux"):
        return True
    return bool(_display_backend())


def is_available() -> bool:
    """True when we can realistically drive a real headed Chrome."""
    if os.environ.get("FOREBET_BROWSER_FALLBACK") == "0":
        return False
    if not _find_chrome_binary():
        return False
    return _has_display()


def _find_chrome_binary() -> str:
    """Locate the real Google Chrome binary, deterministically.

    ``undetected_chromedriver.find_chrome_executable()`` picks from a *set* of
    candidates, so it can return Chromium or Chrome at random depending on hash
    order — and then disagree with whichever browser ``uc.Chrome`` launches.
    We pin one binary (real Chrome first) and pass it to ``uc.Chrome`` so the
    chromedriver we fetch always matches the browser that actually starts.
    """
    for cand in (
        os.environ.get("CHROME_BINARY", ""),
        shutil.which("google-chrome-stable") or "",
        shutil.which("google-chrome") or "",
        "/opt/google/chrome/chrome",
        shutil.which("chromium") or "",
        shutil.which("chromium-browser") or "",
    ):
        if cand and os.path.exists(cand):
            return cand
    return ""


_CHROME_FOR_TESTING = (
    "https://googlechromelabs.github.io/chrome-for-testing/"
    "latest-versions-per-milestone-with-downloads.json"
)


def _major_version(text: str) -> int:
    """Pull the leading integer (major version) out of a version string."""
    m = re.search(r"(\d+)", text or "")
    return int(m.group(1)) if m else 0


def _chrome_major_version() -> int:
    """Major version of the installed Google Chrome."""
    binary = _find_chrome_binary()
    if not binary:
        return 0
    try:
        out = subprocess.check_output(
            [binary, "--version"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=15,
        )
        return _major_version(out)
    except Exception:
        return 0


def _chromedriver_major_version(path: str) -> int:
    try:
        out = subprocess.check_output(
            [path, "--version"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=15,
        )
        return _major_version(out)
    except Exception:
        return 0


def _download_chromedriver(major: int) -> str:
    """Download the chrome-for-testing chromedriver matching Chrome's major version.

    ChromeDriver's major version must match the browser's major version, so when
    the system chromedriver is for a different Chrome (e.g. driver 155 vs
    Chrome 157) we fetch a matching build from Google's official archive and
    keep a writable copy inside the browser profile dir.

    Returns the path to the extracted chromedriver binary, or "" on failure.
    """
    try:
        with urllib.request.urlopen(_CHROME_FOR_TESTING, timeout=30) as r:
            data = json.load(r)
    except Exception:
        return ""
    entry = data.get("milestones", {}).get(str(major))
    if not entry:
        return ""
    machine = platform.machine().lower()
    target = "linux-arm64" if machine in ("aarch64", "arm64") else "linux64"
    url = None
    for d in entry.get("downloads", {}).get("chromedriver", []):
        if d.get("platform") == target:
            url = d["url"]
            break
    if not url:
        return ""
    try:
        with urllib.request.urlopen(url, timeout=90) as r:
            blob = r.read()
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            for name in z.namelist():
                if os.path.basename(name) == "chromedriver":
                    os.makedirs(_PROFILE_DIR, exist_ok=True)
                    dst = os.path.join(_PROFILE_DIR, "chromedriver")
                    with open(dst, "wb") as f:
                        f.write(z.read(name))
                    os.chmod(dst, 0o755)
                    return dst
    except Exception:
        return ""
    return ""


def _ensure_chromedriver() -> str:
    """Return a writable, patchable chromedriver path for undetected_chromedriver.

    ucd 3.5.x patches the driver executable to evade bot detection, which
    fails if chromedriver lives in a root-owned directory — so we keep a
    writable copy inside the browser profile dir.

    The system chromedriver is only used when its major version matches the
    installed Chrome; a mismatch (ChromeDriver 155 vs Chrome 157) aborts every
    session, so in that case we download a matching build from the official
    chrome-for-testing archive instead (and reuse it on later launches).
    """
    chrome_major = _chrome_major_version()
    cached = os.path.join(_PROFILE_DIR, "chromedriver")

    # Reuse a previously downloaded driver when it still matches the browser.
    if chrome_major and os.path.exists(cached):
        if _chromedriver_major_version(cached) == chrome_major:
            return cached

    src = shutil.which("chromedriver") or os.environ.get("CHROMEDRIVER", "")
    if not src or not os.path.exists(src):
        # No system driver: fetch a matching one, else let ucd download it.
        if chrome_major:
            downloaded = _download_chromedriver(chrome_major)
            if downloaded:
                return downloaded
        return ""

    driver_major = _chromedriver_major_version(src)
    if chrome_major and driver_major and chrome_major != driver_major:
        downloaded = _download_chromedriver(chrome_major)
        if downloaded:
            return downloaded
        # Let undetected-chromedriver fetch its own matching driver.
        return ""

    if os.access(src, os.W_OK):
        return src
    if not os.path.exists(cached) or os.path.getmtime(cached) < os.path.getmtime(src):
        os.makedirs(_PROFILE_DIR, exist_ok=True)
        shutil.copy2(src, cached)
        os.chmod(cached, 0o755)
    return cached


class Result:
    __slots__ = ("status_code", "text", "ok")

    def __init__(self, status_code=0, text="", ok=False):
        self.status_code = status_code
        self.text = text
        self.ok = ok


def _ensure_loose_version():
    """Make ``distutils.version.LooseVersion`` importable on modern Pythons.

    undetected-chromedriver 3.5.x (unmaintained) imports
    ``distutils.version.LooseVersion`` in its patcher, but distutils was
    removed from the stdlib in Python 3.12. On 3.12+ the driver import dies
    with ``No module named 'distutils'`` and the browser fallback can never
    launch. A real distutils shim (e.g. from setuptools) is left untouched;
    otherwise a minimal ``distutils.version`` is registered with just
    ``LooseVersion``, the only symbol ucd uses.
    """
    try:
        from distutils.version import LooseVersion  # noqa: F401
        return
    except Exception:
        pass

    import types

    class LooseVersion:
        """Dotted-version comparison, matching the old distutils semantics."""

        _component_re = re.compile(r"(\d+ | [a-z]+ | \.)", re.VERBOSE)

        def __init__(self, vstring=None):
            self.vstring = vstring or ""
            self.version = [
                int(part) if part.isdigit() else part
                for part in self._component_re.split(self.vstring)
                if part and part != "."
            ]

        def _key(self):
            # Numbers sort before strings so mixed components compare instead
            # of raising TypeError (a 3.x LooseVersion pitfall).
            return [
                (0, p) if isinstance(p, int) else (1, p) for p in self.version
            ]

        def __str__(self):
            return self.vstring

        def __repr__(self):
            return "LooseVersion('%s')" % self.vstring

        def __eq__(self, other):
            if not isinstance(other, LooseVersion):
                other = LooseVersion(str(other))
            return self._key() == other._key()

        def __lt__(self, other):
            if not isinstance(other, LooseVersion):
                other = LooseVersion(str(other))
            return self._key() < other._key()

    version_mod = types.ModuleType("distutils.version")
    version_mod.LooseVersion = LooseVersion
    distutils_mod = types.ModuleType("distutils")
    distutils_mod.version = version_mod
    sys.modules.setdefault("distutils", distutils_mod)
    sys.modules.setdefault("distutils.version", version_mod)


def _kill_stale_profile_procs() -> None:
    """Reap Chrome/chromedriver processes still holding our profile.

    A run that dies before ``atexit`` (SIGKILL, a closed terminal, an
    interrupted ``pr``) leaves a headed Chrome and its chromedriver on
    ``data/browser_profile`` behind. The next launch then starts a second
    instance on the same profile, and chromedriver can end up attached to a
    window owned by the other instance — "no such window: target window
    already closed" on the first attempt *and* on the relaunch, so the
    documented "relaunch once and retry" never recovers.

    Only reached with ``_driver is None`` (no session of ours is live), so
    anything matching the profile path is a leftover, never a window we are
    using. The binary name is checked too: a shell or editor whose command
    line merely *mentions* the profile path must not be signalled. Linux-only:
    on other platforms the stale Singleton files are removed as before.
    """
    if not sys.platform.startswith("linux"):
        return

    def _gone(pid: int) -> bool:
        # A zombie still answers os.kill(pid, 0), so read the real state.
        try:
            with open(f"/proc/{pid}/stat") as f:
                return f.read().rsplit(")", 1)[-1].split()[0] == "Z"
        except OSError:
            return True

    def _is_browser(pid: int) -> bool:
        try:
            with open(f"/proc/{pid}/comm") as f:
                comm = f.read().strip()
        except OSError:
            return False
        return comm.startswith("chrome") or comm == "chromedriver"

    try:
        out = subprocess.run(["pgrep", "-f", _PROFILE_DIR],
                             capture_output=True, text=True, timeout=10)
        pids = [int(p) for p in out.stdout.split() if p.isdigit()]
    except Exception:
        return
    pids = [p for p in pids
            if p not in (os.getpid(), os.getppid())
            and not _gone(p) and _is_browser(p)]
    if not pids:
        return
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    deadline = time.time() + 3.0
    while time.time() < deadline:
        pids = [pid for pid in pids if not _gone(pid)]
        if not pids:
            return
        time.sleep(0.2)
    for pid in pids:  # still holding the profile: force it
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass


def _launch():
    """Launch (once) the persistent headed Chrome session."""
    global _driver
    with _driver_lock:
        if _driver is not None:
            return _driver

        _ensure_loose_version()
        import undetected_chromedriver as uc

        opts = uc.ChromeOptions()
        opts.add_argument("--no-first-run")
        opts.add_argument("--no-default-browser-check")
        # Target the session's real display server. Forcing x11 on a Wayland-only
        # session stops Chrome from starting at all.
        backend = _display_backend()
        if backend:
            opts.add_argument(f"--ozone-platform={backend}")
        opts.add_argument("--disable-gpu")
        opts.add_argument("--disable-dev-shm-usage")
        opts.add_argument("--start-maximized")

        os.makedirs(_PROFILE_DIR, exist_ok=True)
        _kill_stale_profile_procs()
        for stale in glob.glob(os.path.join(_PROFILE_DIR, "Singleton*")):
            try:
                os.remove(stale)
            except OSError:
                pass
        _driver = uc.Chrome(
            user_data_dir=_PROFILE_DIR,
            options=opts,
            driver_executable_path=_ensure_chromedriver() or None,
            browser_executable_path=_find_chrome_binary() or None,
            headless=False,
        )
        return _driver


def get_cookies() -> dict:
    """Return session cookies from the live Chrome driver, e.g. cf_clearance.

    The real browser passes Cloudflare's managed challenge and is granted a
    cf_clearance cookie; harvesting it lets the fast curl_cffi path reuse the
    same identity instead of re-solving the challenge per request.
    """
    with _driver_lock:
        driver = _driver
    if driver is None:
        return {}
    try:
        return {c["name"]: c["value"] for c in driver.get_cookies()}
    except Exception:
        return {}


def get_user_agent() -> str:
    """Return the real Chrome UA so curl_cffi presents the same identity."""
    with _driver_lock:
        driver = _driver
    if driver is None:
        return ""
    try:
        return str(driver.execute_script("return navigator.userAgent") or "")
    except Exception:
        return ""


def shutdown():
    """Quit the persistent Chrome session (call at process exit)."""
    global _driver
    with _driver_lock:
        driver, _driver = _driver, None
    if driver is not None:
        try:
            driver.quit()
        except Exception:
            pass


_CHALLENGE_MARKERS = ("just a moment", "verifying you are human")


def _is_challenge(src: str) -> bool:
    """True while the page is empty or still a Cloudflare interstitial."""
    low = (src or "").lower()
    return (not src) or any(m in low for m in _CHALLENGE_MARKERS)


# Chrome renders non-HTML documents (JSON, plain text) inside a bare viewer
# shell: <html><head></head><body>payload</body></html>.
_VIEWER_WRAPPER = re.compile(
    r"^<html><head></head><body>(.*)</body></html>\s*$", re.S)


def _page_text(driver) -> str:
    """The document's text, without Chrome's wrapper around non-HTML docs.

    Forebet's getrs.php AJAX endpoint returns JSON, which Chrome shows in a
    bare viewer shell - sometimes with an empty ``page_source``. Callers
    need the raw payload (``json.loads`` fails on the wrapper), and
    ``document.body.innerText`` has exactly that.
    """
    src = driver.page_source or ""
    m = _VIEWER_WRAPPER.match(src) if src else None
    if m and "<" not in m.group(1):
        try:
            text = driver.execute_script(
                "return document.body ? document.body.innerText : ''")
            if text:
                return text
        except Exception:
            pass
    if src:
        return src
    try:
        return driver.execute_script(
            "return document.body ? document.body.innerText : ''") or ""
    except Exception:
        return src


def _wait_for_content(driver, seconds: int = 15) -> str:
    """Poll until the Cloudflare interstitial gives way to real content."""
    deadline = time.time() + seconds
    src = _page_text(driver)
    while (time.time() < deadline) and _is_challenge(src):
        time.sleep(1.0)
        src = _page_text(driver)
    return src


def _warm_clearance(driver, url: str) -> None:
    """Visit the site root so Cloudflare can issue a cf_clearance cookie.

    A profile without clearance is challenged on deep links while the
    homepage passes and sets cf_clearance; measured on Forebet, a direct
    match fetch stayed on "Just a moment..." for the whole poll window,
    the homepage returned 200, and the same match URL then returned 200.
    Best-effort: any failure falls through to the normal handling.
    """
    if "cf_clearance" in get_cookies():
        return
    m = re.match(r"^(https?://[^/]+)", url or "")
    if not m:
        return
    try:
        driver.get(m.group(1) + "/")
        _wait_for_content(driver)
    except Exception:
        return


def fetch(url: str, timeout: int = 40, settle: float = 0.8) -> Result:
    """Fetch a URL through real Chrome. Returns Result or Result(ok=False).

    Cloudflare sometimes greets a fresh profile with a "Just a moment..." page
    that auto-solves in a real browser within a second or two; we poll briefly
    for the real content instead of assuming the first paint is final.

    If Chrome's session dies mid-navigation (seen sporadically on Wayland/X11
    builds), we relaunch once and retry before giving up.

    The whole attempt loop runs under ``_fetch_lock``: concurrent callers (the
    prefetch workers) must not drive the one shared session at the same time.
    """
    if not is_available():
        return Result(ok=False)
    with _fetch_lock:
        return _fetch_locked(url, timeout, settle)


def _fetch_locked(url: str, timeout: int, settle: float) -> Result:
    """Attempt loop for :func:`fetch`; the caller already holds ``_fetch_lock``."""
    for attempt in range(2):  # allow one relaunch
        try:
            driver = _launch()
            driver.set_page_load_timeout(timeout)
            driver.get(url)
            src = _wait_for_content(driver)
            if _is_challenge(src):
                # No clearance yet: the homepage can earn it, the deep link
                # cannot. Then retry the target once.
                _warm_clearance(driver, url)
                if "cf_clearance" in get_cookies():
                    driver.get(url)
                    src = _wait_for_content(driver)
            time.sleep(settle)
            src = _page_text(driver)
            if _is_challenge(src):
                return Result(status_code=403, text=src, ok=False)
            return Result(status_code=200, text=src, ok=bool(src))
        except Exception as e:
            print(f"[browser_fetch] attempt {attempt + 1} failed for {url}: {e}",
                  file=sys.stderr)
            shutdown()  # drop dead session so the next attempt relaunches fresh
    return Result(ok=False)


atexit.register(shutdown)