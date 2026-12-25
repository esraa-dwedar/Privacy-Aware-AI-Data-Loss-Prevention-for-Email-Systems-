"""Off-the-shelf secret scanners as baselines. Both only ever report CREDENTIAL."""
from __future__ import annotations
import json, os, shutil, subprocess, tempfile
from detectors import Detection


def _spans(text, secret, source, rule):
    i = text.find(secret) if secret else -1
    start, end = (i, i + len(secret)) if i >= 0 else (0, 0)    # (0, 0) = email-level only
    return Detection(start, end, "CREDENTIAL", 1.0, source, rule)


def _write_temp(text):
    f = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8")
    f.write(text); f.close()
    return f.name


class DetectSecretsDetector:
    """Yelp detect-secrets with its default plugins and filters, scanning the email as a text file."""
    name = "detect_secrets"

    def detect(self, text):
        from detect_secrets import SecretsCollection
        from detect_secrets.settings import default_settings
        path = _write_temp(text)
        try:
            found = SecretsCollection()
            with default_settings():
                found.scan_file(path)
            return [_spans(text, s.secret_value, self.name, s.type) for _, s in found]
        finally:
            os.unlink(path)


class TruffleHogDetector:
    """TruffleHog v3 CLI, offline (--no-verification). Needs the `trufflehog` binary on PATH
    or in the TRUFFLEHOG environment variable."""
    name = "trufflehog"

    def __init__(self, binary=None):
        self.binary = binary or os.environ.get("TRUFFLEHOG") or shutil.which("trufflehog")
        if not self.binary:
            raise RuntimeError("trufflehog binary not found: install TruffleHog v3 or set TRUFFLEHOG")

    def detect(self, text):
        path = _write_temp(text)
        try:
            run = subprocess.run([self.binary, "filesystem", path, "--json", "--no-verification", "--no-update"],
                                 capture_output=True, text=True, check=True, timeout=60)
        finally:
            os.unlink(path)
        rows = [json.loads(l) for l in run.stdout.splitlines() if l.startswith("{")]
        return [_spans(text, r.get("Raw", ""), self.name, r.get("DetectorName", ""))
                for r in rows if "DetectorName" in r]
