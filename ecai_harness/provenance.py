# SPDX-License-Identifier: Apache-2.0
"""
provenance.py — where and on what a run was made.

A measurement belongs to the machine, the GPU backend, the runtime version and the model build it
was taken on (PLAN.md, ground rule 1). August's results were recorded without the model digest,
and on 27 Sept `qwen3.6:35b` was pulled again on the box: nobody can say today whether the two
are the same build. Every transcript and every eval artefact now carries this record.

`strict=True` is for anything that RECORDS evidence: it raises when the run cannot be identified.
"""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
import time
from typing import Any, Dict, Optional

FIELDS = ("recorded_at", "machine", "gpu_backend", "os", "runtime", "runtime_url", "runtime_version",
          "model", "digest", "family", "architecture", "parameter_size", "parameter_count",
          "expert_count", "expert_used_count", "quantization", "capabilities", "think",
          "harness_commit", "harness_dirty")


class ProvenanceError(Exception):
    """The run cannot be identified, so it must not be recorded as evidence."""


def gpu_backend() -> str:
    """`ECAI_GPU_BACKEND` if set; else what the machine's tools say; else 'unknown', never a guess."""
    env = os.environ.get("ECAI_GPU_BACKEND")
    if env:
        return env
    if shutil.which("nvidia-smi"):
        return "cuda"
    if shutil.which("rocm-smi") or shutil.which("amd-smi"):
        return "rocm"
    return "unknown"


def _git(*args: str) -> Optional[str]:
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        out = subprocess.run(["git", *args], cwd=here, capture_output=True, text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 else None
    except Exception:  # noqa: BLE001
        return None


def collect(client: Any, model: str, think: bool = False, strict: bool = False) -> Dict[str, Any]:
    d = client.describe(model) if hasattr(client, "describe") else {}
    status = _git("status", "--porcelain")
    prov: Dict[str, Any] = {
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "machine": os.environ.get("ECAI_MACHINE") or platform.node() or "unknown",
        "gpu_backend": gpu_backend(),
        "os": f"{platform.system()} {platform.release()}",
        "runtime": type(client).__name__,
        "runtime_url": getattr(client, "url", None),
        "runtime_version": client.version() if hasattr(client, "version") else None,
        "model": model,
        "digest": d.get("digest"),
        "family": d.get("family"),
        "architecture": d.get("architecture"),
        "parameter_size": d.get("parameter_size"),
        "parameter_count": d.get("parameter_count"),
        "expert_count": d.get("expert_count"),
        "expert_used_count": d.get("expert_used_count"),
        "quantization": d.get("quantization"),
        "capabilities": d.get("capabilities"),
        "think": bool(think),
        "harness_commit": _git("rev-parse", "--short", "HEAD"),
        "harness_dirty": bool(status) if status is not None else None,
    }
    if strict:
        missing = [k for k in ("digest", "runtime_version", "harness_commit") if not prov.get(k)]
        if missing:
            raise ProvenanceError(f"la corsa non è identificabile, mancano: {', '.join(missing)} "
                                  f"(modello {model!r} su {prov['runtime_url']})")
    return prov


def one_line(prov: Dict[str, Any]) -> str:
    dig = prov.get("digest") or "—"
    dig = (dig.split(":", 1)[0] + ":" + dig.split(":", 1)[1][:12]) if ":" in dig else dig[:12]
    return (f"[{prov.get('machine')} · {prov.get('gpu_backend')} · {prov.get('runtime')} "
            f"{prov.get('runtime_version') or '—'} · {prov.get('model')} @{dig} · "
            f"think {'on' if prov.get('think') else 'off'} · harness {prov.get('harness_commit') or '—'}"
            f"{'+' if prov.get('harness_dirty') else ''}]")


def same_build(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    """Two runs describe the same model build on the same runtime version."""
    return bool(a.get("digest")) and a.get("digest") == b.get("digest") \
        and a.get("runtime_version") == b.get("runtime_version")
