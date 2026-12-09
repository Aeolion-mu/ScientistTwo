"""Lightweight OS sandbox execution & protected-evaluation runner.

Inspired by Metis (execution-options.md):
  - On macOS, provides an opt-in native `/usr/bin/sandbox-exec` (Seatbelt) wrapper
    that restricts writes strictly to the candidate workspace and a private temp dir,
    blocks network access by default, denies reads to sensitive credential paths &
    shell startup files, runs `/bin/zsh -f -c` (no login/RC re-sourcing!), strips
    secret env vars, and preserves native Apple Silicon Metal/MPS GPU access.
  - Provides `run_protected_evaluation(...)` which clones the candidate directory
    into a fresh isolated temp copy, restores SHA-256-verified pristine baseline
    evaluation files, and executes the evaluation command safely.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any

from scientist_two.tools.integrity import restore_protected_files
from scientist_two.tools.workspace import CommandResult, IGNORE_PATTERNS


def detect_sandbox_support() -> dict[str, Any]:
    """Detect available local OS sandbox primitives."""
    has_macos_seatbelt = sys.platform == "darwin" and Path("/usr/bin/sandbox-exec").exists()
    bwrap_path = shutil.which("bwrap")
    return {
        "platform": sys.platform,
        "macos_sandbox_exec": has_macos_seatbelt,
        "linux_bwrap": bool(bwrap_path),
        "recommended_mode": "macos_sandbox" if has_macos_seatbelt else "none",
    }


def _sb_escape(p: Path) -> str:
    return str(p.resolve()).replace("\\", "\\\\").replace('"', '\\"')


def _sanitized_env(work_tmp: Path | None = None) -> dict[str, str]:
    """Return a copy of os.environ with common credentials stripped and user-site disabled."""
    env = dict(os.environ)
    env["PYTHONNOUSERSITE"] = "1"
    if work_tmp is not None:
        env["TMPDIR"] = str(work_tmp)
        env["HOME"] = str(work_tmp)
    for secret_key in list(env.keys()):
        upper = secret_key.upper()
        if any(tok in upper for tok in ("API_KEY", "SECRET", "TOKEN", "PASSWORD", "CREDENTIAL", "PRIVATE_KEY")):
            env.pop(secret_key, None)
    return env


def build_macos_seatbelt_profile(
    workspace_dir: Path,
    temp_dir: Path,
    readonly_paths: list[Path] | None = None,
    allow_network: bool = False,
) -> str:
    """Generate a conservative macOS Seatbelt profile restricting writes to workspace + temp_dir.

    Under Seatbelt last-match-wins semantics, explicit deny rules for sensitive host
    credentials and shell RC files are placed AFTER general/read-only allow rules.
    """
    ws = _sb_escape(workspace_dir)
    tmp = _sb_escape(temp_dir)
    home_dir = Path.home().resolve()

    sensitive_dirs = [
        home_dir / ".ssh",
        home_dir / ".aws",
        home_dir / ".gnupg",
        home_dir / ".config",
        home_dir / ".gemini",
        home_dir / ".claude",
        home_dir / ".kube",
        home_dir / ".docker",
    ]
    sensitive_files = [
        home_dir / ".netrc",
        home_dir / ".env",
        home_dir / ".zshrc",
        home_dir / ".zprofile",
        home_dir / ".zshenv",
        home_dir / ".bashrc",
        home_dir / ".bash_profile",
    ]

    ro_allows = ""
    if readonly_paths:
        ro_allows = "\n".join(
            f'(allow file-read* (subpath "{_sb_escape(p)}"))' for p in readonly_paths if p.exists()
        )

    deny_rules: list[str] = []
    for d in sensitive_dirs:
        if d.exists():
            deny_rules.append(f'(deny file-read* (subpath "{_sb_escape(d)}"))')
    for f in sensitive_files:
        if f.exists():
            deny_rules.append(f'(deny file-read* (literal "{_sb_escape(f)}"))')
    deny_block = "\n".join(deny_rules)

    net_rule = "(allow network*)" if allow_network else "(deny network*)"

    return f"""(version 1)
(deny default)
(allow process*)
(allow sysctl-read)
(allow signal (target same-sandbox))
(allow ipc-posix-shm*)
(allow ipc-posix-sem*)
(allow mach-lookup)
(allow iokit-open)
(allow file-read*)
{ro_allows}
{deny_block}
(allow file-write* (subpath "{ws}"))
(allow file-write* (subpath "{tmp}"))
(allow file-write* (literal "/dev/null"))
(allow file-write* (literal "/dev/zero"))
(allow file-write* (literal "/dev/tty"))
{net_rule}
"""


def run_sandboxed(
    command: str,
    cwd: Path,
    readonly_paths: list[Path] | None = None,
    timeout_sec: int = 600,
    allow_network: bool = False,
    sandbox_mode: str = "auto",
) -> CommandResult:
    """Execute a command locally with optional macOS Seatbelt sandboxing."""
    cwd_resolved = cwd.resolve()
    support = detect_sandbox_support()

    use_macos_sb = (
        sandbox_mode == "macos_sandbox"
        or (sandbox_mode == "auto" and support["macos_sandbox_exec"])
    )
    if use_macos_sb and not support["macos_sandbox_exec"]:
        raise RuntimeError("sandbox_mode='macos_sandbox' requested, but /usr/bin/sandbox-exec is unavailable.")

    if not use_macos_sb:
        env = _sanitized_env()
        try:
            proc = subprocess.run(
                ["/bin/sh", "-c", command],
                cwd=str(cwd_resolved),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            return CommandResult(returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)
        except subprocess.TimeoutExpired as exc:
            return CommandResult(
                returncode=124,
                stdout=(exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")),
                stderr=(exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or ""))
                + f"\n[TIMEOUT after {timeout_sec}s]",
                timed_out=True,
            )

    with tempfile.TemporaryDirectory(prefix="st2_sb_") as tmp_root:
        tmp_path = Path(tmp_root).resolve()
        sb_profile_path = tmp_path / "profile.sb"
        work_tmp = tmp_path / "tmp"
        work_tmp.mkdir(parents=True, exist_ok=True)
        sb_profile = build_macos_seatbelt_profile(
            workspace_dir=cwd_resolved,
            temp_dir=work_tmp,
            readonly_paths=readonly_paths,
            allow_network=allow_network,
        )
        sb_profile_path.write_text(sb_profile, encoding="utf-8")

        env = _sanitized_env(work_tmp=work_tmp)
        # Use `-f` (NO_RCS) without `-l` so login/RC files never re-export stripped secrets
        cmd = ["/usr/bin/sandbox-exec", "-f", str(sb_profile_path), "/bin/zsh", "-f", "-c", command]
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(cwd_resolved),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            return CommandResult(returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)
        except subprocess.TimeoutExpired as exc:
            return CommandResult(
                returncode=124,
                stdout=(exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")),
                stderr=(exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or ""))
                + f"\n[SANDBOX TIMEOUT after {timeout_sec}s]",
                timed_out=True,
            )


def _strip_leading_cd(command: str) -> str:
    """Strip any leading `cd <dir> &&` (or `;`) prefix so isolated eval stays strictly inside `eval_copy`."""
    cleaned = command.strip()
    while True:
        m = re.match(r"^(?:cd\s+(?:\"[^\"]+\"|'[^']+'|\S+)\s*(?:&&|;)\s*)", cleaned)
        if not m:
            break
        cleaned = cleaned[m.end() :].strip()
    return cleaned


def run_protected_evaluation(
    baseline_dir: Path,
    candidate_dir: Path,
    sealed_hashes: dict[str, str],
    eval_command: str,
    sandbox_mode: str = "none",
    timeout_sec: int = 600,
    ssh_host: str | None = None,
    remote_subdir: str = "protected_eval",
) -> dict[str, Any]:
    """Run an evaluation command on an isolated copy with pristine protected files restored."""
    sanitized_cmd = _strip_leading_cd(eval_command)
    with tempfile.TemporaryDirectory(prefix="st2_eval_") as tmp_root:
        eval_copy = Path(tmp_root).resolve() / "candidate_eval"
        shutil.copytree(
            candidate_dir.resolve(),
            eval_copy,
            ignore=shutil.ignore_patterns(*IGNORE_PATTERNS),
        )
        restored = restore_protected_files(baseline_dir, eval_copy, sealed_hashes)
        if ssh_host:
            from scientist_two.tools.workspace import SSHWorkspaceBackend

            ssh = SSHWorkspaceBackend(host_name=ssh_host, timeout_sec=timeout_sec)
            remote_path = ssh.sync_to_remote(eval_copy, remote_subdir)
            res = ssh.run_remote(sanitized_cmd, remote_path, timeout_sec=timeout_sec)
            effective_mode = f"ssh:{ssh_host}"
        else:
            res = run_sandboxed(
                command=sanitized_cmd,
                cwd=eval_copy,
                readonly_paths=[baseline_dir.resolve()],
                timeout_sec=timeout_sec,
                allow_network=False,
                sandbox_mode=sandbox_mode,
            )
            effective_mode = sandbox_mode
        return {
            "command_executed": sanitized_cmd,
            "returncode": res.returncode,
            "timed_out": res.timed_out,
            "stdout": res.stdout,
            "stderr": res.stderr,
            "restored_protected_files": restored,
            "sandbox_mode": effective_mode,
        }
