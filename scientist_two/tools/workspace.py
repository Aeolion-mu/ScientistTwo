"""Isolated experiment workspace management for local macOS and optional remote SSH hosts."""

from __future__ import annotations

from dataclasses import dataclass
import difflib
from pathlib import Path
import shlex
import shutil
import subprocess
from typing import Any

from scientist_two.config import load_remote_hosts


IGNORE_PATTERNS = ("__pycache__", ".pytest_cache", ".venv", ".git", "*.pyc", ".DS_Store")


@dataclass
class CommandResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False


class LocalWorkspaceBackend:
    """Manages isolated local directory snapshots derived from an immutable baseline codebase."""

    def __init__(self, timeout_sec: int = 600) -> None:
        self.timeout_sec = timeout_sec

    def clone_directory(self, src: Path, dst: Path, overwrite: bool = True) -> Path:
        if not src.exists():
            raise FileNotFoundError(f"Source directory not found: {src}")
        if dst.exists():
            if not overwrite:
                return dst
            shutil.rmtree(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns(*IGNORE_PATTERNS))
        return dst

    def run(self, command: str, cwd: Path, timeout_sec: int | None = None) -> CommandResult:
        timeout = timeout_sec or self.timeout_sec
        try:
            proc = subprocess.run(
                command,
                shell=True,
                cwd=str(cwd),
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            return CommandResult(returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)
        except subprocess.TimeoutExpired as exc:
            return CommandResult(
                returncode=124,
                stdout=(exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")),
                stderr=(exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or ""))
                + f"\n[TIMEOUT after {timeout}s]",
                timed_out=True,
            )

    def diff_against_baseline(self, baseline_dir: Path, candidate_dir: Path, max_added_chars: int = 24000) -> str:
        """Compute a tamper-resistant diff between baseline_dir and candidate_dir.

        Order of sections guarantees CoE I2 Specification Compliance can NEVER be bypassed
        by adding large decoy files alphabetically before modified evaluation scripts:
          1. Deleted & Modified original baseline text files (NEVER truncated).
          2. Added / Modified / Deleted non-text or binary files inventory (e.g. .npy, .pkl, .pt, .csv).
          3. Added text file previews (bounded by max_added_chars).
        """
        text_exts = {".py", ".sh", ".yaml", ".yml", ".json", ".toml", ".cfg", ".txt", ".md", ".c", ".cpp", ".h", ".cu"}

        def _scan(root: Path) -> tuple[dict[Path, Path], dict[Path, Path]]:
            text_map: dict[Path, Path] = {}
            other_map: dict[Path, Path] = {}
            for p in root.rglob("*"):
                if not p.is_file():
                    continue
                if any(part in {"__pycache__", ".pytest_cache", ".git", ".venv"} for part in p.parts):
                    continue
                if p.name == ".DS_Store" or p.suffix == ".pyc":
                    continue
                rel = p.relative_to(root)
                if p.suffix in text_exts:
                    text_map[rel] = p
                else:
                    other_map[rel] = p
            return text_map, other_map

        base_text, base_other = _scan(baseline_dir)
        cand_text, cand_other = _scan(candidate_dir)

        sections: list[str] = []

        # Section 1: Deleted or Modified original baseline files (UNTRUNCATED)
        mod_chunks: list[str] = []
        for rel in sorted(base_text.keys()):
            b_path = base_text[rel]
            c_path = cand_text.get(rel)
            if c_path is None:
                mod_chunks.append(f"--- DELETED BASELINE FILE: {rel} ---")
                continue
            b_lines = b_path.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
            c_lines = c_path.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
            if b_lines != c_lines:
                diff = "".join(
                    difflib.unified_diff(
                        b_lines,
                        c_lines,
                        fromfile=f"baseline/{rel}",
                        tofile=f"candidate/{rel}",
                        n=3,
                    )
                )
                mod_chunks.append(diff)
        if mod_chunks:
            sections.append("=== MODIFIED / DELETED ORIGINAL BASELINE FILES ===\n" + "\n".join(mod_chunks))
        else:
            sections.append("=== MODIFIED / DELETED ORIGINAL BASELINE FILES ===\n(none — all original baseline files are byte-identical)")

        # Section 2: Non-text / binary / data / cache file changes (anti-cache-fabrication)
        other_changes: list[str] = []
        for rel in sorted(set(base_other.keys()) | set(cand_other.keys())):
            b_p = base_other.get(rel)
            c_p = cand_other.get(rel)
            if b_p and not c_p:
                other_changes.append(f"DELETED non-text: {rel}")
            elif c_p and not b_p:
                other_changes.append(f"ADDED non-text: {rel} ({c_p.stat().st_size} bytes)")
            elif b_p and c_p and b_p.read_bytes() != c_p.read_bytes():
                other_changes.append(f"MODIFIED non-text: {rel} ({b_p.stat().st_size} -> {c_p.stat().st_size} bytes)")
        if other_changes:
            sections.append("=== NON-TEXT / BINARY / DATA FILE CHANGES ===\n" + "\n".join(other_changes))

        # Section 3: Added text files (with bounded preview)
        added_chunks: list[str] = []
        used = 0
        for rel in sorted(set(cand_text.keys()) - set(base_text.keys())):
            c_path = cand_text[rel]
            content = c_path.read_text(encoding="utf-8", errors="replace")
            header = f"+++ ADDED: {rel} ({len(content)} chars) +++\n"
            remaining = max_added_chars - used
            if remaining <= 0:
                added_chunks.append(f"+++ ADDED (omitted preview due to budget): {rel} ({len(content)} chars) +++")
                continue
            snippet = content[: min(4000, remaining)]
            if len(content) > len(snippet):
                snippet += "\n... [file preview truncated]"
            chunk = header + snippet
            added_chunks.append(chunk)
            used += len(chunk)
        if added_chunks:
            sections.append("=== ADDED TEXT FILES ===\n" + "\n".join(added_chunks))

        return "\n\n".join(sections)


class SSHWorkspaceBackend:
    """Optional remote execution backend (configured in gitignored config/remote_hosts.json)."""

    def __init__(self, host_name: str, repo_root: Path | None = None, timeout_sec: int = 1800) -> None:
        registry = load_remote_hosts(repo_root)
        hosts = registry.get("hosts", {})
        if host_name not in hosts:
            raise ValueError(f"Unknown SSH host '{host_name}'. Available: {list(hosts.keys())}")
        self.spec: dict[str, Any] = hosts[host_name]
        self.timeout_sec = timeout_sec

    def _ssh_base(self) -> list[str]:
        return [
            "ssh",
            "-i",
            str(self.spec["key_path"]),
            "-p",
            str(self.spec["port"]),
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-o",
            "BatchMode=yes",
            f"{self.spec['user']}@{self.spec['host']}",
        ]

    def sync_to_remote(self, local_dir: Path, remote_subdir: str) -> str:
        remote_path = f"{self.spec['remote_workdir'].rstrip('/')}/{remote_subdir}"
        subprocess.run(self._ssh_base() + [f"mkdir -p {shlex.quote(remote_path)}"], check=True)
        rsync_cmd = [
            "rsync",
            "-az",
            "--exclude",
            "__pycache__",
            "--exclude",
            ".venv",
            "-e",
            f"ssh -i {self.spec['key_path']} -p {self.spec['port']} -o StrictHostKeyChecking=accept-new",
            f"{local_dir}/",
            f"{self.spec['user']}@{self.spec['host']}:{remote_path}/",
        ]
        subprocess.run(rsync_cmd, check=True)
        return remote_path

    def sync_from_remote(self, remote_path: str, local_dir: Path) -> None:
        local_dir.mkdir(parents=True, exist_ok=True)
        rsync_cmd = [
            "rsync",
            "-az",
            "-e",
            f"ssh -i {self.spec['key_path']} -p {self.spec['port']} -o StrictHostKeyChecking=accept-new",
            f"{self.spec['user']}@{self.spec['host']}:{remote_path}/",
            f"{local_dir}/",
        ]
        subprocess.run(rsync_cmd, check=True)

    def run_remote(self, command: str, remote_path: str, timeout_sec: int | None = None) -> CommandResult:
        timeout = timeout_sec or self.timeout_sec
        full_cmd = self._ssh_base() + [f"cd {shlex.quote(remote_path)} && {command}"]
        try:
            proc = subprocess.run(full_cmd, capture_output=True, text=True, timeout=timeout)
            return CommandResult(returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)
        except subprocess.TimeoutExpired as exc:
            return CommandResult(
                returncode=124,
                stdout=(exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")),
                stderr=(exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or ""))
                + f"\n[REMOTE TIMEOUT after {timeout}s]",
                timed_out=True,
            )
