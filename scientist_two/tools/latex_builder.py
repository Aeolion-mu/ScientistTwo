"""Domain-aware LaTeX template scaffolding (ICLR 2025 for CS, IMRaD for Medical) and local PDF compilation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any


TEMPLATES_ROOT = Path(__file__).resolve().parent.parent.parent / "templates"
TEMPLATE_DIR = TEMPLATES_ROOT / "iclr2025"
MEDICAL_TEMPLATE_DIR = TEMPLATES_ROOT / "medical_imrad"


@dataclass
class CompileResult:
    compiled: bool
    engine: str
    tex_path: str
    pdf_path: str
    errors: list[str]
    warnings: list[str]
    log_tail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_latex_engine(preferred: str = "auto") -> str:
    """Detect available local LaTeX engine."""
    if preferred == "none":
        return "none"
    if preferred == "tectonic":
        return "tectonic" if shutil.which("tectonic") else "none"
    if preferred == "pdflatex":
        return "pdflatex" if shutil.which("pdflatex") else "none"
    for candidate in ("tectonic", "pdflatex", "xelatex"):
        if shutil.which(candidate):
            return candidate
    return "none"


def scaffold_draft(
    draft_dir: Path,
    domain: str = "cs",
    overwrite_style: bool = False,
) -> dict[str, Path]:
    """Scaffold a domain-appropriate LaTeX manuscript workspace (`cs`: ICLR 2025; `medical`: IMRaD)."""
    draft_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = draft_dir / "figures"
    figures_dir.mkdir(exist_ok=True)

    if domain == "medical":
        template_dir = MEDICAL_TEMPLATE_DIR
        style_assets: tuple[str, ...] = ()
        sty_dst = draft_dir / "medical_imrad.sty"
        bst_dst = draft_dir / "unsrtnat.bst"
        # Copy bundled natbib.sty if present in iclr2025 template as a safe fallback
        natbib_src = TEMPLATE_DIR / "natbib.sty"
        if natbib_src.exists() and (overwrite_style or not (draft_dir / "natbib.sty").exists()):
            shutil.copy2(natbib_src, draft_dir / "natbib.sty")
    else:
        template_dir = TEMPLATE_DIR
        style_assets = ("iclr2025_conference.sty", "iclr2025_conference.bst", "natbib.sty")
        sty_dst = draft_dir / "iclr2025_conference.sty"
        bst_dst = draft_dir / "iclr2025_conference.bst"

    for asset_name in style_assets:
        src = template_dir / asset_name
        dst = draft_dir / asset_name
        if src.exists() and (overwrite_style or not dst.exists()):
            shutil.copy2(src, dst)

    main_tex = draft_dir / "main.tex"
    template_tex = template_dir / "main.tex"
    if template_tex.exists() and not main_tex.exists():
        shutil.copy2(template_tex, main_tex)

    bib_file = draft_dir / "references.bib"
    if not bib_file.exists():
        bib_file.write_text("", encoding="utf-8")

    return {
        "draft_dir": draft_dir,
        "figures_dir": figures_dir,
        "sty_path": sty_dst,
        "bst_path": bst_dst,
        "tex_path": main_tex,
        "bib_path": bib_file,
    }


def scaffold_iclr_draft(draft_dir: Path, overwrite_style: bool = False) -> dict[str, Path]:
    """Copy official ICLR 2025 style/bst files and create figures/ folder inside draft_dir."""
    return scaffold_draft(draft_dir, domain="cs", overwrite_style=overwrite_style)


def _extract_latex_errors(output: str) -> list[str]:
    errors: list[str] = []
    for line in output.splitlines():
        s = line.strip()
        if (
            s.startswith("error:")
            or s.startswith("!")
            or "Undefined control sequence" in s
            or "LaTeX Error:" in s
            or "Emergency stop" in s
        ):
            errors.append(s)
    return errors[:25]


def _extract_latex_warnings(output: str) -> list[str]:
    warnings: list[str] = []
    for line in output.splitlines():
        s = line.strip()
        if (
            "undefined" in s.lower()
            and ("citation" in s.lower() or "reference" in s.lower())
        ) or "errors were issued by bibtex" in s.lower():
            warnings.append(s)
    return warnings[:25]


def compile_latex(tex_path: Path, engine: str = "auto", timeout_sec: int = 180) -> CompileResult:
    """Compile a LaTeX manuscript to PDF using tectonic or pdflatex+bibtex."""
    resolved = detect_latex_engine(engine)
    pdf_path = tex_path.with_suffix(".pdf")
    if resolved == "none":
        return CompileResult(
            compiled=False,
            engine="none",
            tex_path=str(tex_path),
            pdf_path="",
            errors=["No LaTeX engine (tectonic/pdflatex/xelatex) found on PATH."],
            warnings=[],
            log_tail="",
        )

    cwd = tex_path.parent
    # Never leave a stale PDF from an earlier compilation if this compile fails
    if pdf_path.exists():
        pdf_path.unlink()
    combined_log = ""
    try:
        if resolved == "tectonic":
            proc = subprocess.run(
                ["tectonic", "-X", "compile", tex_path.name],
                cwd=str(cwd),
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            combined_log = (proc.stdout or "") + "\n" + (proc.stderr or "")
            # Only retry without -X if tectonic itself rejected the -X CLI flag
            if proc.returncode != 0 and ("unexpected argument '-X'" in combined_log or "unrecognized option" in combined_log):
                proc2 = subprocess.run(
                    ["tectonic", tex_path.name],
                    cwd=str(cwd),
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                )
                combined_log = (proc2.stdout or "") + "\n" + (proc2.stderr or "")
                ok = proc2.returncode == 0 and pdf_path.exists()
            else:
                ok = proc.returncode == 0 and pdf_path.exists()
        else:
            stem = tex_path.stem
            steps = [
                [resolved, "-interaction=nonstopmode", "-halt-on-error", tex_path.name],
            ]
            if (cwd / "references.bib").exists() and shutil.which("bibtex"):
                steps.append(["bibtex", stem])
            steps.append([resolved, "-interaction=nonstopmode", "-halt-on-error", tex_path.name])
            steps.append([resolved, "-interaction=nonstopmode", "-halt-on-error", tex_path.name])

            ok = True
            for cmd in steps:
                proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, timeout=timeout_sec)
                combined_log += f"\n$ {' '.join(cmd)}\n{proc.stdout}\n{proc.stderr}"
                if proc.returncode != 0 and cmd[0] != "bibtex":
                    ok = False
                    break
            ok = ok and pdf_path.exists()
    except subprocess.TimeoutExpired:
        return CompileResult(
            compiled=False,
            engine=resolved,
            tex_path=str(tex_path),
            pdf_path="",
            errors=[f"LaTeX compilation timed out after {timeout_sec}s."],
            warnings=[],
            log_tail=combined_log[-3000:],
        )

    errors = [] if ok else _extract_latex_errors(combined_log)
    warnings = _extract_latex_warnings(combined_log)
    return CompileResult(
        compiled=ok,
        engine=resolved,
        tex_path=str(tex_path),
        pdf_path=str(pdf_path) if ok else "",
        errors=errors,
        warnings=warnings,
        log_tail=combined_log[-3000:],
    )


def _strip_latex_comments(text: str) -> str:
    """Remove unescaped LaTeX % comments line-by-line."""
    cleaned_lines: list[str] = []
    for line in text.splitlines():
        out = []
        i = 0
        while i < len(line):
            if line[i] == "\\" and i + 1 < len(line):
                out.append(line[i : i + 2])
                i += 2
                continue
            if line[i] == "%":
                break
            out.append(line[i])
            i += 1
        cleaned_lines.append("".join(out))
    return "\n".join(cleaned_lines)


def extract_cited_keys(tex_path: Path) -> list[str]:
    """Return all unique citation keys referenced via \\cite*{} commands (ignoring % comments)."""
    if not tex_path.exists():
        return []
    text = _strip_latex_comments(tex_path.read_text(encoding="utf-8", errors="replace"))
    keys: set[str] = set()
    for match in re.finditer(r"\\cite\w*(?:\[[^\]]*\])*\{([^}]+)\}", text):
        for k in match.group(1).split(","):
            k = k.strip()
            if k:
                keys.add(k)
    return sorted(keys)
