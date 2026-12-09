"""Tools for academic search, reference verification, LaTeX compilation, and isolated workspaces."""

from scientist_two.tools.academic_search import (
    PaperRecord,
    parse_bibtex_file,
    search_papers,
    verify_bibtex_file,
)
from scientist_two.tools.latex_builder import compile_latex, detect_latex_engine, scaffold_iclr_draft
from scientist_two.tools.workspace import CommandResult, LocalWorkspaceBackend, SSHWorkspaceBackend

__all__ = [
    "CommandResult",
    "LocalWorkspaceBackend",
    "PaperRecord",
    "SSHWorkspaceBackend",
    "compile_latex",
    "detect_latex_engine",
    "parse_bibtex_file",
    "scaffold_iclr_draft",
    "search_papers",
    "verify_bibtex_file",
]
