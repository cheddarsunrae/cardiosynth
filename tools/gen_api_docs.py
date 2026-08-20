"""Generate ``docs/API.md`` from the package itself.

The reference is produced by introspection -- signatures, dataclass fields,
defaults, and the trailing ``#`` comments that document individual fields --
so it cannot drift away from the code. ``tests/test_docs.py`` regenerates it
and asserts the committed copy matches.

    python3 tools/gen_api_docs.py            # write docs/API.md
    python3 tools/gen_api_docs.py --check    # exit 1 if stale
"""
from __future__ import annotations

import argparse
import ast
import dataclasses
import importlib
import inspect
import pathlib
import sys
import typing

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cardiosynth as cs  # noqa: E402
from cardiosynth import (api, artifact, conduction, config, dataset,  # noqa
                         demographics, geometry, morphology, render, synth,
                         waves)

# ``cardiosynth.help`` the submodule is shadowed in the package namespace by
# ``cardiosynth.help`` the function, so reach it through importlib.
helpmod = importlib.import_module("cardiosynth.help")

OUT = ROOT / "docs" / "API.md"

MODULES = [
    (geometry, "Coordinates, lead vectors, and myocardial territories."),
    (waves, "Pure wave primitives. Nothing here knows what a heart is."),
    (conduction, "The activation engine. No knowledge of waveforms."),
    (morphology, "Activations to dipole vectors."),
    (demographics, "Age- and sex-dependent normal values."),
    (config, "User-facing parameter objects."),
    (artifact, "Electrode-level noise and acquisition effects."),
    (synth, "Assembly: activations plus morphology to lead signals."),
    (api, "One-call generation and the named scenarios."),
    (render, "Rendering onto true clinical ECG paper."),
    (dataset, "Bulk generation and export."),
    (helpmod, "The built-in help system."),
]


# ---------------------------------------------------------------------------
# field comments
# ---------------------------------------------------------------------------

def field_comments(module) -> dict[tuple[str, str], str]:
    """Map (ClassName, field_name) -> trailing '#' comment, via the AST.

    Trailing comments are the natural place to document a dataclass field and
    are invisible at runtime, so they are recovered from source instead.
    """
    src = pathlib.Path(inspect.getfile(module)).read_text()
    lines = src.splitlines()
    tree = ast.parse(src)
    out: dict[tuple[str, str], str] = {}
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        for stmt in node.body:
            if not isinstance(stmt, ast.AnnAssign) or not isinstance(
                    stmt.target, ast.Name):
                continue
            end = getattr(stmt, "end_lineno", stmt.lineno)
            line = lines[end - 1]
            if "#" in line:
                comment = line.split("#", 1)[1].strip()
                if comment:
                    out[(node.name, stmt.target.id)] = comment
    return out


def _type_text(annotation) -> str:
    """Recursively render an annotation as compact source-like text."""
    if annotation is type(None):
        return "None"
    if annotation is inspect.Parameter.empty or annotation is None:
        return ""
    if isinstance(annotation, str):
        return annotation
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if origin is typing.Literal:
        return " | ".join(repr(a) for a in args)
    if origin is typing.Union:
        inner = [a for a in args if a is not type(None)]
        text = " | ".join(_type_text(a) for a in inner)
        if len(inner) != len(args):
            text = f"{text} | None"
        return text
    if origin is not None:
        base = getattr(origin, "__name__", str(origin))
        if args:
            return f"{base}[{', '.join(_type_text(a) for a in args)}]"
        return base
    return getattr(annotation, "__name__", str(annotation))


def pretty_type(annotation) -> str:
    """Render a type annotation for a Markdown table cell."""
    text = _type_text(annotation)
    if not text:
        return ""
    text = (text.replace("typing.", "").replace("cardiosynth.config.", "")
                .replace("cardiosynth.conduction.", "")
                .replace("cardiosynth.", ""))
    if len(text) > 150:                     # keep the table readable
        parts, kept = text.split(" | "), []
        for part in parts:
            if len(" | ".join(kept + [part])) > 140:
                break
            kept.append(part)
        text = " | ".join(kept) + f" | ... ({len(parts)} values)"
    return "`" + text.replace("|", "\\|") + "`"


def to_markdown(doc: str) -> str:
    """Convert the RST flavour used in docstrings into Markdown."""
    import re
    doc = re.sub(r":(?:func|class|meth|mod|attr|data):`~?([^`]+)`",
                 lambda m: "`" + m.group(1).split(".")[-1] + "`", doc)
    doc = doc.replace("``", "`")
    return doc


def fmt_default(value) -> str:
    if value is dataclasses.MISSING:
        return ""
    if isinstance(value, str):
        return f"`{value!r}`"
    return f"`{value!r}`"


# ---------------------------------------------------------------------------
# renderers
# ---------------------------------------------------------------------------

def first_paragraph(obj) -> str:
    doc = inspect.getdoc(obj) or ""
    para = to_markdown(doc.split("\n\n")[0].strip())
    return " ".join(para.split())


def full_doc(obj) -> str:
    return to_markdown((inspect.getdoc(obj) or "").strip())


def render_dataclass(cls, comments) -> list[str]:
    out = [f"#### `{cls.__name__}`", ""]
    doc = full_doc(cls)
    if doc:
        out += [doc, ""]
    hints = typing.get_type_hints(cls, include_extras=False) if True else {}
    out += ["| Field | Type | Default | Notes |", "| --- | --- | --- | --- |"]
    for f in dataclasses.fields(cls):
        if f.default is not dataclasses.MISSING:
            default = fmt_default(f.default)
        elif f.default_factory is not dataclasses.MISSING:  # type: ignore
            try:
                default = fmt_default(f.default_factory())  # type: ignore
            except Exception:
                default = "*(factory)*"
        else:
            default = "*required*"
        note = comments.get((cls.__name__, f.name), "")
        ann = hints.get(f.name, f.type)
        out.append(f"| `{f.name}` | {pretty_type(ann)} | {default} | {note} |")
    out.append("")
    out += method_table(cls)
    return out


def method_table(cls) -> list[str]:
    """Render a class's public methods as a table, or nothing if it has none."""
    members = [(n, m) for n, m in vars(cls).items()
               if not n.startswith("_") and (callable(m) or isinstance(
                   m, property))]
    if not members:
        return []
    out = ["| Method | Summary |", "| --- | --- |"]
    for name, meth in members:
        if isinstance(meth, property):
            out.append(f"| `{name}` *(property)* | "
                       f"{first_paragraph(meth.fget)} |")
            continue
        try:
            sig = str(inspect.signature(meth))
            sig = sig.replace("self, ", "").replace("(self)", "()")
        except (ValueError, TypeError):
            sig = "(...)"
        out.append(f"| `{name}{sig}` | {first_paragraph(meth)} |")
    out.append("")
    return out


def render_class(cls) -> list[str]:
    out = [f"#### `{cls.__name__}`", ""]
    doc = full_doc(cls)
    if doc:
        out += [doc, ""]
    out += method_table(cls)
    return out


def render_function(fn) -> list[str]:
    try:
        sig = str(inspect.signature(fn))
    except (ValueError, TypeError):
        sig = "(...)"
    sig = sig.replace("cardiosynth.config.", "").replace(
        "cardiosynth.conduction.", "")
    out = [f"#### `{fn.__name__}{sig}`", ""]
    doc = full_doc(fn)
    if doc:
        out += [doc, ""]
    return out


def render_module(module, blurb, exported) -> list[str]:
    name = module.__name__.split(".")[-1]
    out = [f"### `cardiosynth.{name}`", "", f"*{blurb}*", ""]
    moddoc = full_doc(module)
    if moddoc:
        out += ["> " + moddoc.split("\n\n")[0].replace("\n", "\n> "), ""]
    comments = field_comments(module)
    names = getattr(module, "__all__", None) or [
        n for n in dir(module) if not n.startswith("_")]
    dataclasses_, classes, functions, constants = [], [], [], []
    for n in names:
        obj = getattr(module, n, None)
        if obj is None or getattr(obj, "__module__", None) != module.__name__:
            if not isinstance(obj, (dict, tuple, list)):
                continue
        if dataclasses.is_dataclass(obj) and isinstance(obj, type):
            dataclasses_.append(obj)
        elif isinstance(obj, type):
            classes.append(obj)
        elif callable(obj):
            functions.append(obj)
        elif isinstance(obj, (dict, tuple, list)):
            constants.append((n, obj))

    for cls in dataclasses_:
        out += render_dataclass(cls, comments)
    for cls in classes:
        out += render_class(cls)
    for fn in functions:
        out += render_function(fn)
    for cname, value in constants:
        if isinstance(value, dict):
            keys = ", ".join(f"`{k}`" for k in list(value)[:40])
            out += [f"**`{cname}`** — {len(value)} entries: {keys}", ""]
        elif isinstance(value, (list, tuple)) and value and all(
                isinstance(v, str) for v in value):
            out += [f"**`{cname}`** — {', '.join(f'`{v}`' for v in value)}", ""]
    exported.update(n for n in names)
    return out


def build() -> str:
    exported: set[str] = set()
    lines = [
        "# cardiosynth — API reference",
        "",
        f"Generated from cardiosynth {cs.__version__} by "
        "`tools/gen_api_docs.py`. Do not edit by hand; run the generator.",
        "",
        "This is the exhaustive, mechanical reference: every public object, "
        "every dataclass field, every default. For the narrative explanation "
        "of *why* the library is shaped this way, read the "
        "[README](../README.md). For interactive equivalents, use "
        "`cs.help()`, `cs.options()` and `cs.describe()`.",
        "",
        "---",
        "",
        "## Top-level exports",
        "",
        "`import cardiosynth as cs` gives you the names below. "
        f"`__version__` is currently `{cs.__version__!r}`.",
        "",
    ]
    lines += ["```", "\n".join(
        "  " + ", ".join(cs.__all__[i:i + 4]) for i in range(0, len(cs.__all__), 4)
    ), "```", "", "---", "", "## Modules", ""]
    for module, blurb in MODULES:
        lines += render_module(module, blurb, exported)
        lines += ["---", ""]
    lines += [
        "## Scenario catalogue", "",
        "Every scenario is a bundle of ordinary parameters; "
        "`cs.describe(name)` prints the exact `simulate()` call it is "
        "equivalent to.", "",
        "| Scenario | What it is |", "| --- | --- |",
    ]
    for name in sorted(cs.SCENARIOS):
        note = " ".join(cs.SCENARIO_NOTES.get(name, "").split())
        lines.append(f"| `{name}` | {note} |")
    lines += ["", "---", "", "## Enumerated vocabularies", "",
              "The same content as `cs.options()`, which also returns these "
              "as a dict for use in your own tests.", ""]
    opts = cs.options(quiet=True)
    for key in sorted(opts):
        vals = ", ".join(f"`{v}`" for v in opts[key])
        lines.append(f"- **{key}** — {vals}")
    lines.append("")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true",
                    help="exit non-zero if docs/API.md is out of date")
    args = ap.parse_args()
    text = build()
    if args.check:
        current = OUT.read_text() if OUT.exists() else ""
        if current != text:
            print("docs/API.md is stale -- run tools/gen_api_docs.py")
            return 1
        print("docs/API.md is up to date")
        return 0
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(text)
    print(f"wrote {OUT} ({len(text.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
