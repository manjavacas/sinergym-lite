"""Generate the API reference of sinergym-lite (``docs/api/*.md``) from the source code.

Each module of the package and each script of ``scripts/`` gets a page with its module
docstring, its constants, its public classes (constructor, methods and properties) and its
public functions, with their signatures and their docstrings (Google style: ``Args``,
``Returns``, ``Yields``, ``Raises``). The code is read with :mod:`ast`, not imported.

    uv run python docs/api/generate.py

The pages are checked against the code by the test suite (``tests/test_docs.py``).
"""

import ast
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path(__file__).resolve().parent
REPOSITORY = 'https://github.com/manjavacas/sinergym-lite/blob/main'
# Signatures longer than this are written with one parameter per line
SIGNATURE_WIDTH = 88
# Constant values longer than this are not shown
VALUE_WIDTH = 60
# Sections of Google-style docstrings
ITEM_SECTIONS = ('Args', 'Attributes', 'Raises')
TEXT_SECTIONS = ('Returns', 'Yields')
SECTION_TITLES = {'Args': 'Arguments', 'Attributes': 'Attributes', 'Raises': 'Raises',
                  'Returns': 'Returns', 'Yields': 'Yields'}

Function = Union[ast.FunctionDef, ast.AsyncFunctionDef]


# ------------------------------- Modules -------------------------------- #


class Module:
    """Source file documented in one page of the API reference.

    Attributes:
        path (Path): Source file, relative to the repository root.
        name (str): Module name (``sinergym_lite.utils.wrappers``) or script path
            (``scripts/rl.py``).
        page (str): File name of the page (``sinergym_lite.utils.wrappers.md``).
        tree (ast.Module): Syntax tree of the source file.
    """

    def __init__(self, path: Path):
        """
        Args:
            path (Path): Source file, relative to the repository root.
        """
        self.path = path
        if path.parts[0] == 'scripts':
            self.name = path.as_posix()
            self.page = f'scripts.{path.stem}.md'
        else:
            parts = list(path.with_suffix('').parts)
            if parts[-1] == '__init__':
                parts.pop()
            self.name = '.'.join(parts)
            self.page = f'{self.name}.md'
        self.tree = ast.parse((ROOT / path).read_text())

    @property
    def docstring(self) -> str:
        """Module docstring.

        Returns:
            str: Docstring, or an empty string.
        """
        return ast.get_docstring(self.tree) or ''

    @property
    def summary(self) -> str:
        """First line of the module docstring, in Markdown.

        Returns:
            str: Summary.
        """
        return inline(self.docstring.split('\n\n')[0].replace('\n', ' '))

    def classes(self) -> List[ast.ClassDef]:
        """Public classes of the module.

        Returns:
            List[ast.ClassDef]: Classes, in source order.
        """
        return [n for n in self.tree.body if isinstance(n, ast.ClassDef) and is_public(n.name)]

    def functions(self) -> List[Function]:
        """Public functions of the module.

        Returns:
            List[Function]: Functions, in source order.
        """
        return [n for n in self.tree.body
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and is_public(n.name)]

    def constants(self) -> List[Tuple[List[str], List[str], str]]:
        """Module-level constants (public names in upper case), in groups.

        Consecutive assignments (no blank line between them) form a group described by the
        comment lines just above the first one.

        Returns:
            List[Tuple[List[str], List[str], str]]: Names, distinct values (source code;
            values longer than ``VALUE_WIDTH`` are left out) and description of each group.
        """
        lines = (ROOT / self.path).read_text().splitlines()
        groups: List[Tuple[List[str], List[str], str]] = []
        group: Optional[Tuple[List[str], List[str], str]] = None
        previous_end = -1
        for node in self.tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target, value = node.targets[0], node.value
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                target, value = node.target, node.value
            else:
                previous_end = -1
                continue
            comments = comment_above(lines, node.lineno)
            if group is None or comments or node.lineno != previous_end + 1:
                group = ([], [], ' '.join(comments))
            previous_end = node.end_lineno or node.lineno
            if isinstance(target, ast.Name) and re.fullmatch(r'[A-Z][A-Z0-9_]*', target.id):
                source = ast.unparse(value)
                group[0].append(target.id)
                if len(source) <= VALUE_WIDTH and source not in group[1]:
                    group[1].append(source)
                if not any(g is group for g in groups):
                    groups.append(group)
        return groups

    def is_documented(self) -> bool:
        """Whether the module has something to document (constants, classes or functions).

        Returns:
            bool: True if the module gets a page.
        """
        return bool(self.constants() or self.classes() or self.functions())


def comment_above(lines: Sequence[str], lineno: int) -> List[str]:
    """Comment lines just above a statement, without section separators (``# ---``).

    Args:
        lines (Sequence[str]): Lines of the source file.
        lineno (int): Line number (1-based) of the statement.

    Returns:
        List[str]: Comment texts, in source order.
    """
    comments: List[str] = []
    i = lineno - 2
    while i >= 0 and lines[i].lstrip().startswith('#'):
        text = lines[i].strip().lstrip('#').strip()
        if text.startswith('---'):
            break
        comments.insert(0, text)
        i -= 1
    return comments


def find_modules() -> List[Module]:
    """Modules of the package and scripts with a page in the API reference.

    Returns:
        List[Module]: Package modules (sorted by name), then scripts (sorted by name).
    """
    package = sorted(ROOT.glob('sinergym_lite/**/*.py'))
    scripts = sorted(ROOT.glob('scripts/*.py'))
    modules = [Module(path.relative_to(ROOT)) for path in package + scripts]
    modules = [m for m in modules if m.is_documented()]
    return sorted(modules, key=lambda m: (m.path.parts[0] == 'scripts', m.name))


def is_public(name: str) -> bool:
    """Whether a name belongs to the public API (no leading underscore, or ``__call__``).

    Args:
        name (str): Name of a class, function or method.

    Returns:
        bool: True if the name is documented.
    """
    return not name.startswith('_') or name == '__call__'


# ------------------------------ Signatures ------------------------------ #


def format_parameter(arg: ast.arg, default: Optional[ast.expr] = None, prefix: str = '') -> str:
    """Text of a parameter: ``name: annotation = default``.

    Args:
        arg (ast.arg): Parameter.
        default (Optional[ast.expr]): Default value. Defaults to None (no default).
        prefix (str): ``'*'`` or ``'**'`` for variadic parameters. Defaults to ``''``.

    Returns:
        str: Parameter text.
    """
    text = prefix + arg.arg
    if arg.annotation is not None:
        text += f': {ast.unparse(arg.annotation)}'
    if default is not None:
        text += (' = ' if arg.annotation is not None else '=') + ast.unparse(default)
    return text


def parameters(node: Function, method: bool) -> List[str]:
    """Parameters of a function, without ``self`` or ``cls`` for methods.

    Args:
        node (Function): Function.
        method (bool): Whether the function is a method.

    Returns:
        List[str]: Parameter texts, including the ``/`` and ``*`` markers.
    """
    a = node.args
    positional = a.posonlyargs + a.args
    defaults: List[Optional[ast.expr]] = [None] * (len(positional) - len(a.defaults))
    defaults += a.defaults
    texts = []
    for i, (arg, default) in enumerate(zip(positional, defaults)):
        if not (method and i == 0 and arg.arg in ('self', 'cls')):
            texts.append(format_parameter(arg, default))
        if a.posonlyargs and i == len(a.posonlyargs) - 1:
            texts.append('/')
    if a.vararg is not None:
        texts.append(format_parameter(a.vararg, prefix='*'))
    elif a.kwonlyargs:
        texts.append('*')
    for arg, kw_default in zip(a.kwonlyargs, a.kw_defaults):
        texts.append(format_parameter(arg, kw_default))
    if a.kwarg is not None:
        texts.append(format_parameter(a.kwarg, prefix='**'))
    return texts


def signature(name: str, params: Sequence[str], returns: Optional[ast.expr] = None,
              prefix: str = '') -> str:
    """Signature in a fenced Python block, on several lines if it is long.

    Args:
        name (str): Name of the function or class.
        params (Sequence[str]): Parameter texts.
        returns (Optional[ast.expr]): Return annotation. Defaults to None.
        prefix (str): Keyword before the name (``def``, ``class``...). Defaults to ``''``.

    Returns:
        str: Markdown code block.
    """
    tail = f' -> {ast.unparse(returns)}' if returns is not None else ''
    head = f'{prefix} {name}' if prefix else name
    text = f'{head}({", ".join(params)}){tail}'
    if len(text) > SIGNATURE_WIDTH and params:
        body = ''.join(f'    {p},\n' for p in params)
        text = f'{head}(\n{body}){tail}'
    return f'```python\n{text}\n```'


def decorators(node: Function) -> List[str]:
    """Decorator names of a function (``property``, ``staticmethod``, ``x.setter``...).

    Args:
        node (Function): Function.

    Returns:
        List[str]: Decorator texts, without arguments.
    """
    names = []
    for d in node.decorator_list:
        target = d.func if isinstance(d, ast.Call) else d
        names.append(ast.unparse(target))
    return names


# ------------------------------ Docstrings ------------------------------ #


def inline(text: str) -> str:
    """Convert the inline markup of a docstring (reStructuredText) to Markdown.

    ````code```` becomes ```code```, roles such as ``:class:`~a.b.C``` become ```C```
    (```a.b.C``` without ``~``), and ``<``, ``*`` and ``|`` outside code are escaped.

    Args:
        text (str): Docstring text.

    Returns:
        str: Markdown text.
    """
    def role(match: re.Match) -> str:
        """Code span of a role: its target, or the last part of it after ``~``."""
        target = match.group(1)
        if target.startswith('~') and ' ' not in target:
            target = target[1:].split('.')[-1]
        return f'``{target}``'

    text = re.sub(r':(?:class|func|meth|attr|mod|data|exc|obj|math):`([^`]+)`', role, text)
    parts = re.split(r'(``.+?``)', text)
    for i, part in enumerate(parts):
        if i % 2:
            parts[i] = '`' + part[2:-2] + '`'
        else:
            parts[i] = (part.replace('\\', '\\\\').replace('<', '&lt;').replace('*', '\\*')
                        .replace('|', '\\|'))
    return ''.join(parts)


def split_sections(doc: str) -> List[Tuple[Optional[str], List[str]]]:
    """Split a docstring into free text and Google-style sections.

    Args:
        doc (str): Docstring, dedented.

    Returns:
        List[Tuple[Optional[str], List[str]]]: Blocks ``(section, lines)``; the section is
        None for free text.
    """
    sections = '|'.join(ITEM_SECTIONS + TEXT_SECTIONS)
    blocks: List[Tuple[Optional[str], List[str]]] = [(None, [])]
    for line in doc.splitlines():
        match = re.fullmatch(rf'({sections}):\s*', line)
        if match:
            blocks.append((match.group(1), []))
        elif blocks[-1][0] is not None and line.strip() and not line.startswith(' '):
            blocks.append((None, [line]))  # text after a section
        else:
            blocks[-1][1].append(line)
    return [(name, lines) for name, lines in blocks if name or any(s.strip() for s in lines)]


def join_items(lines: Sequence[str]) -> List[str]:
    """Join the items of a section: one item per line at the first indentation level,
    continuation lines appended.

    Args:
        lines (Sequence[str]): Lines of the section.

    Returns:
        List[str]: One text per item.
    """
    items: List[str] = []
    base = min((len(s) - len(s.lstrip()) for s in lines if s.strip()), default=0)
    for line in lines:
        if not line.strip():
            continue
        if len(line) - len(line.lstrip()) <= base or not items:
            items.append(line.strip())
        else:
            items[-1] += ' ' + line.strip()
    return items


def bracket(char: str) -> int:
    """Change of the bracket depth at a character.

    Args:
        char (str): Character.

    Returns:
        int: 1 for an opening bracket or parenthesis, -1 for a closing one, 0 otherwise.
    """
    return 1 if char in '([' else -1 if char in ')]' else 0


def split_type(text: str, name_first: bool) -> Tuple[str, str, str]:
    """Split a section item into name, type and description.

    ``name (Type): description`` (``Args``, ``Attributes``) or ``Type: description``
    (``Returns``, ``Yields``, ``Raises``). Brackets and parentheses in types are balanced.

    Args:
        text (str): Item text.
        name_first (bool): Whether the item starts with a name.

    Returns:
        Tuple[str, str, str]: Name (empty without name), type (may be empty) and
        description.
    """
    name = ''
    if name_first:
        match = re.match(r'(\*{0,2}\w+)\s*', text)
        if not match:
            return '', '', text
        name, text = match.group(1), text[match.end():]
        if not text.startswith('('):
            return (name, '', text[1:].strip()) if text.startswith(':') else (name, '', text)
        depth = 0
        for i, char in enumerate(text):
            depth += bracket(char)
            if depth == 0:
                rest = text[i + 1:].lstrip()
                return name, text[1:i], rest[1:].strip() if rest.startswith(':') else rest
        return name, '', text
    depth = 0
    for i, char in enumerate(text):
        depth += bracket(char)
        if char == ':' and depth == 0:
            kind = text[:i].strip()
            if re.fullmatch(r"[\w.\[\], '|]+", kind) and not re.search(r'\w \w', kind):
                return '', kind, text[i + 1:].strip()
            break
    return '', '', text


def render_text(lines: Sequence[str]) -> str:
    """Render free docstring text: paragraphs and lists, and literal blocks (lines indented
    by 4 or more spaces after a line ending with ``:`` or a blank line) as code blocks.

    Args:
        lines (Sequence[str]): Lines of text.

    Returns:
        str: Markdown text.
    """
    out: List[str] = []
    code: List[str] = []
    previous = ''

    def flush() -> None:
        """Write the pending literal block as a code block."""
        if code:
            while code and not code[-1].strip():
                code.pop()
            indent = min(len(s) - len(s.lstrip()) for s in code if s.strip())
            if out and out[-1].strip():
                out.append('')
            out.extend(['```text', *(s[indent:] for s in code), '```', ''])
            code.clear()

    for line in lines:
        if line.strip() == '.. math::':  # the formula below is written as a literal block
            previous = '::'
            continue
        indented = line.startswith('    ') and line.strip()
        if code and (indented or not line.strip()):
            code.append(line)
            continue
        if indented and (previous.rstrip().endswith(':') or not previous.strip()):
            code.append(line)
            continue
        flush()
        out.append(inline(line))
        previous = line
    flush()
    return '\n'.join(out).strip()


def render_docstring(doc: str) -> str:
    """Render a Google-style docstring in Markdown: free text, then tables for ``Args``,
    ``Attributes`` and ``Raises`` and paragraphs for ``Returns`` and ``Yields``.

    Args:
        doc (str): Docstring, dedented.

    Returns:
        str: Markdown text.
    """
    out = []
    for section, lines in split_sections(doc):
        if section is None:
            out.append(render_text(lines))
        elif section in ITEM_SECTIONS:
            rows = []
            for item in join_items(lines):
                name, kind, description = split_type(item, section != 'Raises')
                if section == 'Raises':
                    name, kind = kind or name, ''
                    rows.append(f'| `{name}` | {inline(description)} |')
                else:
                    kind = f'`{kind}`' if kind else ''
                    rows.append(f'| `{name}` | {kind} | {inline(description)} |')
            header = ('| Exception | Condition |\n|---|---|' if section == 'Raises'
                      else '| Name | Type | Description |\n|---|---|---|')
            out.append(f'**{SECTION_TITLES[section]}**\n\n{header}\n' + '\n'.join(rows))
        else:
            text = ' '.join(item for item in join_items(lines))
            _, kind, description = split_type(text, False)
            kind = f' `{kind}`' if kind else ''
            out.append(f'**{SECTION_TITLES[section]}**{kind}: {inline(description)}'
                       if description else f'**{SECTION_TITLES[section]}**{kind}')
    return '\n\n'.join(block for block in out if block)


# -------------------------------- Pages --------------------------------- #


def anchor(title: str) -> str:
    """Anchor of a heading, as generated by GitHub and by Jekyll (kramdown, GFM).

    Args:
        title (str): Heading text, without Markdown markup.

    Returns:
        str: Anchor, without ``#``.
    """
    return re.sub(r'[^\w\- ]', '', title.lower()).replace(' ', '-')


def class_members(node: ast.ClassDef) -> List[Function]:
    """Documented members of a class: public methods and properties (no setters).

    Args:
        node (ast.ClassDef): Class.

    Returns:
        List[Function]: Members, in source order.
    """
    members = []
    for item in node.body:
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and is_public(item.name):
            if not any(d.endswith(('.setter', '.deleter')) for d in decorators(item)):
                members.append(item)
    return members


def render_function(node: Function, title: str, level: int, method: bool) -> str:
    """Section of a function, method or property.

    Args:
        node (Function): Function.
        title (str): Heading text (``name`` or ``Class.name``).
        level (int): Heading level.
        method (bool): Whether the function is a method.

    Returns:
        str: Markdown section.
    """
    names = decorators(node)
    if 'property' in names:
        code = f'```python\n{title}  # property'
        code += f' -> {ast.unparse(node.returns)}' if node.returns is not None else ''
        code += '\n```'
    else:
        prefix = ' '.join(n for n in names if n in ('staticmethod', 'classmethod'))
        prefix = f'@{prefix}\n' if prefix else ''
        keyword = 'async def' if isinstance(node, ast.AsyncFunctionDef) else 'def'
        code = signature(node.name, parameters(node, method), node.returns, keyword)
        code = code.replace('```python\n', f'```python\n{prefix}', 1)
    doc = render_docstring(ast.get_docstring(node) or '')
    return f'{"#" * level} `{title}`\n\n{code}\n\n{doc}'.rstrip()


def render_class(node: ast.ClassDef) -> str:
    """Section of a class: constructor, class and constructor docstrings, and members.

    Args:
        node (ast.ClassDef): Class.

    Returns:
        str: Markdown section.
    """
    init = next((n for n in node.body if isinstance(n, ast.FunctionDef)
                 and n.name == '__init__'), None)
    if init is not None:
        code = signature(node.name, parameters(init, True), prefix='class')
    else:
        code = f'```python\nclass {node.name}\n```'
    parts = [f'### `{node.name}`', code]
    if node.bases:
        parts.append('Bases: ' + ', '.join(f'`{ast.unparse(b)}`' for b in node.bases))
    parts.append(render_docstring(ast.get_docstring(node) or ''))
    if init is not None:
        parts.append(render_docstring(ast.get_docstring(init) or ''))
    for member in class_members(node):
        parts.append(render_function(member, f'{node.name}.{member.name}', 4, True))
    return '\n\n'.join(p for p in parts if p)


def render_module(module: Module) -> str:
    """Page of a module.

    Args:
        module (Module): Module.

    Returns:
        str: Markdown page.
    """
    classes, functions, constants = module.classes(), module.functions(), module.constants()
    contents = []
    if constants:
        contents.append('- [Constants](#constants)')
    for node in classes:
        contents.append(f'- [`{node.name}`](#{anchor(node.name)})')
        for member in class_members(node):
            title = f'{node.name}.{member.name}'
            contents.append(f'  - [`{member.name}`](#{anchor(title)})')
    for node in functions:
        contents.append(f'- [`{node.name}`](#{anchor(node.name)})')

    source = f'[{module.path.as_posix()}]({REPOSITORY}/{module.path.as_posix()})'
    parts = [f'# {module.name}', render_text(module.docstring.splitlines()),
             f'Source: {source}', '**Contents**\n\n' + '\n'.join(contents)]
    if constants:
        rows = [f'| {", ".join(f"`{n}`" for n in names)} | {", ".join(f"`{v}`" for v in values)}'
                f' | {inline(text)} |' for names, values, text in constants]
        parts.append('## Constants\n\n| Name | Value | Description |\n|---|---|---|\n'
                     + '\n'.join(rows))
    if classes:
        parts.append('## Classes')
        parts.extend(render_class(node) for node in classes)
    if functions:
        parts.append('## Functions')
        parts.extend(render_function(node, node.name, 3, False) for node in functions)
    return '\n\n'.join(p for p in parts if p) + '\n'


def render_index(modules: Sequence[Module]) -> str:
    """Index page of the API reference.

    Args:
        modules (Sequence[Module]): Documented modules.

    Returns:
        str: Markdown page.
    """
    def table(selected: Sequence[Module]) -> str:
        """Table of modules with their summaries."""
        rows = [f'| [{m.name}]({m.page}) | {m.summary} |' for m in selected]
        return '| Module | Content |\n|---|---|\n' + '\n'.join(rows)

    package = [m for m in modules if m.path.parts[0] != 'scripts']
    scripts = [m for m in modules if m.path.parts[0] == 'scripts']
    return '\n\n'.join([
        '# API',
        'This section is the reference of the code of sinergym-lite: one page per module of '
        'the\npackage and per script, with its constants, its public classes (constructor, '
        'methods\nand properties) and its public functions, their signatures, arguments, '
        'return values\nand exceptions. The pages are generated from the docstrings of the '
        'code:',
        '```bash\nuv run python docs/api/generate.py\n```',
        '**Contents**\n\n- [Package](#package)\n- [Scripts](#scripts)',
        '## Package', table(package),
        '## Scripts', table(scripts),
    ]) + '\n'


def pages() -> Dict[str, str]:
    """All the pages of the API reference.

    Returns:
        Dict[str, str]: File name (in ``docs/api/``) and Markdown content of each page.
    """
    modules = find_modules()
    result = {'README.md': render_index(modules)}
    result.update({m.page: render_module(m) for m in modules})
    return result


def main() -> None:
    """Write the pages of the API reference and delete the pages of removed modules."""
    generated = pages()
    for path in OUTPUT.glob('*.md'):
        if path.name not in generated:
            path.unlink()
    for name, text in generated.items():
        (OUTPUT / name).write_text(text)
    print(f'{len(generated)} pages written in {OUTPUT}')


if __name__ == '__main__':
    main()
