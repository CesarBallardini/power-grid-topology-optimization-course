"""MkDocs hook: local Markdown copies of textbooks, linked from the chapters and readable in the site, locally only.

Some textbooks the chapters cite are kept as Markdown under ``books/`` (gitignored: in-copyright books that must
not be redistributed), converted from page scans. A chapter cites a part of one with a link in the ``book:``
scheme:

    [§6.6](book:ps/6.6) Newton–Raphson      a section (the heading ``## 6.6 ...``)
    [Ch. 4](book:ps/4)                      a chapter (the file cap-04.md)
    [Example 3.13](book:ps/ex3.13)          a worked example (the heading ``### Ejemplo 3.13 ...``)
    [Practice 9.1](book:as/pp9.1)           a practice problem (the heading ``### Problema de práctica 9.1``)

By default (CI, ``mike deploy``, ``make docs``) the hook writes the link text alone, so the published site shows
"§6.6" as plain text and no book is part of it.

With ``BOOKS=1`` (``BOOKS=1 make docs-serve``) and a book's folder present, the book becomes part of the site,
to read it and to review the conversion:

- its chapter files and images are added under ``_books/<book>/``, with an id on every numbered section,
  example and practice-problem heading, and each ``book:`` link points at its heading; a key that names no
  heading fails the build;
- the nav gets a "Local book copies" section with one entry per chapter;
- each page marker of the conversion (``<!-- scan page-200.pdf · p. 216 · cap. 5 -->``, 3 or 4 digits) becomes
  a link, "p. 216", to that page's PDF, added under ``_books/<book>/scans/``, to compare the text with the page;
- the book's solved examples, ``solutions/capNN/`` (``capNN.ipynb``, ``ejemplo_N_M.m``, ``practica_N_M.m``), are
  linked under each example and practice-problem heading: "Run in your browser" opens the chapter notebook in the
  local JupyterLite (built with ``LITE=1``; tools/notebook_hooks.py stages the notebooks under
  ``_books/<book>/``), and the Octave file is added to the site.

``BOOKS=1`` in GitHub Actions fails the build: never publish a site built with it.
"""

import logging
import os
import posixpath
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# book name in the links -> its title in the nav, the folder of its cap-*.md files and img/, of its scans and of
# its solved examples
BOOKS = {
    'ps': {
        'title': 'Glover & Sarma, Sistemas de potencia (ES)',
        'md': ROOT / 'books' / 'free' / 'ps' / 'md',
        'scans': ROOT / 'books' / 'free' / 'ps',
        'solutions': ROOT / 'books' / 'free' / 'ps' / 'solutions',
    },
    'as': {
        'title': 'Alexander & Sadiku, Fundamentos de circuitos eléctricos (ES)',
        'md': ROOT / 'books' / 'free' / 'as' / 'md',
        'scans': ROOT / 'books' / 'free' / 'as',
        'solutions': ROOT / 'books' / 'free' / 'as' / 'solutions',
    },
}
LITE_URL = 'lite/notebooks/index.html'  # tools/notebook_hooks.py LITE_DIR
LITE_LINK = re.compile(r'\[([^\]]+)\]\(lite:([^)\s]+)\)')
SITE_DIR = '_books'
NAV_TITLE = 'Local book copies'
LINK = re.compile(r'\[([^\]]+)\]\(book:([a-z0-9_-]+)/([^)\s]+)\)')
SECTION = re.compile(r'^## ((?:\d+|[A-G])\.\d+) ')
EXAMPLE = re.compile(r'^### Ejemplo ((?:\d+|[A-G])\.\d+)\b')
PRACTICE = re.compile(r'^### Problema de práctica ((?:\d+|[A-G])\.\d+)\b')
# each numbered heading: its pattern, id prefix, key prefix and the stem of its Octave file
NUMBERED = ((SECTION, 'sec', '', ''), (EXAMPLE, 'ex', 'ex', 'ejemplo'), (PRACTICE, 'pp', 'pp', 'practica'))
SCAN = re.compile(r'<!-- scan (page-\d{3,4}\.pdf) · p\. ([^·]+?) · cap\. \S+ -->')
TITLE = re.compile(r'^# (.+)$', re.MULTILINE)

log = logging.getLogger('mkdocs.hooks.book_links')
_state: dict = {'enabled': False, 'targets': {}}


def anchor(kind: str, number: str) -> str:
    """Return the heading id of a section, example or practice problem, e.g. 'sec-6-6' for section 6.6."""
    return f'{kind}-{number.replace(".", "-")}'


def solution_links(number: str, solutions: Path | None, name: str, md_name: str, stem: str = 'ejemplo') -> str:
    """The line under an example heading (``stem='practica'``: a practice problem) linking its solution, or ''.

    The notebook is the chapter's ``solutions/capNN/capNN.ipynb``; the link uses the ``lite:`` scheme, which
    on_page_markdown turns into a JupyterLite URL relative to the page.
    """
    if solutions is None:
        return ''
    chapter = md_name.removesuffix('.md').replace('-', '')  # cap-02.md -> cap02
    folder = solutions / chapter
    octave = f'{stem}_{number.replace(".", "_")}.m'
    links = []
    if (folder / f'{chapter}.ipynb').is_file():
        links.append(f'[Run in your browser](lite:{SITE_DIR}/{name}/{chapter}/{chapter}.ipynb)')
    if (folder / octave).is_file():
        links.append(f'[Octave: {octave}](solutions/{chapter}/{octave})')
    return ' · '.join(links)


def index_book(folder: Path, solutions: Path | None = None, name: str = 'ps') -> tuple[dict[str, str], dict[str, str]]:
    """Read a book's cap-*.md files.

    Returns the targets, key -> 'cap-06.md#sec-6-6', and each file's text as the site shows it: ids on the
    numbered headings, each scan marker turned into a link to the scan, scans/page-NNN.pdf, and under each
    solved example or practice problem (in ``solutions``) the links to its notebook and Octave file.
    """
    targets: dict[str, str] = {}
    texts: dict[str, str] = {}
    for path in sorted(folder.glob('cap-*.md')):
        chapter = path.stem.removeprefix('cap-').lstrip('0') or '0'
        if len(chapter) == 1 and chapter.isalpha():  # an appendix: cap-b.md -> B, like its examples (exB.1)
            chapter = chapter.upper()
        targets[chapter] = path.name
        lines = path.read_text(encoding='utf-8').splitlines()
        for i, line in enumerate(lines):
            for pattern, kind, prefix, stem in NUMBERED:
                m = pattern.match(line)
                if m:
                    targets.setdefault(prefix + m.group(1), f'{path.name}#{anchor(kind, m.group(1))}')
                    lines[i] = f'{line} {{ #{anchor(kind, m.group(1))} }}'
                    links = solution_links(m.group(1), solutions, name, path.name, stem) if stem else ''
                    if links:
                        lines[i] += f'\n\n{links}'
        text = '\n'.join(lines) + '\n'
        texts[path.name] = SCAN.sub(r'[p. \2](scans/\1 "scan \1")', text)
    return targets, texts


def chapter_title(text: str, file_name: str) -> str:
    """Return the chapter's first `# ` heading, or its file name when it has none."""
    m = TITLE.search(text)
    return m.group(1).strip() if m else file_name


def rewrite(markdown: str, page_uri: str, targets: dict[str, dict[str, str]] | None) -> str:
    """Replace every book: link with a link to its target, or with its text alone when targets is None."""

    def replace(m: re.Match) -> str:
        text, book, key = m.groups()
        if targets is None:
            return text
        if book not in targets or key not in targets[book]:
            from mkdocs.exceptions import PluginError

            raise PluginError(f"'{page_uri}' links to book:{book}/{key}, which names no chapter, section or example")
        target = f'{SITE_DIR}/{book}/{targets[book][key]}'
        return f'[{text}]({posixpath.relpath(target, posixpath.dirname(page_uri) or ".")})'

    return LINK.sub(replace, markdown)


def on_config(config):
    """Turn the local copies on with BOOKS=1, never in GitHub Actions."""
    enabled = os.environ.get('BOOKS') == '1'
    if enabled and os.environ.get('GITHUB_ACTIONS'):
        from mkdocs.exceptions import PluginError

        raise PluginError('BOOKS=1 adds in-copyright books to the site: never in GitHub Actions')
    _state['enabled'] = enabled
    _state['targets'] = {}
    config['extra'].pop('book_lite', None)
    if enabled:
        missing = [name for name, book in BOOKS.items() if not book['md'].is_dir()]
        if missing:
            log.info('BOOKS=1, but no local copy of %s: their links stay plain text', ', '.join(missing))
        # the books' solved-example notebooks, for tools/notebook_hooks.py to stage into the local JupyterLite
        config['extra']['book_lite'] = [
            {'root': book['solutions'], 'glob': 'cap*/*.ipynb', 'prefix': f'{SITE_DIR}/{name}/'}
            for name, book in BOOKS.items()
            if book['md'].is_dir() and book['solutions'].is_dir()
        ]
    return config


def on_files(files, config):
    """With BOOKS=1, add each local book under _books/<book>/, and to the nav.

    A book brings its chapters, images, scans and Octave solutions.
    """
    if not _state['enabled']:
        return files
    from mkdocs.structure.files import File

    sections = []
    for name, book in BOOKS.items():
        if not book['md'].is_dir():
            continue
        solutions = book['solutions'] if book['solutions'].is_dir() else None
        targets, texts = index_book(book['md'], solutions, name)
        for octave in sorted(solutions.glob('cap*/*.m')) if solutions else []:
            uri = f'{SITE_DIR}/{name}/solutions/{octave.parent.name}/{octave.name}'
            files.append(File.generated(config, uri, abs_src_path=str(octave)))
        _state['targets'][name] = targets
        chapters = []
        for file_name, text in texts.items():
            uri = f'{SITE_DIR}/{name}/{file_name}'
            files.append(File.generated(config, uri, content=text))
            chapters.append({chapter_title(text, file_name): uri})
        sections.append({book['title']: chapters})
        for image in sorted((book['md'] / 'img').glob('*')):
            files.append(File.generated(config, f'{SITE_DIR}/{name}/img/{image.name}', abs_src_path=str(image)))
        for scan in sorted(book['scans'].glob('page-*.pdf')):
            files.append(File.generated(config, f'{SITE_DIR}/{name}/scans/{scan.name}', abs_src_path=str(scan)))
    nav = config['nav']
    if sections and nav is not None and not any(isinstance(item, dict) and NAV_TITLE in item for item in nav):
        nav.append({NAV_TITLE: sections})
    return files


def on_page_markdown(markdown, page, config, files):
    """Rewrite the page's book: links: to the book's headings with BOOKS=1, to their text otherwise."""
    targets = _state['targets']
    if not _state['enabled']:
        return rewrite(markdown, page.file.src_uri, None)
    # a book without a local copy: its links become plain text; the others must resolve
    plain = {m.group(2) for m in LINK.finditer(markdown)} - targets.keys()
    for book in plain:
        markdown = re.sub(rf'\[([^\]]+)\]\(book:{re.escape(book)}/[^)\s]+\)', r'\1', markdown)
    markdown = lite_links(markdown, page.url)
    return rewrite(markdown, page.file.src_uri, targets)


def lite_links(markdown: str, page_url: str) -> str:
    """Turn each [text](lite:path/to/x.ipynb) into an HTML link that opens it in the site's JupyterLite.

    Raw HTML, because the JupyterLite site is not a page MkDocs knows (it is built after the pages).
    """
    from mkdocs.utils import get_relative_url

    def replace(m: re.Match) -> str:
        url = get_relative_url(LITE_URL, page_url) + f'?path={m.group(2)}'
        return f'<a href="{url}" target="_blank">{m.group(1)}</a>'

    return LITE_LINK.sub(replace, markdown)
