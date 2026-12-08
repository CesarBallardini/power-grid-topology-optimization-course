"""Tests for tools/book_links.py: the book index, link rewriting, and the plain-text default."""

import re
from pathlib import Path

import pytest
from mkdocs.exceptions import PluginError

import book_links as bl

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / 'docs'


@pytest.fixture
def book(tmp_path: Path) -> Path:
    (tmp_path / 'img').mkdir()
    (tmp_path / 'img' / 'page-034-fig-2-1.png').write_bytes(b'png')
    (tmp_path / 'cap-02.md').write_text(
        '<!-- scan page-034.pdf · p. 25 · cap. 2 -->\n\n# 2 Fundamentos\n\n## Caso de estudio\n\n'
        '## 2.1 Fasores\n\nTexto que sigue <!-- scan page-035.pdf · p. 26 · cap. 2 --> en otra página.\n\n'
        '### Ejemplo 2.1 — Fasores\n\n## 2.10 Otra sección\n',
        encoding='utf-8',
    )
    (tmp_path / 'cap-a.md').write_text('# Apéndice\n', encoding='utf-8')
    return tmp_path


def test_index_book_targets(book):
    targets, _ = bl.index_book(book)
    assert targets == {
        '2': 'cap-02.md',
        '2.1': 'cap-02.md#sec-2-1',
        'ex2.1': 'cap-02.md#ex-2-1',
        '2.10': 'cap-02.md#sec-2-10',
        'A': 'cap-a.md',
    }


def test_index_book_adds_heading_ids(book):
    _, texts = bl.index_book(book)
    text = texts['cap-02.md']
    assert '## 2.1 Fasores { #sec-2-1 }' in text
    assert '### Ejemplo 2.1 — Fasores { #ex-2-1 }' in text
    assert '## Caso de estudio\n' in text  # unnumbered headings keep their default id


def test_index_book_links_the_scans(book):
    _, texts = bl.index_book(book)
    text = texts['cap-02.md']
    assert text.startswith('[p. 25](scans/page-034.pdf "scan page-034.pdf")\n')
    assert 'que sigue [p. 26](scans/page-035.pdf "scan page-035.pdf") en otra' in text
    assert '<!-- scan' not in text


def test_chapter_title(book):
    _, texts = bl.index_book(book)
    assert bl.chapter_title(texts['cap-02.md'], 'cap-02.md') == '2 Fundamentos'
    assert bl.chapter_title(texts['cap-a.md'], 'cap-a.md') == 'Apéndice'
    assert bl.chapter_title('no heading\n', 'cap-x.md') == 'cap-x.md'


def test_rewrite_without_books_keeps_the_text():
    md = 'See [§2.1](book:ps/2.1) phasors and [Ch. 2](book:ps/2); [other](../x.md).'
    assert bl.rewrite(md, 'part-2-circuits/ch09/index.md', None) == 'See §2.1 phasors and Ch. 2; [other](../x.md).'


def test_rewrite_with_books_links_relative_to_the_page(book):
    targets, _ = bl.index_book(book)
    md = '[§2.1](book:ps/2.1) and [Example 2.1](book:ps/ex2.1)'
    out = bl.rewrite(md, 'part-2-circuits/ch09-ac/index.md', {'ps': targets})
    assert out == '[§2.1](../../_books/ps/cap-02.md#sec-2-1) and [Example 2.1](../../_books/ps/cap-02.md#ex-2-1)'


def test_rewrite_unknown_key_fails(book):
    targets, _ = bl.index_book(book)
    with pytest.raises(PluginError, match='book:ps/2.9'):
        bl.rewrite('[§2.9](book:ps/2.9)', 'index.md', {'ps': targets})


def test_books_1_refused_in_github_actions(monkeypatch):
    monkeypatch.setenv('BOOKS', '1')
    monkeypatch.setenv('GITHUB_ACTIONS', 'true')
    with pytest.raises(PluginError, match='never in GitHub Actions'):
        bl.on_config({})


def test_chapter_links_resolve_in_the_local_copy():
    """Every book: link in the chapters names a heading of the local copy (skipped without the copy)."""
    folders = {name: book['md'] for name, book in bl.BOOKS.items() if book['md'].is_dir()}
    if not folders:
        pytest.skip('no local copy of any book in books/')
    targets = {name: bl.index_book(folder)[0] for name, folder in folders.items()}
    bad = [
        f'{page.relative_to(ROOT)}: book:{m.group(2)}/{m.group(3)}'
        for page in DOCS.rglob('*.md')
        for m in bl.LINK.finditer(page.read_text(encoding='utf-8'))
        if m.group(2) in targets and m.group(3) not in targets[m.group(2)]
    ]
    assert not bad


def test_link_pattern_matches_only_the_book_scheme():
    assert not bl.LINK.search('[a](https://example.org/book:ps/2.1)')
    assert re.fullmatch(bl.LINK, '[§4.9–4.11](book:ps/4.9)')


def test_solution_links_under_solved_examples(book, tmp_path_factory):
    solutions = tmp_path_factory.mktemp('solutions')
    (solutions / 'cap02').mkdir()
    (solutions / 'cap02' / 'cap02.ipynb').write_text('{}', encoding='utf-8')
    (solutions / 'cap02' / 'ejemplo_2_1.m').write_text('', encoding='utf-8')
    _, texts = bl.index_book(book, solutions, 'ps')
    assert (
        '### Ejemplo 2.1 — Fasores { #ex-2-1 }\n\n'
        '[Run in your browser](lite:_books/ps/cap02/cap02.ipynb) · '
        '[Octave: ejemplo_2_1.m](solutions/cap02/ejemplo_2_1.m)'
    ) in texts['cap-02.md']
    assert 'lite:' not in texts['cap-a.md']


def test_solution_links_only_for_what_exists(tmp_path):
    assert bl.solution_links('2.1', None, 'ps', 'cap-02.md') == ''
    assert bl.solution_links('2.1', tmp_path, 'ps', 'cap-02.md') == ''
    (tmp_path / 'cap02').mkdir()
    (tmp_path / 'cap02' / 'ejemplo_2_1.m').write_text('', encoding='utf-8')
    octave = '[Octave: ejemplo_2_1.m](solutions/cap02/ejemplo_2_1.m)'
    assert bl.solution_links('2.1', tmp_path, 'ps', 'cap-02.md') == octave


@pytest.fixture
def circuits(tmp_path: Path) -> Path:
    """A book with 4-digit page markers, practice problems and an appendix example."""
    (tmp_path / 'cap-09.md').write_text(
        '<!-- scan page-0400.pdf · p. 372 · cap. 9 -->\n\n# 9 Senoides y fasores\n\n## 9.3 Fasores\n\n'
        '### Ejemplo 9.1\n\nTexto.\n\n### Problema de práctica 9.1\n\n**Respuesta:** 12 V.\n',
        encoding='utf-8',
    )
    (tmp_path / 'cap-b.md').write_text(
        '# Apéndice B Números complejos\n\n## B.2 Operaciones matemáticas\n\n### Ejemplo B.1\n', encoding='utf-8'
    )
    return tmp_path


def test_practice_problems_and_appendix_examples_are_targets(circuits):
    targets, texts = bl.index_book(circuits, name='as')
    assert targets['pp9.1'] == 'cap-09.md#pp-9-1'
    assert targets['ex9.1'] == 'cap-09.md#ex-9-1'
    assert targets['exB.1'] == 'cap-b.md#ex-B-1'
    assert '### Problema de práctica 9.1 { #pp-9-1 }' in texts['cap-09.md']


def test_appendix_chapter_and_section_keys_are_upper_case(circuits):
    targets, texts = bl.index_book(circuits, name='as')
    assert targets['B'] == 'cap-b.md'
    assert targets['B.2'] == 'cap-b.md#sec-B-2'
    assert '## B.2 Operaciones matemáticas { #sec-B-2 }' in texts['cap-b.md']


def test_four_digit_page_markers_link_their_pdf(circuits):
    _, texts = bl.index_book(circuits, name='as')
    assert texts['cap-09.md'].startswith('[p. 372](scans/page-0400.pdf "scan page-0400.pdf")\n')


def test_solution_links_under_practice_problems(circuits, tmp_path_factory):
    solutions = tmp_path_factory.mktemp('solutions')
    (solutions / 'cap09').mkdir()
    (solutions / 'cap09' / 'cap09.ipynb').write_text('{}', encoding='utf-8')
    (solutions / 'cap09' / 'practica_9_1.m').write_text('', encoding='utf-8')
    _, texts = bl.index_book(circuits, solutions, 'as')
    assert (
        '### Problema de práctica 9.1 { #pp-9-1 }\n\n'
        '[Run in your browser](lite:_books/as/cap09/cap09.ipynb) · '
        '[Octave: practica_9_1.m](solutions/cap09/practica_9_1.m)'
    ) in texts['cap-09.md']
    # the example has the notebook but no Octave file of its own
    example = '### Ejemplo 9.1 { #ex-9-1 }\n\n[Run in your browser](lite:_books/as/cap09/cap09.ipynb)\n'
    assert example in texts['cap-09.md']


def test_lite_links_are_relative_to_the_page():
    md = 'x [Run](lite:_books/ps/cap02/cap02.ipynb) y'
    out = bl.lite_links(md, '_books/ps/cap-02/')
    assert out == (
        'x <a href="../../../lite/notebooks/index.html?path=_books/ps/cap02/cap02.ipynb" target="_blank">Run</a> y'
    )
