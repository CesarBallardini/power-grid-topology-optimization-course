// Two header buttons that hide or show the page's sides: the left one the navigation sidebar, the right one the
// table of contents. Hiding a side gives its width to the text. The choice is kept in localStorage, so it holds
// on every page and every version of the book (mike's versions share one origin).
//
// Material shows the navigation sidebar from 76.25em and the table of contents from 60em; below those widths each
// side is already a drawer, so docs/stylesheets/sidebar-toggle.css shows each button only where its side exists.
(function () {
  'use strict';

  const SIDES = {
    left: {
      sidebar: '.md-sidebar--primary',
      name: 'navigation',
      key: 'pgto-hide-left',
      // page-layout-sidebar-left, Material Design Icons (Apache 2.0), as shipped with mkdocs-material
      path: 'M6 2h12a2 2 0 0 1 2 2v16a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2m0 6v8h4V8z',
    },
    right: {
      sidebar: '.md-sidebar--secondary',
      name: 'table of contents',
      key: 'pgto-hide-right',
      // page-layout-sidebar-right
      path: 'M6 2h12a2 2 0 0 1 2 2v16a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2m8 6v8h4V8z',
    },
  };

  function stored(key) {
    try {
      return window.localStorage.getItem(key) === '1';
    } catch (e) {
      return false; // storage blocked: every page starts with both sides shown
    }
  }

  function store(key, hidden) {
    try {
      window.localStorage.setItem(key, hidden ? '1' : '0');
    } catch (e) {
      // storage blocked: the choice lasts until the next page
    }
  }

  function apply(side, hidden, button) {
    document.body.classList.toggle(`pgto-hide-${side}`, hidden);
    if (button) {
      const action = hidden ? 'Show' : 'Hide';
      button.title = `${action} the ${SIDES[side].name}`;
      button.setAttribute('aria-label', button.title);
      button.setAttribute('aria-pressed', String(hidden));
    }
  }

  function makeButton(side) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = `md-header__button md-icon pgto-sidebar-toggle pgto-sidebar-toggle--${side}`;
    button.innerHTML = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" aria-hidden="true"><path d="${SIDES[side].path}"/></svg>`;
    button.addEventListener('click', () => {
      const hidden = !document.body.classList.contains(`pgto-hide-${side}`);
      store(SIDES[side].key, hidden);
      apply(side, hidden, button);
    });
    return button;
  }

  function hasContent(selector) {
    const sidebar = document.querySelector(selector);
    return Boolean(sidebar && !sidebar.hidden && sidebar.querySelector('.md-nav__link'));
  }

  function init() {
    const header = document.querySelector('.md-header__inner');
    if (!header || header.querySelector('.pgto-sidebar-toggle')) return;

    const left = makeButton('left');
    header.insertBefore(left, header.querySelector('.md-header__title'));

    const right = makeButton('right');
    // just left of the light/dark switch; without it, left of the search button
    const anchor = header.querySelector('.md-header__option') || header.querySelector('label[for="__search"]');
    header.insertBefore(right, anchor);

    for (const [side, button] of [['left', left], ['right', right]]) {
      // a page without a table of contents (or a navigation) gets no button for it
      button.hidden = !hasContent(SIDES[side].sidebar);
      apply(side, stored(SIDES[side].key), button);
    }
  }

  // mkdocs loads extra_javascript at the end of <body>, so the header and the sidebars are already parsed: setting
  // the classes now, before the first paint, keeps a hidden side from flashing on each page load.
  if (document.querySelector('.md-header__inner')) {
    init();
  } else {
    document.addEventListener('DOMContentLoaded', init);
  }
})();
