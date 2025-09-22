(function () {
  function findScrollableContainer() {
    const selectors = [
      '[data-testid="messages-container"]',
      '[data-testid="message-container"]',
      'main [class*="overflow-y-auto"]',
      'main div[role="log"]',
    ];
    for (const sel of selectors) {
      const el = document.querySelector(sel);
      if (el && el.scrollHeight > 0) return el;
    }
    const candidates = Array.from(document.querySelectorAll('div')).filter(
      (el) => el.scrollHeight > el.clientHeight
    );
    candidates.sort((a, b) => b.scrollHeight - a.scrollHeight);
    return candidates[0] || null;
  }

  function scrollToBottom(el) {
    try {
      el.scrollTo({ top: el.scrollHeight, behavior: 'smooth' });
    } catch (e) {
      el.scrollTop = el.scrollHeight;
    }
  }

  function attachObserver(container) {
    if (!container || container.__autoScrollObserver) return;
    scrollToBottom(container);
    const observer = new MutationObserver(() => scrollToBottom(container));
    observer.observe(container, { childList: true, subtree: true });
    container.__autoScrollObserver = observer;
  }

  function ensureAttached() {
    const container = findScrollableContainer();
    if (container) attachObserver(container);
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', ensureAttached);
  } else {
    ensureAttached();
  }

  const rootObserver = new MutationObserver(ensureAttached);
  rootObserver.observe(document.body, { childList: true, subtree: true });

  try {
    document.documentElement.style.scrollBehavior = 'smooth';
  } catch {}
})();


