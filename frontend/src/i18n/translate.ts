/**
 * Kazakh interface (plan §14.6).
 *
 * The interface is written in Russian. When Kazakh is chosen, this layer
 * replaces every Russian phrase on screen with its entry in `kk.json`: text
 * nodes as React renders them (a JSX sentence split by `{value}` arrives as
 * several nodes, and the dictionary is keyed the same way — see
 * scripts/extract-ru.mjs) and the user-facing attributes. A phrase without an
 * entry stays in Russian rather than being guessed.
 *
 * Nothing here touches data: codes, hashes, identifiers and anything inside
 * `code`, `pre`, inputs or `[data-no-translate]` are left as they are.
 * Switching language reloads the page, so Russian never runs this code.
 */

import kk from "./kk.json";

export type Lang = "ru" | "kk";

const KEY = "hemoscan.lang";
const DICT = kk as Record<string, string>;
const CYRILLIC = /[А-Яа-яЁё]/;
const ATTRIBUTES = ["placeholder", "title", "aria-label", "alt"] as const;
const SKIP = new Set(["CODE", "PRE", "SCRIPT", "STYLE", "TEXTAREA", "INPUT", "SELECT"]);

export function getLang(): Lang {
  try {
    return localStorage.getItem(KEY) === "kk" ? "kk" : "ru";
  } catch {
    return "ru";
  }
}

export function setLang(lang: Lang): void {
  try {
    localStorage.setItem(KEY, lang);
  } catch {
    /* private mode: the choice lasts for this page only */
  }
  window.location.reload();
}

/** Kazakh for one phrase (whitespace-normalised), or null if unknown. */
function lookup(key: string): string | null {
  const hit = DICT[key];
  if (hit !== undefined) return hit;
  // A template like `${n} мин назад` or `Образец ${id} · пациент ${p}` reaches the
  // DOM as one node: translate the word pieces around numbers and identifiers.
  const pieces = key.split(/([A-Za-z0-9][\w.:,%/+#()-]*)/);
  if (pieces.length > 1) {
    let changed = false;
    const out = pieces.map((piece) => {
      if (!CYRILLIC.test(piece)) return piece;
      const inner = piece.trim();
      const t = DICT[inner];
      if (t === undefined) return null;
      changed = true;
      return piece.replace(inner, t);
    });
    if (changed && !out.some((p) => p === null)) return out.join("");
  }
  return null;
}

/** Kazakh for one text, keeping its surrounding whitespace; null if any part is unknown. */
export function translatePhrase(raw: string): string | null {
  if (!CYRILLIC.test(raw)) return null;
  const key = raw.replace(/\s+/g, " ").trim();
  const lead = /^\s*/.exec(raw)?.[0] ?? "";
  const trail = /\s*$/.exec(raw)?.[0] ?? "";
  const whole = lookup(key);
  if (whole !== null) return lead + whole + trail;
  // Two dictionary sentences joined at runtime ("hint + format") arrive as one node.
  const sentences = key.split(/(?<=[.!?…])\s+/);
  if (sentences.length > 1) {
    const parts = sentences.map((sentence) => (CYRILLIC.test(sentence) ? lookup(sentence) : sentence));
    if (!parts.some((p) => p === null)) return lead + parts.join(" ") + trail;
  }
  return null;
}

function skipped(element: Element | null): boolean {
  for (let el = element; el; el = el.parentElement) {
    if (SKIP.has(el.tagName) || el.hasAttribute("data-no-translate") || (el as HTMLElement).isContentEditable) return true;
  }
  return false;
}

function translateText(node: Text): void {
  if (skipped(node.parentElement)) return;
  const next = translatePhrase(node.nodeValue ?? "");
  if (next !== null && next !== node.nodeValue) node.nodeValue = next;
}

function translateAttributes(element: Element): void {
  if (skipped(element)) return;
  for (const name of ATTRIBUTES) {
    const value = element.getAttribute(name);
    if (!value) continue;
    const next = translatePhrase(value);
    if (next !== null && next !== value) element.setAttribute(name, next);
  }
}

function translateTree(root: Node): void {
  if (root.nodeType === Node.TEXT_NODE) {
    translateText(root as Text);
    return;
  }
  if (root.nodeType !== Node.ELEMENT_NODE) return;
  translateAttributes(root as Element);
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT | NodeFilter.SHOW_ELEMENT);
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    if (node.nodeType === Node.TEXT_NODE) translateText(node as Text);
    else translateAttributes(node as Element);
  }
}

export function startTranslator(): void {
  if (getLang() !== "kk" || typeof MutationObserver === "undefined") return;
  document.documentElement.lang = "kk";
  const translateTitle = () => {
    const next = translatePhrase(document.title);
    if (next) document.title = next;
  };
  translateTree(document.body);
  translateTitle();
  new MutationObserver((mutations) => {
    for (const m of mutations) {
      if (m.type === "characterData") translateText(m.target as Text);
      else if (m.type === "attributes") translateAttributes(m.target as Element);
      else m.addedNodes.forEach(translateTree);
    }
    translateTitle();
  }).observe(document.body, {
    subtree: true,
    childList: true,
    characterData: true,
    attributes: true,
    attributeFilter: [...ATTRIBUTES],
  });
}
