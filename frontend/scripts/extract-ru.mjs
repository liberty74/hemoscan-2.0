/**
 * Every Russian phrase the interface can show, as the browser will see it.
 *
 *   node scripts/extract-ru.mjs                 -> src/i18n/ru-phrases.json (sorted, unique)
 *   node scripts/extract-ru.mjs --check         -> coverage; exit 1 if status wording is untranslated
 *   node scripts/extract-ru.mjs --check --list  -> also print every untranslated phrase
 *   node scripts/extract-ru.mjs --check --strict -> exit 1 on any untranslated phrase (CI)
 *
 * Phrases come from the TypeScript parser: string literals, template-literal
 * pieces and JSX text. JSX text is split at `{expressions}` exactly as React
 * splits it into text nodes, so a dictionary entry matches what the DOM
 * translator (src/i18n/translate.ts) actually receives.
 */

import { readdirSync, readFileSync, writeFileSync, existsSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import ts from "typescript";

const root = join(dirname(fileURLToPath(import.meta.url)), "..", "src");
const CYR = /[А-Яа-яЁё]/;
// demo data is shown on the demo site, so it is interface text too
const SKIP_FILES = new Set();

function walk(dir, pattern = /\.tsx?$/) {
  return readdirSync(dir, { withFileTypes: true }).flatMap((e) => {
    const p = join(dir, e.name);
    if (e.isDirectory()) return e.name === "i18n" ? [] : walk(p, pattern);
    return pattern.test(e.name) && !SKIP_FILES.has(e.name) ? [p] : [];
  });
}

/** Russian strings inside JSON data the pages render (model cards, demo cases). */
function jsonPhrases(file) {
  const out = new Set();
  const visit = (v) => {
    if (typeof v === "string") {
      const t = normalise(v);
      if (CYR.test(t)) out.add(t);
    } else if (Array.isArray(v)) v.forEach(visit);
    else if (v && typeof v === "object") Object.values(v).forEach(visit);
  };
  visit(JSON.parse(readFileSync(file, "utf8")));
  return out;
}
const DATA_FILES = [...walk(root, /\.json$/), ...walk(join(root, "..", "public", "demo"), /\.json$/)];

export function normalise(text) {
  return text.replace(/\s+/g, " ").trim();
}

export function phrasesOf(file) {
  const source = ts.createSourceFile(file, readFileSync(file, "utf8"), ts.ScriptTarget.Latest, true,
    file.endsWith(".tsx") ? ts.ScriptKind.TSX : ts.ScriptKind.TS);
  const out = new Set();
  const add = (text) => {
    const t = normalise(text);
    if (CYR.test(t)) out.add(t);
  };
  const visit = (node) => {
    if (ts.isStringLiteral(node) || ts.isNoSubstitutionTemplateLiteral(node)) {
      if (!ts.isImportDeclaration(node.parent) && !ts.isExportDeclaration(node.parent)) add(node.text);
    } else if (ts.isTemplateExpression(node)) {
      add(node.head.text);
      for (const span of node.templateSpans) add(span.literal.text);
    } else if (ts.isJsxText(node)) {
      // the browser shows "&", not "&amp;"
      add(node.text.replace(/&amp;/g, "&").replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&quot;/g, '"').replace(/&nbsp;/g, " "));
    }
    ts.forEachChild(node, visit);
  };
  visit(source);
  return out;
}

const all = new Set();
for (const file of walk(root)) for (const p of phrasesOf(file)) all.add(p);
for (const file of DATA_FILES) for (const p of jsonPhrases(file)) all.add(p);
const phrases = [...all].sort((a, b) => a.localeCompare(b, "ru"));

if (process.argv.includes("--check")) {
  const kkPath = join(root, "i18n", "kk.json");
  const kk = existsSync(kkPath) ? JSON.parse(readFileSync(kkPath, "utf8")) : {};
  const missing = phrases.filter((p) => !(p in kk));
  const critical = [...phrasesOf(join(root, "lib", "consensus.ts"))].filter((p) => !(p in kk));
  console.log(`Kazakh: ${phrases.length - missing.length}/${phrases.length} phrases translated.`);
  if (process.argv.includes("--list")) console.log(missing.join("\n"));
  if (critical.length) {
    console.log("Untranslated status wording (must be complete):\n  " + critical.join("\n  "));
    process.exit(1);
  }
  if (process.argv.includes("--strict") && missing.length) {
    console.log(`${missing.length} phrase(s) need a Kazakh entry in src/i18n/kk.json (run with --list).`);
    process.exit(1);
  }
} else {
  writeFileSync(join(root, "i18n", "ru-phrases.json"), JSON.stringify(phrases, null, 1) + "\n");
  console.log(`${phrases.length} phrases -> src/i18n/ru-phrases.json`);
}
