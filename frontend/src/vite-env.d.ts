/// <reference types="vite/client" />

interface ImportMetaEnv {
  readonly VITE_API_BASE_URL?: string;
  readonly VITE_USE_MOCKS?: string;
  readonly VITE_JURY_DEMO_ROLE_SHORTCUTS?: string;
  /** CyberDeck API origins allowed by the production CSP, comma-separated. */
  readonly VITE_DECK_ORIGINS?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
