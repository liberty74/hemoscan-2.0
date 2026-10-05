/// <reference types="vite/client" />

interface ImportMetaEnv {
  readonly VITE_API_BASE_URL?: string;
  readonly VITE_USE_MOCKS?: string;
  readonly VITE_JURY_DEMO_ROLE_SHORTCUTS?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
