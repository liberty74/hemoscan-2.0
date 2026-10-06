import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import { startTranslator } from "./i18n/translate";
import "./styles/theme.css";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);

// Kazakh interface: replaces Russian phrases on screen when chosen (no-op in Russian).
startTranslator();
