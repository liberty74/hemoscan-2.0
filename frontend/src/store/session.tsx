import { createContext, useContext, useEffect, useState, type ReactNode } from "react";
import { api, resumeSession, tokens } from "../lib/api";
import type { UserOut } from "../lib/types";

interface SessionValue {
  user: UserOut | null;
  loading: boolean;
  can: (permission: string) => boolean;
  refresh: () => Promise<void>;
  signOut: () => void;
}

const SessionContext = createContext<SessionValue>({
  user: null,
  loading: true,
  can: () => false,
  refresh: async () => {},
  signOut: () => {},
});

export function SessionProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<UserOut | null>(null);
  const [loading, setLoading] = useState(true);

  const load = async () => {
    // Against a real backend the access token is in memory only, so after a
    // reload it comes back through the HttpOnly refresh cookie.
    if (!(await resumeSession())) {
      setUser(null);
      setLoading(false);
      return;
    }
    try {
      setUser(await api.me());
    } catch {
      tokens.clear();
      setUser(null);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void load();
  }, []);

  const value: SessionValue = {
    user,
    loading,
    // Navigation is built from the permission list the backend returns, not
    // from a hardcoded role check — so the two can never drift apart.
    can: (permission) => user?.permissions.includes(permission) ?? false,
    refresh: load,
    signOut: () => {
      // Best effort: revoke the server-side session, then forget the tokens
      // locally whatever the network says.
      void api.logout().catch(() => undefined);
      tokens.clear();
      setUser(null);
    },
  };

  return <SessionContext.Provider value={value}>{children}</SessionContext.Provider>;
}

// eslint-disable-next-line react-refresh/only-export-components
export const useSession = () => useContext(SessionContext);
