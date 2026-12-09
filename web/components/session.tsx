"use client";

import { createContext, useCallback, useContext, useEffect, useState } from "react";
import { api, ApiError, Me, setCredential } from "@/lib/api";

interface SessionState {
  me: Me | null;
  loading: boolean;
  error: string | null;
  signIn: (credential: string) => Promise<boolean>;
  signOut: () => void;
  hasRole: (...roles: string[]) => boolean;
}

const SessionContext = createContext<SessionState | null>(null);

export function SessionProvider({ children }: { children: React.ReactNode }) {
  const [me, setMe] = useState<Me | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    try {
      setMe(await api.me());
      setError(null);
    } catch (e) {
      setMe(null);
      if (e instanceof ApiError && e.status !== 401) setError(e.message);
      if (!(e instanceof ApiError)) setError("Cannot reach the API. Is the backend running?");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  const signIn = async (credential: string) => {
    setCredential(credential.trim());
    try {
      setMe(await api.me());
      setError(null);
      return true;
    } catch (e) {
      setCredential(null);
      setError(e instanceof ApiError ? "That key or token was not accepted." : "Cannot reach the API.");
      return false;
    }
  };

  const signOut = () => {
    setCredential(null);
    setMe(null);
  };

  const hasRole = (...roles: string[]) =>
    !!me && (me.roles.includes("admin") || roles.some((r) => me.roles.includes(r)));

  return (
    <SessionContext.Provider value={{ me, loading, error, signIn, signOut, hasRole }}>
      {children}
    </SessionContext.Provider>
  );
}

export function useSession(): SessionState {
  const ctx = useContext(SessionContext);
  if (!ctx) throw new Error("useSession must be used inside SessionProvider");
  return ctx;
}

export function SignIn() {
  const { signIn, error } = useSession();
  const [value, setValue] = useState("");
  const [busy, setBusy] = useState(false);
  return (
    <div className="signin">
      <form
        className="signin-card"
        onSubmit={async (e) => {
          e.preventDefault();
          setBusy(true);
          await signIn(value);
          setBusy(false);
        }}
      >
        <div className="brand-mark">HR</div>
        <h1>HR Policy Assistant</h1>
        <p className="muted">Answers from approved policy documents, with sources you can check.</p>
        <label htmlFor="cred">API key or access token</label>
        <input
          id="cred"
          type="password"
          autoComplete="off"
          value={value}
          onChange={(e) => setValue(e.target.value)}
          placeholder="Paste your key"
        />
        {error && <p className="error-text">{error}</p>}
        <button className="primary" disabled={!value.trim() || busy}>
          {busy ? "Checking…" : "Sign in"}
        </button>
        <p className="hint">In development, use a key from API_KEYS in the backend .env.</p>
      </form>
    </div>
  );
}
