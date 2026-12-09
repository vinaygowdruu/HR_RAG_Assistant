"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useSession } from "./session";

export default function TopBar() {
  const { me, signOut, hasRole } = useSession();
  const path = usePathname();
  if (!me) return null;
  const link = (href: string, label: string) => (
    <Link href={href} className={path === href ? "nav-link active" : "nav-link"}>
      {label}
    </Link>
  );
  return (
    <header className="topbar">
      <div className="topbar-left">
        <span className="brand-mark small">HR</span>
        <span className="brand-name">Policy Assistant</span>
        <nav>
          {link("/", "Ask")}
          {hasRole("doc_admin", "hr_agent", "reviewer") && link("/admin", "Documents")}
          {hasRole("reviewer", "hr_agent") && link("/review", "Quality")}
        </nav>
      </div>
      <div className="topbar-right">
        <span className="muted">{me.user_id}</span>
        <button className="ghost" onClick={signOut}>
          Sign out
        </button>
      </div>
    </header>
  );
}
