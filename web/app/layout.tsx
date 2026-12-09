import type { Metadata } from "next";
import "./globals.css";
import { SessionProvider } from "@/components/session";
import TopBar from "@/components/TopBar";

export const metadata: Metadata = {
  title: "HR Policy Assistant",
  description: "Answers to HR policy questions, grounded in approved policy documents.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>
        <SessionProvider>
          <TopBar />
          <main className="main">{children}</main>
        </SessionProvider>
      </body>
    </html>
  );
}
