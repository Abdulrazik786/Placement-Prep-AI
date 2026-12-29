"use client";

import { FormEvent, Suspense, useState } from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { resetPassword } from "@/lib/api";

function ResetPasswordForm() {
  const token = useSearchParams().get("token") ?? "";
  const [password, setPassword] = useState("");
  const [confirmation, setConfirmation] = useState("");
  const [message, setMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  async function handleSubmit(event: FormEvent) {
    event.preventDefault();
    setError(null);
    setMessage(null);
    if (!token) { setError("This reset link is missing its token. Request a new link."); return; }
    if (password !== confirmation) { setError("The passwords do not match."); return; }
    if (!/^(?=.{12,})(?=.*[a-z])(?=.*[A-Z])(?=.*\d)(?=.*[^A-Za-z0-9]).*$/.test(password) || new TextEncoder().encode(password).length > 72) {
      setError("Use at least 12 characters with uppercase and lowercase letters, a number, and a symbol. Keep it within 72 UTF-8 bytes.");
      return;
    }
    setLoading(true);
    try {
      const result = await resetPassword(token, password);
      setMessage(result.message);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not reset your password. Request a new link and try again.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="flex min-h-screen items-center justify-center bg-[#F6F8FB] px-5 py-10">
      <section className="w-full max-w-[440px] rounded-2xl border border-[#E5E7EB] bg-white p-7 shadow-sm sm:p-9">
        <p className="mb-2 text-xs font-bold uppercase tracking-[0.16em] text-[#6B7280]">Placement Prep</p>
        <h1 className="text-2xl font-bold text-[#14213D]">Choose a new password</h1>
        <p className="mt-2 text-sm leading-6 text-[#6B7280]">Your reset link expires after 30 minutes and works once.</p>
        <form onSubmit={handleSubmit} className="mt-6 space-y-4">
          <div><label htmlFor="password" className="mb-2 block text-xs font-semibold text-[#495057]">New password</label><input id="password" type="password" required autoComplete="new-password" value={password} onChange={(event) => setPassword(event.target.value)} className="w-full rounded-xl border border-[#E5E7EB] px-3.5 py-3 text-sm text-[#14213D] outline-none focus:border-[#14213D] focus:ring-2 focus:ring-[#14213D]/10" /></div>
          <div><label htmlFor="confirmation" className="mb-2 block text-xs font-semibold text-[#495057]">Confirm new password</label><input id="confirmation" type="password" required autoComplete="new-password" value={confirmation} onChange={(event) => setConfirmation(event.target.value)} className="w-full rounded-xl border border-[#E5E7EB] px-3.5 py-3 text-sm text-[#14213D] outline-none focus:border-[#14213D] focus:ring-2 focus:ring-[#14213D]/10" /></div>
          <p className="text-xs leading-5 text-[#6B7280]">Use 12 or more characters with uppercase and lowercase letters, a number, and a symbol.</p>
          {message && <p role="status" className="rounded-xl bg-[#EAF7F4] px-4 py-3 text-sm leading-5 text-[#277F73]">{message}</p>}
          {error && <p role="alert" className="rounded-xl bg-[#FDECEE] px-4 py-3 text-sm leading-5 text-[#A61B29]">{error}</p>}
          {message ? <Link href="/login" className="block w-full rounded-xl bg-[#14213D] px-5 py-3.5 text-center text-sm font-semibold text-white hover:bg-[#1E3157]">Return to sign in</Link> : <button disabled={loading} className="w-full rounded-xl bg-[#14213D] px-5 py-3.5 text-sm font-semibold text-white hover:bg-[#1E3157] disabled:opacity-50">{loading ? "Updating..." : "Reset password"}</button>}
        </form>
        {!message && <Link href="/login" className="mt-5 block text-center text-sm font-semibold text-[#14213D] hover:underline">Back to sign in</Link>}
      </section>
    </main>
  );
}

export default function ResetPasswordPage() {
  return <Suspense fallback={<main className="flex min-h-screen items-center justify-center bg-[#F6F8FB] text-sm text-[#6B7280]">Loading reset form...</main>}><ResetPasswordForm /></Suspense>;
}
