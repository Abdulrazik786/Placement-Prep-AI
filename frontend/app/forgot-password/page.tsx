"use client";

import { FormEvent, useState } from "react";
import Link from "next/link";
import { requestPasswordReset } from "@/lib/api";

export default function ForgotPasswordPage() {
  const [email, setEmail] = useState("");
  const [message, setMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  async function handleSubmit(event: FormEvent) {
    event.preventDefault();
    setError(null);
    setMessage(null);
    setLoading(true);
    try {
      const result = await requestPasswordReset(email);
      setMessage(result.message);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not send the reset link. Please try again.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="flex min-h-screen items-center justify-center bg-[#F6F8FB] px-5 py-10">
      <section className="w-full max-w-[440px] rounded-2xl border border-[#E5E7EB] bg-white p-7 shadow-sm sm:p-9">
        <p className="mb-2 text-xs font-bold uppercase tracking-[0.16em] text-[#6B7280]">Placement Prep</p>
        <h1 className="text-2xl font-bold text-[#14213D]">Forgot your password?</h1>
        <p className="mt-2 text-sm leading-6 text-[#6B7280]">Enter your account email and we’ll send a secure reset link if an account exists.</p>
        <form onSubmit={handleSubmit} className="mt-6">
          <label htmlFor="email" className="mb-2 block text-xs font-semibold text-[#495057]">Email address</label>
          <input id="email" type="email" required autoComplete="email" value={email} onChange={(event) => setEmail(event.target.value)} className="w-full rounded-xl border border-[#E5E7EB] px-3.5 py-3 text-sm text-[#14213D] outline-none focus:border-[#14213D] focus:ring-2 focus:ring-[#14213D]/10" placeholder="you@college.edu" />
          {message && <p role="status" className="mt-4 rounded-xl bg-[#EAF7F4] px-4 py-3 text-sm leading-5 text-[#277F73]">{message}</p>}
          {error && <p role="alert" className="mt-4 rounded-xl bg-[#FDECEE] px-4 py-3 text-sm leading-5 text-[#A61B29]">{error}</p>}
          <button disabled={loading} className="mt-5 w-full rounded-xl bg-[#14213D] px-5 py-3.5 text-sm font-semibold text-white hover:bg-[#1E3157] disabled:opacity-50">{loading ? "Sending..." : "Send reset link"}</button>
        </form>
        <Link href="/login" className="mt-5 block text-center text-sm font-semibold text-[#14213D] hover:underline">Back to sign in</Link>
      </section>
    </main>
  );
}
