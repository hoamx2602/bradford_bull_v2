// Mock sign-in for demos. Nothing is sent anywhere: the password is checked in the
// browser against a fixed demo value (visible in the page source, so it protects
// nothing) and only a display name is stored in localStorage. Replace with real auth later.
export const DEMO_PASSWORD = 'Bradford2026'

export interface Account { name: string; email: string }

const KEY = 'logolens.account'

export function getAccount(): Account | null {
  if (typeof window === 'undefined') return null
  try { return JSON.parse(window.localStorage.getItem(KEY) ?? 'null') } catch { return null }
}
export function signIn(email: string): Account {
  const name = email.split('@')[0].replace(/[._-]+/g, ' ').replace(/\b\w/g, c => c.toUpperCase()) || 'Demo user'
  const a = { name, email }
  window.localStorage.setItem(KEY, JSON.stringify(a))
  return a
}
export function signOut() { window.localStorage.removeItem(KEY) }
