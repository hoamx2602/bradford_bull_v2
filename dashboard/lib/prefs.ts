// Display preference: show sponsor value as shares (%) only, with no money.
// Kept in localStorage; every component that reads it re-renders on change.
import { useSyncExternalStore } from 'react'

const KEY = 'logolens.shareOnly'
const EVENT = 'logolens:prefs'

export function setShareOnly(on: boolean) {
  window.localStorage.setItem(KEY, on ? '1' : '0')
  window.dispatchEvent(new Event(EVENT))
}

const subscribe = (cb: () => void) => {
  window.addEventListener(EVENT, cb)
  window.addEventListener('storage', cb)
  return () => { window.removeEventListener(EVENT, cb); window.removeEventListener('storage', cb) }
}

export function useShareOnly(): boolean {
  return useSyncExternalStore(subscribe, () => window.localStorage.getItem(KEY) === '1', () => false)
}

/** `part` as a percentage of `total`, one decimal. */
export const pct = (part: number, total: number) => (total ? `${((100 * part) / total).toFixed(1)}%` : '—')
