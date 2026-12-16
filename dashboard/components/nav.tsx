'use client'

import Link from 'next/link'
import { usePathname, useRouter } from 'next/navigation'
import { useEffect, useRef, useState } from 'react'
import { getAccount, signOut, type Account } from '@/lib/auth'

const LINKS = [
  { href: '/dashboard', label: 'Dashboard' },
  { href: '/', label: 'New Analysis' },
  { href: '/team-refs', label: 'Team Refs' },
  { href: '/kit-setup', label: 'Kit Setup' },
  { href: '/registry', label: 'Registry' },
  { href: '/settings', label: 'Settings' },
]

export default function Nav({ right }: { right?: React.ReactNode }) {
  const pathname = usePathname()
  const router = useRouter()
  const [account, setAccount] = useState<Account | null>(null)
  const [open, setOpen] = useState(false)
  const box = useRef<HTMLDivElement>(null)

  // Mock sign-in gate (lib/auth.ts): no account, no app.
  useEffect(() => {
    const a = getAccount()
    if (!a) router.replace('/login')
    setAccount(a)
  }, [router])
  useEffect(() => {
    const close = (e: MouseEvent) => { if (box.current && !box.current.contains(e.target as Node)) setOpen(false) }
    document.addEventListener('mousedown', close)
    return () => document.removeEventListener('mousedown', close)
  }, [])

  const initials = (account?.name ?? '?').split(' ').map(w => w[0]).join('').slice(0, 2).toUpperCase()
  const item = (active: boolean) => ({
    display: 'block', textDecoration: 'none', fontSize: 13, padding: '8px 12px', borderRadius: 7,
    fontWeight: active ? 700 : 500, color: active ? 'var(--c-ink)' : 'var(--c-dim)',
    background: active ? 'var(--c-hover)' : 'transparent', width: '100%', textAlign: 'left' as const,
    border: 0, cursor: 'pointer',
  })

  return (
    <header className="no-print" style={{ borderBottom: '1px solid var(--c-wire)', background: 'var(--c-canvas)', position: 'sticky', top: 0, zIndex: 50 }}>
      <div style={{ maxWidth: 1280, margin: '0 auto', padding: '0 24px', height: 52, display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
        <Link href="/dashboard" style={{
          display: 'flex', alignItems: 'center', textDecoration: 'none', color: 'inherit',
          background: '#fff', borderRadius: 8, padding: '5px 10px',
        }}>
          {/* Logo artwork is dark text + red mark — needs a light backdrop to read on the dark nav. */}
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src="/logo/Group_34.svg" alt="LogoLens" style={{ height: 20, width: 'auto', display: 'block' }} />
        </Link>

        {account && (
          <div ref={box} style={{ position: 'relative' }}>
            <button onClick={() => setOpen(o => !o)} aria-haspopup="menu" aria-expanded={open} style={{
              display: 'flex', alignItems: 'center', gap: 10, background: 'transparent', cursor: 'pointer',
              border: '1px solid var(--c-wire)', borderRadius: 999, padding: '4px 12px 4px 4px', color: 'var(--c-ink)',
            }}>
              <span style={{ width: 28, height: 28, borderRadius: '50%', background: 'var(--c-spark)', color: '#0a0a0a', fontSize: 11, fontWeight: 700, display: 'grid', placeItems: 'center' }}>{initials}</span>
              <span style={{ fontSize: 12, fontWeight: 600 }}>{account.name}</span>
            </button>
            {open && (
              <div role="menu" style={{
                position: 'absolute', right: 0, top: 'calc(100% + 8px)', width: 260, padding: 8,
                background: 'var(--c-panel)', border: '1px solid var(--c-wire)', borderRadius: 10,
                boxShadow: '0 12px 32px rgba(0,0,0,0.5)', display: 'flex', flexDirection: 'column', gap: 2,
              }}>
                <div style={{ padding: '6px 12px 10px', borderBottom: '1px solid var(--c-wire)', marginBottom: 6 }}>
                  <div style={{ fontSize: 13, fontWeight: 700 }}>{account.name}</div>
                  <div style={{ fontSize: 11, color: 'var(--c-dim)' }}>{account.email}</div>
                </div>
                {LINKS.map(l => (
                  <Link key={l.href} href={l.href} role="menuitem" onClick={() => setOpen(false)} style={item(pathname === l.href)}>{l.label}</Link>
                ))}
                {right && <div style={{ padding: '6px 4px 2px' }} onClick={() => setOpen(false)}>{right}</div>}
                <button role="menuitem" onClick={() => { signOut(); router.replace('/login') }}
                  style={{ ...item(false), borderTop: '1px solid var(--c-wire)', borderRadius: 0, marginTop: 6, paddingTop: 12 }}>
                  Sign out
                </button>
              </div>
            )}
          </div>
        )}
      </div>
    </header>
  )
}
