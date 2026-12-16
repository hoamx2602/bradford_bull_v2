'use client'

import { useState } from 'react'
import { useRouter } from 'next/navigation'
import { DEMO_PASSWORD, signIn } from '@/lib/auth'

// Demo sign-in: any email, fixed demo password. See lib/auth.ts.
export default function Login() {
  const router = useRouter()
  const [email, setEmail] = useState('demo@logolens.app')
  const [password, setPassword] = useState('')
  const [error, setError] = useState('')
  const field = { width: '100%', marginTop: 6 } as const
  return (
    <div style={{ minHeight: '100vh', display: 'grid', placeItems: 'center', padding: 24 }}>
      <form
        onSubmit={e => {
          e.preventDefault()
          if (password !== DEMO_PASSWORD) { setError('Wrong password.'); return }
          signIn(email.trim()); router.replace('/dashboard')
        }}
        style={{ width: 360, background: 'var(--c-panel)', border: '1px solid var(--c-wire)', borderRadius: 12, padding: 28 }}
      >
        <div style={{ background: '#fff', borderRadius: 8, padding: '6px 10px', display: 'inline-block', marginBottom: 20 }}>
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src="/logo/Group_34.svg" alt="LogoLens" style={{ height: 22, display: 'block' }} />
        </div>
        <h1 style={{ fontSize: 20, fontWeight: 700, margin: '0 0 4px' }}>Sign in</h1>
        <p style={{ color: 'var(--c-dim)', fontSize: 12, margin: '0 0 18px' }}>Demo account.</p>
        <label style={{ fontSize: 11, color: 'var(--c-dim)' }}>Email
          <input type="email" required value={email} onChange={e => setEmail(e.target.value)} style={field} />
        </label>
        <label style={{ fontSize: 11, color: 'var(--c-dim)', display: 'block', marginTop: 14 }}>Password
          <input type="password" value={password} onChange={e => { setPassword(e.target.value); setError('') }} style={field} />
        </label>
        {error && <div role="alert" style={{ color: '#f87171', fontSize: 12, marginTop: 10 }}>{error}</div>}
        <button type="submit" style={{
          marginTop: 22, width: '100%', padding: '10px 14px', border: 0, borderRadius: 8,
          background: 'var(--c-spark)', color: '#0a0a0a', fontWeight: 700, fontSize: 13, cursor: 'pointer',
        }}>Sign in</button>
      </form>
    </div>
  )
}
