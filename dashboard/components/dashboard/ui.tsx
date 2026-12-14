// Building blocks shared by the dashboard tabs.

export function Section({ title, right, children }: { title: string; right?: React.ReactNode; children: React.ReactNode }) {
  return (
    <section style={{ marginBottom: 32 }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 12, marginBottom: 18 }}>
        <div style={{ fontSize: 11, fontWeight: 700, letterSpacing: '0.1em', textTransform: 'uppercase', color: 'var(--c-dim)' }}>
          {title}
        </div>
        <div style={{ flex: 1, height: 1, background: 'var(--c-wire)' }} />
        {right}
      </div>
      {children}
    </section>
  )
}

export function KpiCard({ label, value, sub, accent }: { label: string; value: string; sub?: string; accent?: boolean }) {
  return (
    <div style={{
      background: 'var(--c-panel)',
      border: '1px solid var(--c-wire)',
      borderRadius: 10,
      padding: '20px 24px',
    }}>
      <div style={{ fontSize: 11, fontWeight: 600, letterSpacing: '0.1em', textTransform: 'uppercase', color: 'var(--c-dim)', marginBottom: 10 }}>
        {label}
      </div>
      <div className="num" style={{
        fontSize: 32,
        fontWeight: 700,
        letterSpacing: '-0.02em',
        color: accent ? 'var(--c-spark)' : 'var(--c-ink)',
        lineHeight: 1,
        marginBottom: sub ? 6 : 0,
      }}>
        {value}
      </div>
      {sub && <div style={{ fontSize: 12, color: 'var(--c-dim)' }}>{sub}</div>}
    </div>
  )
}
