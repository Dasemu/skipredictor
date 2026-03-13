import { Outlet, NavLink } from 'react-router-dom'

import { useAppContext } from '../app/useAppContext'
import { formatDateTime } from '../lib/date'

const navigationItems = [
  { to: '/stations', label: 'Estaciones' },
  { to: '/predictions', label: 'Predicciones' },
  { to: '/settings', label: 'Ajustes' },
]

export function AppShell() {
  const { forecastAll, isRefreshing, refreshData, session } = useAppContext()

  return (
    <div className="app-shell">
      <header className="topbar">
        <div>
          <p className="eyebrow">Ski Predictor</p>
          <h1 className="topbar__title">Condiciones de montaña</h1>
          <p className="topbar__meta">
            {session?.email} · Actualizado {formatDateTime(forecastAll?.generated_at ?? null)}
          </p>
        </div>
        <button
          className="ghost-button"
          disabled={isRefreshing}
          onClick={() => {
            void refreshData()
          }}
          type="button"
        >
          {isRefreshing ? 'Sincronizando…' : 'Actualizar'}
        </button>
      </header>

      <main className="page-container">
        <Outlet />
      </main>

      <nav className="tabbar" aria-label="Navegación principal">
        {navigationItems.map((item) => (
          <NavLink
            key={item.to}
            className={({ isActive }) =>
              isActive ? 'tabbar__item tabbar__item--active' : 'tabbar__item'
            }
            to={item.to}
          >
            {item.label}
          </NavLink>
        ))}
      </nav>
    </div>
  )
}
