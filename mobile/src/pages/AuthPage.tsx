import { useState } from 'react'

import { useAppContext } from '../app/useAppContext'
import { getHealth } from '../lib/api'

type AuthMode = 'login' | 'register'

export function AuthPage() {
  const { apiBaseUrl, login, register } = useAppContext()

  const [mode, setMode] = useState<AuthMode>('login')
  const [apiInput, setApiInput] = useState(apiBaseUrl)
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [isSubmitting, setIsSubmitting] = useState(false)
  const [feedback, setFeedback] = useState<string | null>(null)
  const [checkingHealth, setCheckingHealth] = useState(false)

  async function handleSubmit(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setFeedback(null)
    setIsSubmitting(true)

    try {
      if (mode === 'login') {
        await login(email, password, apiInput)
      } else {
        await register(email, password, apiInput)
      }
    } catch (error) {
      setFeedback(error instanceof Error ? error.message : 'No se pudo iniciar sesión.')
    } finally {
      setIsSubmitting(false)
    }
  }

  async function handleHealthCheck() {
    setCheckingHealth(true)
    setFeedback(null)

    try {
      const health = await getHealth(apiInput)
      setFeedback(`Backend operativo. Estado: ${health.status}.`)
    } catch (error) {
      setFeedback(
        error instanceof Error
          ? error.message
          : 'No se ha podido contactar con el backend.',
      )
    } finally {
      setCheckingHealth(false)
    }
  }

  return (
    <section className="auth-shell">
      <div className="auth-card">
        <p className="eyebrow">Android + JWT</p>
        <h1>Parte de estaciones en el móvil</h1>
        <p className="auth-card__hint">
          La API real exige JWT bearer para todas las rutas salvo <code>/health</code>.
          Esta app usa registro y login contra el backend FastAPI.
        </p>

        <div className="segmented-control" role="tablist" aria-label="Modo de acceso">
          <button
            className={mode === 'login' ? 'segment segment--active' : 'segment'}
            onClick={() => setMode('login')}
            type="button"
          >
            Entrar
          </button>
          <button
            className={mode === 'register' ? 'segment segment--active' : 'segment'}
            onClick={() => setMode('register')}
            type="button"
          >
            Crear cuenta
          </button>
        </div>

        <form className="auth-form" onSubmit={handleSubmit}>
          <label className="field">
            <span>Backend</span>
            <input
              autoCapitalize="none"
              autoComplete="url"
              inputMode="url"
              onChange={(event) => setApiInput(event.target.value)}
              placeholder="https://tu-backend.example.com"
              type="url"
              value={apiInput}
            />
          </label>

          <label className="field">
            <span>Email</span>
            <input
              autoCapitalize="none"
              autoComplete="email"
              onChange={(event) => setEmail(event.target.value)}
              placeholder="usuario@dominio.com"
              type="email"
              value={email}
            />
          </label>

          <label className="field">
            <span>Contraseña</span>
            <input
              autoComplete={
                mode === 'login' ? 'current-password' : 'new-password'
              }
              minLength={8}
              onChange={(event) => setPassword(event.target.value)}
              placeholder="Mínimo 8 caracteres"
              type="password"
              value={password}
            />
          </label>

          <div className="button-row">
            <button className="primary-button" disabled={isSubmitting} type="submit">
              {isSubmitting
                ? 'Procesando…'
                : mode === 'login'
                  ? 'Entrar con JWT'
                  : 'Crear cuenta y entrar'}
            </button>
            <button
              className="ghost-button"
              disabled={checkingHealth}
              onClick={handleHealthCheck}
              type="button"
            >
              {checkingHealth ? 'Comprobando…' : 'Probar conexión'}
            </button>
          </div>
        </form>

        {feedback ? <div className="notice-banner notice-banner--info">{feedback}</div> : null}

        <div className="auth-card__footer">
          <p>Emulador Android: usa por defecto <code>http://10.0.2.2:8000</code>.</p>
          <p>
            En navegador puede hacer falta CORS o proxy; en Android se usa HTTP nativo
            de Capacitor.
          </p>
        </div>
      </div>
    </section>
  )
}
