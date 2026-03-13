import { Capacitor } from '@capacitor/core'
import { useEffect, useState } from 'react'

import { useAppContext } from '../app/useAppContext'
import { PageHeader } from '../components/PageHeader'
import { InfoBanner } from '../components/StateViews'
import { buildAlertPlan } from '../lib/alerts'
import { formatDateTime, formatLongDate, weekdayLabel } from '../lib/date'
import type { AlertSettings } from '../types'

function sortUnique(values: string[]) {
  return Array.from(new Set(values)).sort()
}

export function SettingsPage() {
  const {
    alertSettings,
    apiBaseUrl,
    forecastAll,
    logout,
    saveAlertSettings,
    saveApiBaseUrl,
    session,
  } = useAppContext()
  const [apiInput, setApiInput] = useState(apiBaseUrl)
  const [draft, setDraft] = useState<AlertSettings>(alertSettings)
  const [dateInput, setDateInput] = useState('')
  const [feedback, setFeedback] = useState<string | null>(null)
  const [isSavingApi, setIsSavingApi] = useState(false)
  const [isSavingAlerts, setIsSavingAlerts] = useState(false)

  useEffect(() => {
    setApiInput(apiBaseUrl)
    setDraft(alertSettings)
  }, [alertSettings, apiBaseUrl])

  const preview = buildAlertPlan(draft).slice(0, 6)

  function toggleWeekday(weekday: number) {
    setDraft((current) => ({
      ...current,
      weekdayTargets: current.weekdayTargets.includes(weekday)
        ? current.weekdayTargets.filter((entry) => entry !== weekday)
        : [...current.weekdayTargets, weekday].sort((left, right) => left - right),
    }))
  }

  function addSpecificDate() {
    if (!dateInput) {
      return
    }

    setDraft((current) => ({
      ...current,
      specificDates: sortUnique([...current.specificDates, dateInput]),
    }))
    setDateInput('')
  }

  async function handleSaveApi() {
    setIsSavingApi(true)
    setFeedback(null)

    try {
      await saveApiBaseUrl(apiInput)
      setFeedback('Backend guardado. La próxima sincronización usará esa URL.')
    } catch (error) {
      setFeedback(error instanceof Error ? error.message : 'No se pudo guardar la URL.')
    } finally {
      setIsSavingApi(false)
    }
  }

  async function handleSaveAlerts() {
    if (
      draft.enabled &&
      draft.weekdayTargets.length === 0 &&
      draft.specificDates.length === 0
    ) {
      setFeedback('Selecciona al menos un día de la semana o una fecha concreta.')
      return
    }

    setIsSavingAlerts(true)
    setFeedback(null)

    try {
      const result = await saveAlertSettings(draft)
      if (!result.nativeSupport) {
        setFeedback(
          `Configuración guardada. Vista web sin notificaciones nativas; Android programará ${result.plan.length} avisos.`,
        )
      } else if (!result.permissionGranted) {
        setFeedback(
          'Configuración guardada, pero Android no concedió permisos de notificación.',
        )
      } else if (!draft.enabled) {
        setFeedback('Alertas desactivadas.')
      } else {
        setFeedback(`Alertas programadas: ${result.plan.length}.`)
      }
    } catch (error) {
      setFeedback(
        error instanceof Error
          ? error.message
          : 'No se pudieron programar las alertas.',
      )
    } finally {
      setIsSavingAlerts(false)
    }
  }

  return (
    <section className="page-stack">
      <PageHeader
        subtitle="Backend, sesión y alertas Android a las 20:15 del día anterior."
        title="Ajustes"
      />

      {feedback ? <InfoBanner message={feedback} /> : null}

      <section className="settings-panel">
        <div className="settings-panel__header">
          <div>
            <h3>API del backend</h3>
            <p>La app usa las rutas reales protegidas con JWT del FastAPI.</p>
          </div>
        </div>

        <label className="field">
          <span>Base URL</span>
          <input
            autoCapitalize="none"
            onChange={(event) => setApiInput(event.target.value)}
            placeholder="https://tu-backend.example.com"
            type="url"
            value={apiInput}
          />
        </label>

        <button
          className="ghost-button"
          disabled={isSavingApi}
          onClick={handleSaveApi}
          type="button"
        >
          {isSavingApi ? 'Guardando…' : 'Guardar backend'}
        </button>
      </section>

      <section className="settings-panel">
        <div className="settings-panel__header">
          <div>
            <h3>Alertas de predicción</h3>
            <p>
              Si eliges sábado, el aviso salta el viernes a las 20:15. Puedes
              combinar patrón semanal y fechas sueltas.
            </p>
          </div>
          <label className="toggle">
            <input
              checked={draft.enabled}
              onChange={(event) =>
                setDraft((current) => ({
                  ...current,
                  enabled: event.target.checked,
                }))
              }
              type="checkbox"
            />
            <span>Activar</span>
          </label>
        </div>

        <div className="weekday-grid">
          {[1, 2, 3, 4, 5, 6, 0].map((weekday) => (
            <button
              className={
                draft.weekdayTargets.includes(weekday)
                  ? 'weekday-chip weekday-chip--active'
                  : 'weekday-chip'
              }
              key={weekday}
              onClick={() => toggleWeekday(weekday)}
              type="button"
            >
              {weekdayLabel(weekday)}
            </button>
          ))}
        </div>

        <div className="date-adder">
          <label className="field field--compact">
            <span>Día concreto</span>
            <input
              min={new Date().toISOString().slice(0, 10)}
              onChange={(event) => setDateInput(event.target.value)}
              type="date"
              value={dateInput}
            />
          </label>
          <button className="ghost-button" onClick={addSpecificDate} type="button">
            Añadir
          </button>
        </div>

        {draft.specificDates.length > 0 ? (
          <div className="selection-list">
            {draft.specificDates.map((item) => (
              <button
                className="selection-pill"
                key={item}
                onClick={() =>
                  setDraft((current) => ({
                    ...current,
                    specificDates: current.specificDates.filter(
                      (entry) => entry !== item,
                    ),
                  }))
                }
                type="button"
              >
                {formatLongDate(item)} ×
              </button>
            ))}
          </div>
        ) : null}

        <button
          className="primary-button"
          disabled={isSavingAlerts}
          onClick={handleSaveAlerts}
          type="button"
        >
          {isSavingAlerts ? 'Programando…' : 'Guardar alertas'}
        </button>

        <div className="preview-card">
          <p className="metric-label">Próximos avisos</p>
          {preview.length > 0 ? (
            <ul className="preview-list">
              {preview.map((item) => (
                <li key={item.id}>
                  <strong>{formatLongDate(item.targetDate)}</strong>
                  <span>{formatDateTime(item.notifyAt.toISOString())}</span>
                </li>
              ))}
            </ul>
          ) : (
            <p>No hay avisos programables con la selección actual.</p>
          )}
        </div>

        <p className="settings-caption">
          {Capacitor.isNativePlatform()
            ? 'Android programará notificaciones locales exactas.'
            : 'En navegador solo se muestra la previsualización; la programación real ocurre en Android.'}
        </p>
      </section>

      <section className="settings-panel">
        <div className="settings-panel__header">
          <div>
            <h3>Sesión</h3>
            <p>{session?.email}</p>
          </div>
          <button
            className="ghost-button"
            onClick={() => {
              void logout()
            }}
            type="button"
          >
            Cerrar sesión
          </button>
        </div>
        <p className="settings-caption">
          Último forecast en memoria: {formatDateTime(forecastAll?.generated_at ?? null)}
        </p>
      </section>
    </section>
  )
}
