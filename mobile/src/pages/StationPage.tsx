import { startTransition, useEffect, useState } from 'react'
import { Link, Navigate, useParams } from 'react-router-dom'

import { useAppContext } from '../app/useAppContext'
import { ForecastCard } from '../components/ForecastCard'
import { PageHeader } from '../components/PageHeader'
import {
  EmptyBlock,
  ErrorBanner,
  LoadingBlock,
} from '../components/StateViews'
import { fetchForecastStation } from '../lib/api'
import { formatDateTime, formatLongDate } from '../lib/date'
import type { ForecastStationResponse } from '../types'

function getMessage(error: unknown): string {
  return error instanceof Error ? error.message : 'No se pudo cargar la estación.'
}

export function StationPage() {
  const { stationId } = useParams()
  const { apiBaseUrl, session, stations } = useAppContext()
  const [forecast, setForecast] = useState<ForecastStationResponse | null>(null)
  const [loadedStationId, setLoadedStationId] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  const stationMeta = stations.find((station) => station.station_id === stationId)
  const currentError = loadedStationId === stationId ? error : null
  const isLoading = loadedStationId !== stationId && currentError === null

  useEffect(() => {
    if (!session || !stationId) {
      return
    }

    let active = true

    void fetchForecastStation(apiBaseUrl, session.token, stationId)
      .then((nextForecast) => {
        if (!active) {
          return
        }

        startTransition(() => {
          setForecast(nextForecast)
          setLoadedStationId(stationId)
          setError(null)
        })
      })
      .catch((nextError) => {
        if (!active) {
          return
        }

        startTransition(() => {
          setLoadedStationId(stationId)
          setError(getMessage(nextError))
        })
      })

    return () => {
      active = false
    }
  }, [apiBaseUrl, session, stationId])

  if (!stationId) {
    return <Navigate replace to="/stations" />
  }

  if (isLoading) {
    return (
      <LoadingBlock
        title="Cargando estación"
        message="Recuperando el forecast específico de esta estación."
      />
    )
  }

  if (!forecast) {
    return (
      <EmptyBlock
        action={
          <Link className="primary-button primary-button--link" to="/stations">
            Volver a estaciones
          </Link>
        }
        message="No hay datos disponibles para esta estación."
        title="Sin forecast"
      />
    )
  }

  return (
    <section className="page-stack">
      <PageHeader
        actions={
          <Link className="ghost-button ghost-button--link" to="/stations">
            Volver
          </Link>
        }
        subtitle={`Generado ${formatDateTime(forecast.generated_at)} · Run ${
          forecast.run_hour ?? '--'
        }:00`}
        title={forecast.name}
      />

      {currentError ? <ErrorBanner message={currentError} /> : null}

      {stationMeta ? (
        <div className="hero-panel">
          <div className="hero-panel__chip">Altitud {stationMeta.altitude} m</div>
          <div className="hero-panel__chip">Máx. {stationMeta.max_km.toFixed(1)} km</div>
          <div className="hero-panel__chip">
            Cierre viento {stationMeta.wind_closure_threshold_kmh} km/h
          </div>
          <div className="hero-panel__chip">
            Nieve mínima {stationMeta.min_snow_depth_cm} cm
          </div>
        </div>
      ) : null}

      <div className="forecast-list">
        {forecast.days.map((day) => (
          <ForecastCard
            day={day}
            heading={formatLongDate(day.date)}
            key={day.date}
            kicker={day.open_label ?? 'Predicción'}
          />
        ))}
      </div>
    </section>
  )
}
