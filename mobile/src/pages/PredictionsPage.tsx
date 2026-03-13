import { useEffect } from 'react'
import { useNavigate, useParams } from 'react-router-dom'

import { useAppContext } from '../app/useAppContext'
import { ForecastCard } from '../components/ForecastCard'
import { PageHeader } from '../components/PageHeader'
import {
  EmptyBlock,
  ErrorBanner,
  LoadingBlock,
} from '../components/StateViews'
import { formatLongDate, formatShortDate } from '../lib/date'

export function PredictionsPage() {
  const navigate = useNavigate()
  const { date } = useParams()
  const { dataError, forecastAll, isRefreshing, refreshData } = useAppContext()

  const stations = forecastAll ? Object.values(forecastAll.stations) : []
  const availableDates = Array.from(
    new Set(
      stations.flatMap((station) => station.days.map((day) => day.date)),
    ),
  ).sort()
  const selectedDate = date && availableDates.includes(date) ? date : availableDates[0]

  useEffect(() => {
    if (!selectedDate) {
      return
    }

    if (date !== selectedDate) {
      navigate(`/predictions/${selectedDate}`, { replace: true })
    }
  }, [date, navigate, selectedDate])

  if (!forecastAll && isRefreshing) {
    return (
      <LoadingBlock
        title="Cargando predicciones"
        message="Pidiendo el forecast conjunto de las tres estaciones."
      />
    )
  }

  if (!forecastAll || availableDates.length === 0 || !selectedDate) {
    return (
      <EmptyBlock
        action={
          <button
            className="primary-button"
            onClick={() => {
              void refreshData()
            }}
            type="button"
          >
            Reintentar
          </button>
        }
        message="El backend todavía no ha publicado el forecast agregado."
        title="Sin predicciones"
      />
    )
  }

  return (
    <section className="page-stack">
      <PageHeader
        subtitle="Un día por vista con la comparación entre las tres estaciones."
        title="Predicciones"
      />

      {dataError ? <ErrorBanner message={dataError} /> : null}

      <div className="date-selector" role="tablist" aria-label="Días disponibles">
        {availableDates.map((item) => (
          <button
            className={item === selectedDate ? 'date-chip date-chip--active' : 'date-chip'}
            key={item}
            onClick={() => navigate(`/predictions/${item}`)}
            type="button"
          >
            <span>{formatShortDate(item)}</span>
            <strong>{formatLongDate(item)}</strong>
          </button>
        ))}
      </div>

      <div className="forecast-list">
        {stations.map((station) => {
          const day = station.days.find((entry) => entry.date === selectedDate)
          if (!day) {
            return null
          }

          return (
            <ForecastCard
              day={day}
              heading={station.name}
              key={station.station_id}
              kicker={formatLongDate(selectedDate)}
            />
          )
        })}
      </div>
    </section>
  )
}
