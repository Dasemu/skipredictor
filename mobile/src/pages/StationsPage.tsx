import { Link } from 'react-router-dom'

import { useAppContext } from '../app/useAppContext'
import { PageHeader } from '../components/PageHeader'
import {
  EmptyBlock,
  ErrorBanner,
  InfoBanner,
  LoadingBlock,
} from '../components/StateViews'
import {
  crowdLabel,
  formatKilometers,
  formatProbability,
  formatShortDate,
} from '../lib/date'

export function StationsPage() {
  const { dataError, forecastAll, isRefreshing, refreshData, stations } = useAppContext()

  if (!forecastAll && isRefreshing) {
    return (
      <LoadingBlock
        title="Cargando estaciones"
        message="Recuperando metadatos y predicciones actuales."
      />
    )
  }

  if (stations.length === 0) {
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
        message="La API todavía no ha devuelto ninguna estación."
        title="No hay estaciones disponibles"
      />
    )
  }

  return (
    <section className="page-stack">
      <PageHeader
        actions={
          <button
            className="ghost-button"
            onClick={() => {
              void refreshData()
            }}
            type="button"
          >
            Refrescar
          </button>
        }
        subtitle="Un acceso por estación con parte actual y previsión a 7 días."
        title="Estaciones"
      />

      {dataError ? <ErrorBanner message={dataError} /> : null}
      {forecastAll?.run_hour !== null ? (
        <InfoBanner
          message={`Última corrida del backend: ${forecastAll?.run_hour}:00.`}
        />
      ) : null}

      <div className="station-grid">
        {stations.map((station) => {
          const headline = forecastAll?.stations[station.station_id]?.days[0] ?? null

          return (
            <Link
              className="station-card"
              key={station.station_id}
              to={`/stations/${station.station_id}`}
            >
              <div className="station-card__top">
                <div>
                  <p className="station-card__label">{station.station_id}</p>
                  <h3>{station.name}</h3>
                </div>
                <span className="topography-pill">{station.altitude} m</span>
              </div>

              <div className="station-card__stats">
                <div>
                  <span className="metric-label">Apertura</span>
                  <strong>{formatProbability(headline?.open_probability ?? null)}</strong>
                </div>
                <div>
                  <span className="metric-label">Km</span>
                  <strong>
                    {formatKilometers(headline?.km_open ?? null, station.max_km)}
                  </strong>
                </div>
                <div>
                  <span className="metric-label">Afluencia</span>
                  <strong>{crowdLabel(headline?.crowd_level ?? null)}</strong>
                </div>
              </div>

              <p className="station-card__summary">
                {headline
                  ? `${formatShortDate(headline.date)} · ${headline.weather_summary ?? 'Sin resumen meteo'}`
                  : 'Sin predicción disponible todavía.'}
              </p>

              <div className="station-card__footer">
                <span>Viento cierre {station.wind_closure_threshold_kmh} km/h</span>
                <span>Nieve mínima {station.min_snow_depth_cm} cm</span>
              </div>
            </Link>
          )
        })}
      </div>
    </section>
  )
}
