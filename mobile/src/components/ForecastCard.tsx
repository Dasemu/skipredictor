import type { DayForecast } from '../types'
import {
  crowdLabel,
  formatKilometers,
  formatLongDate,
  formatProbability,
} from '../lib/date'

interface ForecastCardProps {
  day: DayForecast
  heading: string
  kicker?: string
}

export function ForecastCard({ day, heading, kicker }: ForecastCardProps) {
  const probabilityValue =
    day.open_probability === null ? 0 : Math.max(0, Math.min(100, day.open_probability * 100))

  return (
    <article className="forecast-card">
      <div className="forecast-card__header">
        <div>
          <p className="forecast-card__kicker">{kicker ?? formatLongDate(day.date)}</p>
          <h3>{heading}</h3>
        </div>
        <span className="status-pill">{day.open_label ?? 'Sin parte'}</span>
      </div>

      <div className="forecast-card__probability">
        <div>
          <p className="metric-label">Probabilidad de apertura</p>
          <strong>{formatProbability(day.open_probability)}</strong>
        </div>
        <div className="progress-track" aria-hidden="true">
          <span className="progress-fill" style={{ width: `${probabilityValue}%` }} />
        </div>
      </div>

      <div className="forecast-card__grid">
        <div className="metric-box">
          <span className="metric-label">Km esquiables</span>
          <strong>{formatKilometers(day.km_open, day.max_km)}</strong>
        </div>
        <div className="metric-box">
          <span className="metric-label">Afluencia</span>
          <strong>{crowdLabel(day.crowd_level)}</strong>
        </div>
        <div className="metric-box">
          <span className="metric-label">Modelo</span>
          <strong>{day.prediction_source ?? 'Sin dato'}</strong>
        </div>
      </div>

      <div className="weather-callout">
        <span className="metric-label">Meteo</span>
        <p>{day.weather_summary ?? 'Sin resumen meteorológico disponible.'}</p>
      </div>

      {day.rule_notes.length > 0 ? (
        <ul className="rule-list">
          {day.rule_notes.map((note) => (
            <li key={note}>{note}</li>
          ))}
        </ul>
      ) : null}
    </article>
  )
}
