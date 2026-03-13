export interface StationInfo {
  station_id: string
  name: string
  max_km: number
  latitude: number
  longitude: number
  altitude: number
  wind_closure_threshold_kmh: number
  min_snow_depth_cm: number
}

export interface StationsResponse {
  stations: StationInfo[]
}

export interface DayForecast {
  date: string
  open_probability: number | null
  open_label: string | null
  km_open: number | null
  max_km: number | null
  crowd_level: string | null
  weather_summary: string | null
  rule_notes: string[]
  prediction_source: string | null
}

export interface StationForecast {
  station_id: string
  name: string
  days: DayForecast[]
}

export interface ForecastAllResponse {
  generated_at: string | null
  run_hour: number | null
  stations: Record<string, StationForecast>
}

export interface ForecastStationResponse {
  generated_at: string | null
  run_hour: number | null
  station_id: string
  name: string
  days: DayForecast[]
}

export interface TokenResponse {
  access_token: string
  token_type: string
}

export interface UserResponse {
  id: number
  email: string
}

export interface Session {
  email: string
  token: string
}

export interface AlertSettings {
  enabled: boolean
  weekdayTargets: number[]
  specificDates: string[]
}

export interface AppPreferences {
  apiBaseUrl: string
  alertSettings: AlertSettings
}

export interface NotificationPlanItem {
  id: number
  targetDate: string
  notifyAt: Date
}

export interface AlertSyncResult {
  nativeSupport: boolean
  permissionGranted: boolean
  plan: NotificationPlanItem[]
}

export const DEFAULT_ALERT_SETTINGS: AlertSettings = {
  enabled: false,
  weekdayTargets: [],
  specificDates: [],
}
