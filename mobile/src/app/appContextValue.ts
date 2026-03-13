import { createContext } from 'react'

import type {
  AlertSettings,
  AlertSyncResult,
  ForecastAllResponse,
  Session,
  StationInfo,
} from '../types'

export interface AppContextValue {
  apiBaseUrl: string
  alertSettings: AlertSettings
  dataError: string | null
  forecastAll: ForecastAllResponse | null
  isAuthenticated: boolean
  isBooting: boolean
  isRefreshing: boolean
  refreshData: () => Promise<void>
  saveAlertSettings: (settings: AlertSettings) => Promise<AlertSyncResult>
  saveApiBaseUrl: (baseUrl: string) => Promise<void>
  session: Session | null
  stations: StationInfo[]
  login: (email: string, password: string, baseUrl?: string) => Promise<void>
  logout: () => Promise<void>
  register: (email: string, password: string, baseUrl?: string) => Promise<void>
}

export const AppContext = createContext<AppContextValue | null>(null)
