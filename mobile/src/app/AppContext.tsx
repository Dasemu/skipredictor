import type { PropsWithChildren } from 'react'
import {
  startTransition,
  useCallback,
  useEffect,
  useState,
} from 'react'

import { App } from '@capacitor/app'

import {
  fetchForecastAll,
  fetchStations,
  getDefaultApiBaseUrl,
  loginUser,
  normalizeBaseUrl,
  registerUser,
  ApiError,
} from '../lib/api'
import { syncPredictionAlerts } from '../lib/alerts'
import {
  clearSession,
  loadPreferences,
  loadSession,
  savePreferences,
  saveSession,
} from '../lib/storage'
import type {
  AlertSettings,
  AppPreferences,
  ForecastAllResponse,
  Session,
  StationInfo,
} from '../types'
import { DEFAULT_ALERT_SETTINGS } from '../types'
import { AppContext, type AppContextValue } from './appContextValue'

const defaultPreferences: AppPreferences = {
  apiBaseUrl: getDefaultApiBaseUrl(),
  alertSettings: DEFAULT_ALERT_SETTINGS,
}

function getErrorMessage(error: unknown): string {
  if (error instanceof ApiError) {
    return error.message
  }

  if (error instanceof Error) {
    return error.message
  }

  return 'Se ha producido un error inesperado.'
}

export function AppProvider({ children }: PropsWithChildren) {
  const [isBooting, setIsBooting] = useState(true)
  const [session, setSession] = useState<Session | null>(null)
  const [preferences, setPreferences] = useState<AppPreferences>(defaultPreferences)
  const [stations, setStations] = useState<StationInfo[]>([])
  const [forecastAll, setForecastAll] = useState<ForecastAllResponse | null>(null)
  const [isRefreshing, setIsRefreshing] = useState(false)
  const [dataError, setDataError] = useState<string | null>(null)

  const apiBaseUrl = preferences.apiBaseUrl || getDefaultApiBaseUrl()

  useEffect(() => {
    let active = true

    void Promise.all([loadSession(), loadPreferences()]).then(
      ([savedSession, savedPreferences]) => {
        if (!active) {
          return
        }

        startTransition(() => {
          setSession(savedSession)
          setPreferences(savedPreferences ?? defaultPreferences)
          setIsBooting(false)
        })
      },
    )

    return () => {
      active = false
    }
  }, [])

  const refreshData = useCallback(async () => {
    if (!session) {
      return
    }

    setIsRefreshing(true)

    try {
      const [stationsResponse, nextForecastAll] = await Promise.all([
        fetchStations(apiBaseUrl, session.token),
        fetchForecastAll(apiBaseUrl, session.token),
      ])

      startTransition(() => {
        setStations(stationsResponse.stations)
        setForecastAll(nextForecastAll)
        setDataError(null)
      })

      await syncPredictionAlerts(preferences.alertSettings, nextForecastAll, false)
    } catch (error) {
      if (error instanceof ApiError && error.status === 401) {
        await clearSession()
        startTransition(() => {
          setSession(null)
          setStations([])
          setForecastAll(null)
          setDataError('La sesión ha caducado. Vuelve a iniciar sesión.')
        })
      } else {
        startTransition(() => {
          setDataError(getErrorMessage(error))
        })
      }
    } finally {
      setIsRefreshing(false)
    }
  }, [apiBaseUrl, preferences.alertSettings, session])

  useEffect(() => {
    if (!session) {
      startTransition(() => {
        setStations([])
        setForecastAll(null)
      })
      return
    }

    void refreshData()
  }, [refreshData, session])

  useEffect(() => {
    if (!session) {
      return
    }

    let removed = false
    let listener: { remove: () => Promise<void> } | undefined

    void App.addListener('appStateChange', ({ isActive }) => {
      if (isActive) {
        void refreshData()
      }
    }).then((handle) => {
      if (removed) {
        void handle.remove()
        return
      }

      listener = handle
    })

    return () => {
      removed = true
      if (listener) {
        void listener.remove()
      }
    }
  }, [refreshData, session])

  async function persistPreferences(nextPreferences: AppPreferences) {
    startTransition(() => {
      setPreferences(nextPreferences)
    })
    await savePreferences(nextPreferences)
  }

  async function saveApiBaseUrl(baseUrl: string) {
    const nextPreferences: AppPreferences = {
      ...preferences,
      apiBaseUrl: normalizeBaseUrl(baseUrl) || getDefaultApiBaseUrl(),
    }
    await persistPreferences(nextPreferences)
  }

  async function login(email: string, password: string, baseUrl?: string) {
    const nextBaseUrl =
      normalizeBaseUrl(baseUrl ?? apiBaseUrl) || getDefaultApiBaseUrl()
    const token = await loginUser(nextBaseUrl, email, password)
    const nextSession: Session = {
      email,
      token: token.access_token,
    }
    const nextPreferences: AppPreferences = {
      ...preferences,
      apiBaseUrl: nextBaseUrl,
    }

    await Promise.all([saveSession(nextSession), savePreferences(nextPreferences)])

    startTransition(() => {
      setSession(nextSession)
      setPreferences(nextPreferences)
      setDataError(null)
    })
  }

  async function register(email: string, password: string, baseUrl?: string) {
    const nextBaseUrl =
      normalizeBaseUrl(baseUrl ?? apiBaseUrl) || getDefaultApiBaseUrl()
    await registerUser(nextBaseUrl, email, password)
    await login(email, password, nextBaseUrl)
  }

  async function logout() {
    await clearSession()
    startTransition(() => {
      setSession(null)
      setStations([])
      setForecastAll(null)
      setDataError(null)
    })
  }

  async function saveAlertSettings(settings: AlertSettings) {
    const nextPreferences: AppPreferences = {
      ...preferences,
      alertSettings: {
        ...settings,
        specificDates: [...settings.specificDates].sort(),
      },
    }

    await persistPreferences(nextPreferences)
    return syncPredictionAlerts(
      nextPreferences.alertSettings,
      forecastAll,
      true,
    )
  }

  const value: AppContextValue = {
    apiBaseUrl,
    alertSettings: preferences.alertSettings,
    dataError,
    forecastAll,
    isAuthenticated: session !== null,
    isBooting,
    isRefreshing,
    refreshData,
    saveAlertSettings,
    saveApiBaseUrl,
    session,
    stations,
    login,
    logout,
    register,
  }

  return <AppContext.Provider value={value}>{children}</AppContext.Provider>
}
