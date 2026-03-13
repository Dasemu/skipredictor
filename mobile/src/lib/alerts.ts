import { Capacitor } from '@capacitor/core'
import { LocalNotifications } from '@capacitor/local-notifications'

import type {
  AlertSettings,
  AlertSyncResult,
  ForecastAllResponse,
  NotificationPlanItem,
} from '../types'
import { formatShortDate, parseLocalDate, toIsoDate } from './date'

const ALERT_HOUR = 20
const ALERT_MINUTE = 15
const WEEKDAY_HORIZON_DAYS = 112

function buildNotificationId(targetDate: string): number {
  return Number(targetDate.replaceAll('-', ''))
}

function buildNotifyDate(targetDate: string): Date {
  const date = parseLocalDate(targetDate)
  return new Date(
    date.getFullYear(),
    date.getMonth(),
    date.getDate() - 1,
    ALERT_HOUR,
    ALERT_MINUTE,
    0,
    0,
  )
}

function addDays(base: Date, days: number): Date {
  return new Date(
    base.getFullYear(),
    base.getMonth(),
    base.getDate() + days,
    base.getHours(),
    base.getMinutes(),
    base.getSeconds(),
    base.getMilliseconds(),
  )
}

export function buildAlertPlan(
  settings: AlertSettings,
  now = new Date(),
): NotificationPlanItem[] {
  if (!settings.enabled) {
    return []
  }

  const plan = new Map<string, NotificationPlanItem>()

  for (const targetDate of settings.specificDates) {
    const notifyAt = buildNotifyDate(targetDate)
    if (notifyAt > now) {
      plan.set(targetDate, {
        id: buildNotificationId(targetDate),
        targetDate,
        notifyAt,
      })
    }
  }

  for (let offset = 1; offset <= WEEKDAY_HORIZON_DAYS; offset += 1) {
    const target = addDays(now, offset)
    const targetDate = toIsoDate(target)
    if (!settings.weekdayTargets.includes(target.getDay())) {
      continue
    }

    const notifyAt = buildNotifyDate(targetDate)
    if (notifyAt > now) {
      plan.set(targetDate, {
        id: buildNotificationId(targetDate),
        targetDate,
        notifyAt,
      })
    }
  }

  return Array.from(plan.values()).sort(
    (left, right) => left.notifyAt.getTime() - right.notifyAt.getTime(),
  )
}

function shortStationName(name: string): string {
  return name
    .replace('Valgrande-', '')
    .replace(' de Invierno', '')
    .trim()
}

function buildNotificationBody(
  targetDate: string,
  forecastAll: ForecastAllResponse | null,
): string {
  if (!forecastAll) {
    return 'Consulta la predicción de mañana para las tres estaciones.'
  }

  const stationSummaries = Object.values(forecastAll.stations)
    .map((station) => {
      const day = station.days.find((entry) => entry.date === targetDate)
      if (!day || day.open_probability === null) {
        return null
      }

      return `${shortStationName(station.name)} ${Math.round(day.open_probability * 100)}%`
    })
    .filter((entry): entry is string => entry !== null)

  if (stationSummaries.length === 0) {
    return 'Consulta la predicción de mañana para las tres estaciones.'
  }

  return `${stationSummaries.join(' · ')}. Abre la app para ver km y afluencia.`
}

async function clearPendingNotifications() {
  const pending = await LocalNotifications.getPending()
  if (pending.notifications.length === 0) {
    return
  }

  await LocalNotifications.cancel({
    notifications: pending.notifications.map((notification) => ({
      id: notification.id,
    })),
  })
}

export async function syncPredictionAlerts(
  settings: AlertSettings,
  forecastAll: ForecastAllResponse | null,
  requestPermission: boolean,
): Promise<AlertSyncResult> {
  const plan = buildAlertPlan(settings)

  if (!Capacitor.isNativePlatform()) {
    return {
      nativeSupport: false,
      permissionGranted: false,
      plan,
    }
  }

  await clearPendingNotifications()

  if (!settings.enabled || plan.length === 0) {
    return {
      nativeSupport: true,
      permissionGranted: true,
      plan,
    }
  }

  const permissions = requestPermission
    ? await LocalNotifications.requestPermissions()
    : await LocalNotifications.checkPermissions()

  if (permissions.display !== 'granted') {
    return {
      nativeSupport: true,
      permissionGranted: false,
      plan,
    }
  }

  await LocalNotifications.schedule({
    notifications: plan.map((item) => ({
      id: item.id,
      title: `Predicción para ${formatShortDate(item.targetDate)}`,
      body: buildNotificationBody(item.targetDate, forecastAll),
      schedule: {
        at: item.notifyAt,
        allowWhileIdle: true,
      },
      extra: {
        targetDate: item.targetDate,
      },
    })),
  })

  return {
    nativeSupport: true,
    permissionGranted: true,
    plan,
  }
}
