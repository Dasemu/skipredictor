import { Preferences } from '@capacitor/preferences'

import type { AppPreferences, Session } from '../types'

const SESSION_KEY = 'skipredictor.session'
const PREFERENCES_KEY = 'skipredictor.preferences'

async function readJson<T>(key: string): Promise<T | null> {
  const { value } = await Preferences.get({ key })
  if (!value) {
    return null
  }

  try {
    return JSON.parse(value) as T
  } catch {
    return null
  }
}

async function writeJson<T>(key: string, payload: T) {
  await Preferences.set({
    key,
    value: JSON.stringify(payload),
  })
}

export function loadSession() {
  return readJson<Session>(SESSION_KEY)
}

export async function saveSession(session: Session) {
  await writeJson(SESSION_KEY, session)
}

export async function clearSession() {
  await Preferences.remove({ key: SESSION_KEY })
}

export function loadPreferences() {
  return readJson<AppPreferences>(PREFERENCES_KEY)
}

export async function savePreferences(preferences: AppPreferences) {
  await writeJson(PREFERENCES_KEY, preferences)
}
