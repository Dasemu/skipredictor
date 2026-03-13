"""
Telegram bot for the ski predictor system.

Serves next-day predictions for three ski stations in northern Spain:
  - Valgrande-Pajares  (/pajares)
  - San Isidro         (/sanisidro)
  - Fuentes de Invierno (/fuentes)

The bot reads the latest published prediction run from SQLite.

Usage:
    Set the TELEGRAM_BOT_TOKEN environment variable and run:
        python -m bot.telegram_bot
    or call main() directly.
"""

import logging
import os
from typing import Any

from telegram import Update
from telegram.constants import ParseMode
from telegram.ext import Application, CommandHandler, ContextTypes

from storage import PUBLISHED_RUN_KIND, SQLiteStore

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Station metadata (mirrors config/stations.yaml without adding a runtime
# dependency on pyyaml inside the bot module itself).
# ---------------------------------------------------------------------------

STATIONS = {
    "pajares": {
        "name": "Valgrande-Pajares",
        "max_km": 22.0,
    },
    "sanisidro": {
        "name": "San Isidro",
        "max_km": 31.0,
    },
    "fuentes": {
        "name": "Fuentes de Invierno",
        "max_km": 8.6,
    },
}

# ---------------------------------------------------------------------------
# Prediction loading
# ---------------------------------------------------------------------------


def load_predictions() -> dict | None:
    """Load the latest published predictions from SQLite.

    Returns the parsed dictionary on success, or None if no published
    prediction run exists yet.
    """
    store = SQLiteStore()
    data = store.load_latest_predictions(run_kind=PUBLISHED_RUN_KIND)
    if data is None:
        logger.warning(
            "No hay ninguna predicción publicada en SQLite (%s)",
            store.db_path,
        )
        return None

    logger.info("Predicciones cargadas desde SQLite (%s)", store.db_path)
    return data


# ---------------------------------------------------------------------------
# Message formatting
# ---------------------------------------------------------------------------

_CROWD_LABELS = {
    "low": "Bajo",
    "medium": "Medio",
    "high": "Alto",
}


def _crowd_label(raw: str) -> str:
    """Translate a crowd level key to its Spanish display label."""
    return _CROWD_LABELS.get(str(raw).lower(), raw.capitalize())


def _open_label(probability: float) -> str:
    """Return a human-readable open/closed label based on probability."""
    if probability >= 0.70:
        return "Abierta"
    if probability >= 0.40:
        return "Probable apertura"
    return "Cerrada"


def _extract_station_predictions(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return the per-station prediction map."""
    stations = payload.get("stations")
    if isinstance(stations, dict):
        return stations
    return {}


def _message_title(station_name: str, prediction_date: str | None) -> str:
    """Return the station header including the prediction date when known."""
    if prediction_date:
        return f"{station_name} - Predicción para {prediction_date}"
    return f"{station_name} - Predicción para mañana"


def format_station_prediction(
    station_key: str,
    prediction: dict[str, Any],
    prediction_date: str | None = None,
) -> str:
    """Build the Telegram HTML message for a single station prediction.

    Args:
        station_key: One of 'pajares', 'sanisidro', 'fuentes'.
        prediction: Sub-dictionary for this station from SQLite.
        prediction_date: ISO date string for the prediction target day.

    Returns:
        Formatted string ready to be sent with ParseMode.HTML.
    """
    meta = STATIONS[station_key]
    station_name = meta["name"]
    max_km = meta["max_km"]

    open_prob = float(prediction.get("open_probability", 0.0))
    km_open = float(prediction.get("km_open", 0.0))
    crowd_raw = str(prediction.get("crowd_level", "unknown"))

    weather_summary = prediction.get("weather_summary")
    source = str(
        prediction.get("prediction_source", "predicción híbrida (reglas + ML)")
    )

    open_pct = int(round(open_prob * 100))
    open_str = f"{_open_label(open_prob)} ({open_pct}% probabilidad)"

    crowd_str = _crowd_label(crowd_raw)
    km_str = f"{km_open:.1f} / {max_km:.1f}"

    weather_block = ""
    if weather_summary:
        weather_block = f"\n<b>Tiempo previsto:</b>\n{weather_summary}\n"

    overrides = prediction.get("rule_overrides") or []
    reasons_block = ""
    if overrides:
        reasons_block = "\n<b>Notas:</b>\n" + "\n".join(f"• {reason}" for reason in overrides) + "\n"

    message = (
        f"<b>{_message_title(station_name, prediction_date)}</b>\n"
        f"\n"
        f"Estado: {open_str}\n"
        f"Km esquiables: {km_str}\n"
        f"Nivel de afluencia: {crowd_str}\n"
        f"{weather_block}"
        f"{reasons_block}"
        f"\n<i>Fuente: {source}</i>"
    )

    return message


def _no_prediction_message(station_name: str) -> str:
    """Return a friendly error message when prediction data is unavailable."""
    return (
        f"Lo siento, no hay predicción disponible para <b>{station_name}</b> en este "
        f"momento.\n\n"
        f"<i>El pipeline de datos se ejecuta diariamente. "
        f"Inténtalo de nuevo más tarde.</i>"
    )


def _unavailable_message() -> str:
    """Return a message when published predictions cannot be loaded at all."""
    return (
        "No se han podido cargar las predicciones.\n\n"
        "<i>Asegúrate de que el pipeline diario se ha ejecutado correctamente. "
        "Inténtalo de nuevo más tarde.</i>"
    )


# ---------------------------------------------------------------------------
# Command handlers
# ---------------------------------------------------------------------------


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle the /start command with a welcome message."""
    text = (
        "<b>¡Bienvenido al bot de predicción de estaciones de esquí!</b>\n\n"
        "Este bot te informa sobre las condiciones previstas para el día "
        "siguiente en tres estaciones de esquí del norte de España:\n\n"
        "  - <b>Valgrande-Pajares</b>\n"
        "  - <b>San Isidro</b>\n"
        "  - <b>Fuentes de Invierno</b>\n\n"
        "Las predicciones combinan reglas operacionales y modelos de "
        "aprendizaje automático basados en datos meteorológicos.\n\n"
        "Escribe /help para ver los comandos disponibles."
    )
    await update.message.reply_text(text, parse_mode=ParseMode.HTML)


async def cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle the /help command with a list of available commands."""
    text = (
        "<b>Comandos disponibles:</b>\n\n"
        "/pajares — Predicción para Valgrande-Pajares\n"
        "/sanisidro — Predicción para San Isidro\n"
        "/fuentes — Predicción para Fuentes de Invierno\n"
        "/all — Predicciones para las tres estaciones\n"
        "/help — Mostrar esta ayuda\n"
    )
    await update.message.reply_text(text, parse_mode=ParseMode.HTML)


async def _send_station(
    update: Update,
    station_key: str,
) -> None:
    """Fetch and send the prediction for a single station.

    Args:
        update: Telegram Update object.
        station_key: One of 'pajares', 'sanisidro', 'fuentes'.
    """
    station_name = STATIONS[station_key]["name"]
    predictions = load_predictions()

    if predictions is None:
        text = _unavailable_message()
        await update.message.reply_text(text, parse_mode=ParseMode.HTML)
        return

    station_predictions = _extract_station_predictions(predictions)
    station_pred = station_predictions.get(station_key)
    if not station_pred:
        logger.warning("No hay entrada de predicción para la estación '%s'", station_key)
        text = _no_prediction_message(station_name)
        await update.message.reply_text(text, parse_mode=ParseMode.HTML)
        return

    try:
        text = format_station_prediction(
            station_key,
            station_pred,
            predictions.get("prediction_date"),
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("Error al formatear la predicción para '%s': %s", station_key, exc)
        text = _no_prediction_message(station_name)

    await update.message.reply_text(text, parse_mode=ParseMode.HTML)


async def cmd_pajares(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle the /pajares command — prediction for Valgrande-Pajares."""
    logger.info("El usuario %s solicitó /pajares", update.effective_user.id)
    await _send_station(update, "pajares")


async def cmd_sanisidro(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle the /sanisidro command — prediction for San Isidro."""
    logger.info("El usuario %s solicitó /sanisidro", update.effective_user.id)
    await _send_station(update, "sanisidro")


async def cmd_fuentes(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle the /fuentes command — prediction for Fuentes de Invierno."""
    logger.info("El usuario %s solicitó /fuentes", update.effective_user.id)
    await _send_station(update, "fuentes")


async def cmd_all(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle the /all command — predictions for all three stations."""
    logger.info("El usuario %s solicitó /all", update.effective_user.id)
    for station_key in ("pajares", "sanisidro", "fuentes"):
        await _send_station(update, station_key)


# ---------------------------------------------------------------------------
# Bot entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Build and start the Telegram bot using long-polling.

    Reads the bot token from the TELEGRAM_BOT_TOKEN environment variable.
    Raises:
        EnvironmentError: If TELEGRAM_BOT_TOKEN is not set.
    """
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        raise EnvironmentError(
            "La variable de entorno TELEGRAM_BOT_TOKEN no está definida. "
            "Configura el token del bot antes de iniciar."
        )

    logger.info("Iniciando bot de predicción de esquí...")

    app = Application.builder().token(token).build()

    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("help", cmd_help))
    app.add_handler(CommandHandler("pajares", cmd_pajares))
    app.add_handler(CommandHandler("sanisidro", cmd_sanisidro))
    app.add_handler(CommandHandler("fuentes", cmd_fuentes))
    app.add_handler(CommandHandler("all", cmd_all))

    logger.info("Bot listo. Esperando mensajes...")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
