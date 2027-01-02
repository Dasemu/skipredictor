"""Offline tests for the neural forecaster (no network, tiny synthetic corpus)."""

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from neural import infonieve, store, weather
from neural.dataset import CONTEXT_FEATURES, FUTURE_FEATURES, HORIZON, PAST, PAST_FEATURES, build_samples

torch = pytest.importorskip("torch")

HEADER = ("date\tclosedflag\tturisticoflag\tkmtotal\tkmopen\tpistastotal\tpistasopen\tespesormin\t"
          "espesormax\tcalidadnieve\tkmprocessed\tpistasprocessed\tminprocessed\tmaxprocessed\tidestado\n")


def _row(date, closedflag="", km_open="", status="", depth=""):
    return f"{date}\t{closedflag}\t\t20\t{km_open}\t10\t\t{depth}\t{depth}\t\t\t\t\t\t{status}\n"


def test_history_distinguishes_closures_gaps_and_future_days():
    text = HEADER + "".join([
        _row("2024-12-01", closedflag="0"),               # before the season: closed
        _row("2024-12-02", km_open="5", status="1", depth="40"),
        _row("2024-12-03", closedflag="0"),               # silent day between open days: gap
        _row("2024-12-04", km_open="8", status="1"),
        _row("2024-12-05", closedflag="0", status="2"),   # explicit closure
        _row("2024-12-06", km_open="8", status="1"),
        _row("2024-12-07"),                               # not published yet
    ])
    frame = infonieve.parse_history_tsv(text, "demo", 2024).set_index("date")
    assert frame["is_open"].tolist() == [0, 1, 0, 1, 0, 1, 0]
    assert frame["reported"].tolist() == [1, 1, 0, 1, 1, 1, 0]
    assert frame.loc["2024-12-05", "km_open"] == 0
    assert np.isnan(frame.loc["2024-12-03", "km_open"])
    assert frame.loc["2024-12-02", "depth_max"] == 40


def test_history_ignores_non_tsv_payload():
    assert infonieve.parse_history_tsv("<html>error</html>", "demo", 2024).empty


def test_station_pages_and_live_status_are_parsed():
    history = ('<h1>Histórico de nieve de Demo Ski</h1> load("estacion-esqui.historico-nieve.div.php?id=42&tab=x")'
               " Leaflet.marker([42.5, -1.25],{title:'x'})")
    sheet = "<p>Cota M&aacute;xima: 2.100 m. Cota M&iacute;nima 1.450 m.</p>"
    station = infonieve.parse_station_pages("demo", history, sheet)
    assert station["infonieve_id"] == 42
    assert (station["lat"], station["lon"]) == (42.5, -1.25)
    assert (station["elev_min"], station["elev_max"]) == (1450, 2100)

    page = ('<span class="box_est_parte_est"><b class="r" style="x">Abierta</b></span>'
            '<span class="box_est_parte_fec">Sábado 02/01/2027</span>'
            'Kilómetros<br /><strong class="f">12,5</strong><em>/22,58</em>'
            'Nieve<br /><strong class="f">20-60</strong>')
    live = infonieve.parse_live_status(page, "demo")
    assert live["date"] == "2027-01-02" and live["season"] == 2026
    assert live["is_open"] == 1 and live["km_open"] == 12.5 and live["km_total"] == 22.58
    assert (live["depth_min"], live["depth_max"]) == (20, 60)


def test_era5_files_use_year_files_then_chunks():
    names = ["year_2020.om", "year_2021.om", "chunk_904.om", "chunk_905.om", "chunk_906.om"]
    files = weather.era5_files(names, dt.date(2021, 12, 1), dt.date(2022, 1, 25))
    assert [name for name, _ in files] == ["year_2021.om", "chunk_904.om", "chunk_905.om"]
    assert files[1][1] == dt.datetime(1970, 1, 1) + dt.timedelta(hours=904 * 504)


def test_daily_aggregation_and_lapse_rate():
    index = pd.date_range("2024-01-01", periods=48, freq="h")
    cell = (532, 697)
    column = pd.MultiIndex.from_tuples([cell])
    const = lambda value: pd.DataFrame(np.full((48, 1), value, "float32"), index, column)  # noqa: E731
    hourly = {var: const(1.0) for var in weather.ERA5_VARS}
    hourly["temperature_2m"] = pd.DataFrame(np.arange(48, dtype="float32")[:, None], index, column)
    hourly["wind_u_component_10m"], hourly["wind_v_component_10m"] = const(3.0), const(4.0)
    daily = weather.daily_from_hourly(hourly)
    assert daily["temp_max"][cell].tolist() == [23, 47]
    assert daily["precip"][cell].tolist() == [24, 24]
    assert daily["wind_mean"][cell].tolist() == [5, 5]

    stations = pd.DataFrame([{"slug": "demo", "lat": 43.0, "lon": -5.75, "elev_min": 1500.0, "elev_max": 2500.0}])
    complete = pd.Series(True, index=daily["temp_max"].index)
    rows = weather.station_rows(daily, stations, {cell: 1000.0}, "era5", complete)
    # the station sits 1000 m above the grid cell: 6.5 degrees colder
    assert rows["temp_max"].tolist() == pytest.approx([16.5, 40.5])
    assert weather.grid_cell(43.0, -5.75) == cell


@pytest.fixture
def corpus(tmp_path):
    """Two stations, two seasons: open whenever the 3-day mean temperature is below zero."""
    conn = store.connect(tmp_path / "corpus.db")
    rng = np.random.default_rng(0)
    dates = pd.date_range("2022-09-01", "2024-05-31", freq="D")
    stations, weather_rows, status_rows = [], [], []
    for slug in ("alpha", "beta"):
        stations.append({"slug": slug, "infonieve_id": 1, "name": slug.title(), "country": "ES", "lat": 42.0,
                         "lon": 0.5, "elev_min": 1500.0, "elev_max": 2200.0, "km_total": 30.0})
        temp = 8 * np.cos((dates.dayofyear - 15) / 365.25 * 2 * np.pi + np.pi) + rng.normal(0, 3, len(dates))
        frame = pd.DataFrame({"slug": slug, "date": dates.strftime("%Y-%m-%d"), "temp_max": temp + 4,
                              "temp_min": temp - 4, "temp_mean": temp, "precip": 1.0,
                              "snowfall": (temp < 0).astype(float), "gust_max": 10.0, "wind_mean": 3.0,
                              "cloud_mean": 50.0, "radiation": 80.0, "dewpoint_mean": temp - 2, "source": "era5"})
        weather_rows.append(frame)
        cold = pd.Series(temp, dates).rolling(3, min_periods=1).mean() < 0
        season = np.where(dates.month >= 8, dates.year, dates.year - 1)
        in_season = (dates.month >= 11) | (dates.month <= 4)
        status_rows.append(pd.DataFrame({
            "slug": slug, "date": dates.strftime("%Y-%m-%d"), "season": season, "reported": 1,
            "is_open": cold.astype(int).to_numpy(), "km_open": np.where(cold, 15.0, 0.0), "km_total": 30.0,
            "depth_min": 20.0, "depth_max": 60.0, "status_code": np.where(cold, 1.0, 2.0)})[in_season])
    store.upsert(conn, "stations", pd.DataFrame(stations))
    store.upsert(conn, "weather_daily", pd.concat(weather_rows))
    store.upsert(conn, "status_daily", pd.concat(status_rows))
    return conn


def test_samples_have_expected_shapes_and_no_future_leak(corpus):
    samples, index = build_samples(corpus)
    n = len(samples)
    assert index == {"alpha": 1, "beta": 2}
    assert samples.past.shape == (n, PAST, len(PAST_FEATURES))
    assert samples.future.shape == (n, HORIZON, len(FUTURE_FEATURES))
    assert samples.context.shape == (n, len(CONTEXT_FEATURES))
    assert set(np.unique(samples.open[~np.isnan(samples.open)])) <= {0.0, 1.0}
    # the last past step is the anchor day itself: its status equals "open today"
    is_open = PAST_FEATURES.index("is_open")
    assert np.array_equal(samples.past[:, -1, is_open], samples.meta["open_today"].to_numpy("float32"))
    # the seasonal profile only uses earlier seasons: empty for the first one
    first = samples.meta["season"] == samples.meta["season"].min()
    assert np.isnan(samples.context[first.to_numpy(), CONTEXT_FEATURES.index("hist_open_rate")]).all()

    single, _ = build_samples(corpus, index, anchor_date="2024-01-15")
    assert len(single) == 2 and set(single.meta["date"]) == {"2024-01-15"}


def test_model_learns_saves_and_reloads(corpus, tmp_path):
    from neural import model as model_module
    from neural.predict import forecast
    from neural.train import fit, persistence, score, split_by_season

    samples, index = build_samples(corpus)
    season = samples.meta["season"].to_numpy()
    train, test = samples.subset(season == 2022), samples.subset(season == 2023)
    scaler = model_module.Scaler.fit(train)
    net, _ = fit(train, scaler, len(index), seed=0, epochs=6)
    prob, frac = model_module.predict([net], scaler, test)
    assert prob.shape == (len(test), HORIZON) and ((prob >= 0) & (prob <= 1)).all()
    metrics = score(test, prob, frac)
    assert metrics["day+1"]["accuracy"] > 0.75
    assert score(test, *persistence(test))["day+1"]["n"] == metrics["day+1"]["n"]

    path = tmp_path / "skinet.pt"
    model_module.save(path, [net], scaler, index, np.ones(HORIZON), {"note": "test"})
    models, scaler2, index2, temperature, info = model_module.load(path)
    again, _ = model_module.predict(models, scaler2, test, temperature)
    assert np.allclose(prob, again, atol=1e-5) and index2 == index and info["note"] == "test"

    table = forecast(corpus, path, anchor_date="2024-01-15")
    assert len(table) == 2 * HORIZON
    assert table["p_open"].between(0, 1).all() and (table["km_open"] <= table["km_total"]).all()

    with pytest.raises(ValueError):
        split_by_season(samples)  # two seasons are not enough for a held-out split


def test_season_in_progress_keeps_its_few_open_days(corpus):
    """A station that has just opened must not look closed all season."""
    station = store.read(corpus, "stations").iloc[0]
    weather_rows = pd.read_sql_query("SELECT * FROM weather_daily WHERE slug = 'alpha'", corpus)
    status = pd.DataFrame({"slug": "alpha", "date": pd.date_range("2024-01-10", periods=4).strftime("%Y-%m-%d"),
                           "season": 2023, "reported": 1, "is_open": 1, "km_open": 10.0, "km_total": 30.0,
                           "depth_min": 20.0, "depth_max": 40.0, "status_code": 1.0,
                           "pistes_open": 5.0, "pistes_total": 10.0, "snow_quality": "polvo"})
    from neural.dataset import station_frame
    assert station_frame(station, status, weather_rows)["is_open"].sum() == 0
    assert station_frame(station, status, weather_rows, current_season=2023)["is_open"].sum() >= 4


def test_calendar_marks_bridges_and_easter():
    from neural.calendar_features import day_features
    december = day_features(pd.date_range("2026-12-04", "2026-12-09"), "ES")
    # Saturday to Tuesday 8 December (holiday), with Monday as a bridge
    assert december["long_weekend"].tolist() == [0, 1, 1, 1, 1, 0]
    assert december["days_to_easter"].iloc[0] > 3  # counts towards Easter 2027, not the past one
    easter = day_features(pd.date_range("2027-03-25", "2027-03-30"), "ES")
    assert easter["holiday"].tolist() == [1, 1, 0, 0, 1, 0]
    assert easter["easter_week"].tolist() == [1, 1, 1, 1, 1, 0]


def test_forecast_corruption_grows_with_lead_and_keeps_inputs(tmp_path):
    from neural import forecast_error
    from neural.dataset import FUTURE_FEATURES, Samples, corrupt_forecast
    conn = store.connect(tmp_path / "c.db")
    sigma = forecast_error.error_sigma(conn)  # nothing archived yet: default growth curve
    assert list(sigma.index) == list(range(1, 8)) and (sigma.diff().dropna() >= 0).all().all()

    n, rng = 4000, np.random.default_rng(0)
    future = np.zeros((n, 7, len(FUTURE_FEATURES)), "float32")
    future[..., FUTURE_FEATURES.index("h_known")] = 1.0
    samples = Samples(np.zeros((n, 1, 1), "float32"), future, np.zeros((n, 1), "float32"),
                              np.zeros(n, "int64"), np.zeros((n, 7), "float32"),
                              np.zeros((n, 7), "float32"), pd.DataFrame({"slug": ["x"] * n}))
    noisy = corrupt_forecast(samples, sigma, rng, drop_fine_tail=0.5)
    temp = FUTURE_FEATURES.index("temp_mean")
    spread = noisy.future[..., temp].std(axis=0)
    assert spread[6] > 2 * spread[0] and abs(spread[0] - sigma.loc[1, "temp_mean"]) < 0.1
    # the 9 km copy of the forecast is wrong in the same way
    fine = FUTURE_FEATURES.index("h_temp_mean")
    assert np.allclose(noisy.future[:, :5, fine], noisy.future[:, :5, temp])
    assert (noisy.future[..., FUTURE_FEATURES.index("precip")] >= 0).all()
    dropped = noisy.future[:, 6, FUTURE_FEATURES.index("h_known")] == 0
    assert 0.4 < dropped.mean() < 0.6 and np.isnan(noisy.future[dropped, 6, fine]).all()
    assert samples.future[..., temp].max() == 0  # the original is untouched
