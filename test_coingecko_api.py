#!/usr/bin/env python3
"""Safely test CoinGecko Demo API and fetch BTC/ETH/SOL daily history.

Put this file in the project root (next to .env, requirements.txt, agent/).
Run: python test_coingecko_api.py

The API key is loaded from .env and is never printed or saved in output files.
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
BASE_URL = "https://api.coingecko.com/api/v3"
ASSETS = ("bitcoin", "ethereum", "solana")
HISTORY_DAYS = 365
OUTPUT_DIR = PROJECT_ROOT / "data" / "raw" / "coingecko"


def api_request(endpoint: str, params: dict[str, Any] | None = None) -> Any:
    key = os.getenv("COINGECKO_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "COINGECKO_API_KEY is empty. Check the .env file in the project root."
        )

    query = f"?{urlencode(params or {})}" if params else ""
    request = Request(
        f"{BASE_URL}{endpoint}{query}",
        headers={
            "accept": "application/json",
            "x-cg-demo-api-key": key,
            "user-agent": "HKUST-MSBD5017-Trade2-Research-Agent/1.0",
        },
        method="GET",
    )
    try:
        with urlopen(request, timeout=30) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        detail = ""
        try:
            body = json.loads(exc.read().decode("utf-8"))
            detail = str(
                body.get("error", body.get("status", {}).get("error_message", ""))
            )
        except Exception:
            pass
        hints = {
            401: "API key invalid or not accepted. Check the new Demo key in .env.",
            403: "This endpoint may not be available on the current plan.",
            429: "Rate limit reached. Wait a minute and retry.",
        }
        message = hints.get(exc.code, "Check CoinGecko API status and parameters.")
        if detail:
            message += f" Details: {detail}"
        raise RuntimeError(f"CoinGecko HTTP {exc.code}: {message}") from None
    except URLError as exc:
        raise RuntimeError(f"Network error contacting CoinGecko: {exc.reason}") from None


def to_daily_frame(payload: dict[str, Any]) -> pd.DataFrame:
    prices = payload.get("prices") or []
    if not prices:
        raise ValueError("CoinGecko returned no price observations.")

    frame = pd.DataFrame(prices, columns=["timestamp_ms", "prices"])
    for key, column in (
        ("market_caps", "market_caps"),
        ("total_volumes", "total_volumes"),
    ):
        rows = payload.get(key) or []
        if rows:
            extra = pd.DataFrame(rows, columns=["timestamp_ms", column])
            frame = frame.merge(extra, on="timestamp_ms", how="left")

    frame["date"] = (
        pd.to_datetime(frame["timestamp_ms"], unit="ms", utc=True)
        .dt.tz_convert(None)
        .dt.normalize()
    )
    frame = (
        frame.drop(columns=["timestamp_ms"])
        .sort_values("date")
        .drop_duplicates(subset="date", keep="last")
        .set_index("date")
    )
    for column in frame.columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.replace([float("inf"), float("-inf")], pd.NA)
    frame = frame.dropna(subset=["prices"])
    if (frame["prices"] <= 0).any():
        raise ValueError("Non-positive prices found; refusing to save the data.")
    return frame


def check_quant_readiness(frame: pd.DataFrame) -> dict[str, Any]:
    try:
        from crypto_quant.config import DEFAULT_CONFIG
        from crypto_quant.features import build_dataset
        from crypto_quant.validation import purged_walk_forward

        panel = build_dataset(
            market=frame,
            horizon=DEFAULT_CONFIG.horizon,
            annualisation=DEFAULT_CONFIG.annualisation,
        )
        n_samples = len(panel.X)
        try:
            folds = purged_walk_forward(
                n_samples, DEFAULT_CONFIG, dates=panel.X.index
            )
            return {
                "usable_supervised_samples": n_samples,
                "walk_forward_ready": True,
                "folds": len(folds),
                "reason": "",
            }
        except ValueError as exc:
            return {
                "usable_supervised_samples": n_samples,
                "walk_forward_ready": False,
                "folds": 0,
                "reason": str(exc),
            }
    except Exception as exc:
        return {
            "usable_supervised_samples": None,
            "walk_forward_ready": False,
            "folds": 0,
            "reason": f"Local Quant readiness check unavailable: {exc}",
        }


def main() -> int:
    load_dotenv(PROJECT_ROOT / ".env")
    key = os.getenv("COINGECKO_API_KEY", "").strip()
    if not key:
        print("[FAIL] COINGECKO_API_KEY is empty.")
        print("       Fill COINGECKO_API_KEY=... in the project-root .env file.")
        return 1

    print("CoinGecko Demo API test")
    print("API key loaded: yes (value hidden)")
    print("Testing authentication...")
    try:
        test_price = api_request(
            "/simple/price",
            {
                "ids": "bitcoin",
                "vs_currencies": "usd",
            },
        )
        print(f"[PASS] Authentication: BTC = ${test_price['bitcoin']['usd']}")

        print("\nTesting current BTC / ETH / SOL market data...")
        markets = api_request(
            "/coins/markets",
            {"vs_currency": "usd", "ids": ",".join(ASSETS)},
        )
        by_id = {item.get("id"): item for item in markets}
        missing = [asset for asset in ASSETS if asset not in by_id]
        if missing:
            raise RuntimeError(f"Market endpoint omitted: {', '.join(missing)}")
        for asset in ASSETS:
            price = by_id[asset].get("current_price")
            if price is None:
                print(f"[WARN] {asset.upper()}: current price unavailable")
            else:
                print(f"[PASS] {asset.upper()} current price: ${price:,.4f}")

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        summary: dict[str, Any] = {
            "tested_at_utc": datetime.now(timezone.utc).isoformat(),
            "api_key_loaded": True,
            "api_key_value_saved": False,
            "history_days_requested": HISTORY_DAYS,
            "assets": {},
        }

        print(f"\nFetching up to {HISTORY_DAYS} days of daily historical data...")
        all_history_ok = True
        for index, asset in enumerate(ASSETS):
            try:
                payload = api_request(
                    f"/coins/{asset}/market_chart",
                    {
                        "vs_currency": "usd",
                        "days": str(HISTORY_DAYS),
                        "precision": "full",
                    },
                )
                frame = to_daily_frame(payload)
                csv_path = OUTPUT_DIR / f"{asset}_daily_365d.csv"
                frame.to_csv(csv_path, index_label="date")
                readiness = check_quant_readiness(frame)
                summary["assets"][asset] = {
                    "rows": int(len(frame)),
                    "start_date": frame.index.min().date().isoformat(),
                    "end_date": frame.index.max().date().isoformat(),
                    "columns": list(frame.columns),
                    "csv_path": str(csv_path.relative_to(PROJECT_ROOT)),
                    "quant_readiness": readiness,
                }
                print(
                    f"[PASS] {asset.upper()}: {len(frame)} daily rows "
                    f"({frame.index.min().date()} to {frame.index.max().date()})"
                )
                print(
                    "       Quant usable samples: "
                    f"{readiness['usable_supervised_samples']} ; "
                    f"walk-forward ready: {readiness['walk_forward_ready']}"
                )
                if readiness["reason"]:
                    print(f"       Note: {readiness['reason']}")
            except Exception as exc:
                all_history_ok = False
                summary["assets"][asset] = {"error": str(exc)}
                print(f"[FAIL] {asset.upper()} historical data: {exc}")
            if index < len(ASSETS) - 1:
                time.sleep(1)

        summary_path = OUTPUT_DIR / "api_test_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nSummary saved: {summary_path.relative_to(PROJECT_ROOT)}")
        if all_history_ok:
            print("[PASS] All three historical data requests succeeded.")
            print("[NOTE] API success does not guarantee enough samples for the Quant experiment.")
            return 0
        print("[FAIL] One or more historical data requests failed.")
        return 1

    except Exception as exc:
        print(f"[FAIL] {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
