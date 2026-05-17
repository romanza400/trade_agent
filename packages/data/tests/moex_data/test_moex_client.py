import pytest

from datetime import datetime
from decimal import Decimal

from moex_data.moex_client import MoexISSClient


def test_parse_candles_response_parses_extended_json_block():
    # Avoid calling __init__ (it depends on moex_core settings); this method doesn't use settings.
    client = MoexISSClient.__new__(MoexISSClient)
    data = [{'charsetinfo': {'name': 'utf-8'}}, {'candles': [
        {'begin': '2026-03-16 06:00:00', 'close': 5829, 'end': '2026-03-16 06:59:59', 'high': 5829, 'low': 5829,
         'open': 5829, 'value': 9687798, 'volume': 1662},
        {'begin': '2026-03-16 07:00:00', 'close': 5824, 'end': '2026-03-16 07:59:59', 'high': 5839, 'low': 5821,
         'open': 5829, 'value': 153955722.5, 'volume': 26409},
        {'begin': '2026-04-17 12:00:00', 'close': 5366, 'end': '2026-04-17 12:59:59', 'high': 5367, 'low': 5355,
         'open': 5364, 'value': 127774445.5, 'volume': 23836},
        {'begin': '2026-04-17 13:00:00', 'close': 5364, 'end': '2026-04-17 13:59:59', 'high': 5373.5, 'low': 5362,
         'open': 5365.5, 'value': 128717852.5, 'volume': 23977}]}]

    candles = client._parse_candles_response(data, ticker="SBER")

    assert len(candles) == 4
    c = candles[3]
    assert c.ticker == "SBER"
    assert c.timestamp == datetime.fromisoformat("2026-04-17 13:00:00")
    assert c.open == Decimal("5365.5")
    assert c.high == Decimal("5373.5")
    assert c.low == Decimal("5362")
    assert c.close == Decimal("5364")
    assert c.volume == 23977
    assert c.value == Decimal("128717852.5")