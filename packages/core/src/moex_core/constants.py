"""Constants for MOEX trading bot."""

from enum import Enum


class Sector(str, Enum):
    """Sector classification for MOEX tickers."""
    ENERGY = "Energy"
    FINANCIALS = "Financials"
    METALS_MINING = "Metals/Mining"
    TECH = "Tech"
    RETAIL = "Retail"
    TELECOM = "Telecom"
    TRANSPORT = "Transport"
    EXCHANGE = "Exchange"
    REAL_ESTATE = "Real Estate"


# 20 allowed tickers
ALLOWED_TICKERS: list[str] = [
    "LKOH",   # Lukoil - Energy
    "SBER",   # Sberbank - Financials
    # "ROSN",   # Rosneft - Energy
    # "GAZP",   # Gazprom - Energy
    # "VTBR",   # VTB Bank - Financials
    # "YDEX",   # Yandex - Tech
    # "PLZL",   # Polyus Gold - Metals/Mining
    # "T",      # T-Bank (Tinkoff) - Financials
    # "NVTK",   # Novatek - Energy
    # "X5",     # X5 Retail Group - Retail
    # "GMKN",   # Nornickel - Metals/Mining
    # "MGNT",   # Magnit - Retail
    # "ALRS",   # Alrosa - Metals/Mining
    # "AFLT",   # Aeroflot - Transport
    # "CHMF",   # Severstal - Metals/Mining
    # "NLMK",   # NLMK - Metals/Mining
    # "MOEX",   # Moscow Exchange - Exchange
    # "SNGSP",  # Surgutneftegaz Pref - Energy
    # "MTSS",   # MTS - Telecom
    # "PIKK",   # PIK Group - Real Estate
]

# Sector mapping for each ticker
TICKER_SECTORS: dict[str, Sector] = {
    "LKOH": Sector.ENERGY,
    "SBER": Sector.FINANCIALS,
    "ROSN": Sector.ENERGY,
    "GAZP": Sector.ENERGY,
    "VTBR": Sector.FINANCIALS,
    "YDEX": Sector.TECH,
    "PLZL": Sector.METALS_MINING,
    "T": Sector.FINANCIALS,
    "NVTK": Sector.ENERGY,
    "X5": Sector.RETAIL,
    "GMKN": Sector.METALS_MINING,
    "MGNT": Sector.RETAIL,
    "ALRS": Sector.METALS_MINING,
    "AFLT": Sector.TRANSPORT,
    "CHMF": Sector.METALS_MINING,
    "NLMK": Sector.METALS_MINING,
    "MOEX": Sector.EXCHANGE,
    "SNGSP": Sector.ENERGY,
    "MTSS": Sector.TELECOM,
    "PIKK": Sector.REAL_ESTATE,
}

# Correlated ticker groups (max 3 from any group can be held simultaneously)
CORRELATED_GROUPS: list[set[str]] = [
    {"LKOH", "ROSN", "GAZP", "NVTK", "SNGSP"},  # Oil & Gas
    {"CHMF", "NLMK"},  # Steel
    {"SBER", "VTBR", "T"},  # Banks
]

