"""Hand-written factors: the original feature set rewritten as formulas over level-0 fields,
plus cross-market (US, SOX, ADR) and industry-relative ideas. Formulas are self-contained
(they reference only level-0 fields), so any of them can enter or leave the pool alone."""
from src.core.miner import Miner

# building blocks (text macros); row t of every field = value known before day t's open
R_INTRA = "(F0004 / F0001 - 1)"              # previous day's open->close
R_GAP = "(F0001 / delay(F0004, 1) - 1)"      # previous day's opening gap
R_CC = "pct(F0004, 1)"                       # previous day's close-to-close
V20 = "ts_mean(F0005, 20)"                   # 20-day average volume
MKT = f"cs_mean({R_INTRA})"                  # previous day's average open->close of the 100 stocks
NDX, SPX, SOX = "pct(F0024, 1)", "pct(F0023, 1)", "pct(F0026, 1)"   # last US session's moves
NVDA, AAPL = "pct(F0031, 1)", "pct(F0032, 1)"


def us_exposure(us_ret):
    """sensitivity of the stock's open->close to a US move (250 days) x last night's move"""
    return f"ts_beta({R_INTRA}, delay({us_ret}, 1), 250) * {us_ret}"


HAND = [
    # --- previous day's bar
    ("intra_1", R_INTRA, "previous day's open->close return"),
    ("gap_1", R_GAP, "previous day's opening gap"),
    ("ret_1", R_CC, "previous day's close-to-close return"),
    ("range_1", "(F0002 - F0003) / F0001", "previous day's high-low range"),
    ("upper_shadow", "(F0002 - max(F0001, F0004)) / F0001", "upper wick"),
    ("lower_shadow", "(min(F0001, F0004) - F0003) / F0001", "lower wick"),
    ("close_pos", "(F0004 - F0003) / (F0002 - F0003)", "where the close sat in the day's range"),
    # --- momentum / reversal
    ("mom_5", "pct(F0004, 5)", "5-day return"),
    ("mom_20", "pct(F0004, 20)", "20-day return"),
    ("mom_60", "pct(F0004, 60)", "60-day return"),
    # --- long-run intraday vs overnight tendencies (Lou, Polk & Skouras 2019)
    ("intra_mean_20", f"ts_mean({R_INTRA}, 20)", "20-day mean open->close"),
    ("intra_mean_60", f"ts_mean({R_INTRA}, 60)", "60-day mean open->close"),
    ("intra_mean_250", f"ts_mean({R_INTRA}, 250)", "250-day mean open->close"),
    ("intra_mean_500", f"ts_mean({R_INTRA}, 500)", "500-day mean open->close"),
    ("gap_mean_5", f"ts_mean({R_GAP}, 5)", "5-day mean opening gap"),
    ("gap_mean_20", f"ts_mean({R_GAP}, 20)", "20-day mean opening gap"),
    ("gap_mean_60", f"ts_mean({R_GAP}, 60)", "60-day mean opening gap"),
    ("gap_mean_250", f"ts_mean({R_GAP}, 250)", "250-day mean opening gap"),
    ("tug_of_war_250", f"ts_mean({R_INTRA}, 250) - ts_mean({R_GAP}, 250)", "intraday minus overnight, 250 days"),
    ("up_rate_20", f"ts_mean(sign({R_INTRA}), 20)", "share of up days minus down days, 20 days"),
    # --- volatility
    ("vol_20", f"ts_std({R_CC}, 20)", "20-day volatility"),
    ("vol_60", f"ts_std({R_CC}, 60)", "60-day volatility"),
    ("vol_ratio", f"ts_std({R_CC}, 20) / ts_std({R_CC}, 60)", "short vs long volatility"),
    ("atr_n", "F0016 / F0004", "ATR relative to price"),
    # --- volume / liquidity
    ("volume_rel", f"F0005 / {V20}", "volume vs its 20-day average"),
    ("trades_rel", "F0006 / ts_mean(F0006, 20)", "number of trades vs 20-day average"),
    ("value_20", "slog(ts_mean(F0007, 20))", "log 20-day traded value (size/liquidity)"),
    # --- institutional flows (scaled by 20-day volume)
    ("foreign_flow_1", f"F0008 / {V20}", "foreign net buy, previous day"),
    ("foreign_flow_5", f"ts_sum(F0008 / {V20}, 5)", "foreign net buy, 5 days"),
    ("trust_flow_1", f"F0009 / {V20}", "investment trust net buy, previous day"),
    ("trust_flow_5", f"ts_sum(F0009 / {V20}, 5)", "investment trust net buy, 5 days"),
    ("dealer_self_flow_1", f"F0010 / {V20}", "dealer own-account net buy, previous day"),
    ("dealer_hedge_flow_1", f"F0011 / {V20}", "dealer hedging net buy, previous day"),
    ("dealer_flow_5", f"ts_sum((F0010 + F0011) / {V20}, 5)", "dealer net buy, 5 days"),
    ("foreign_hold_chg_5", "delta(F0012, 5)", "5-day change in foreign holding %"),
    # --- provided indicators, normalized
    ("rsi_c", "F0013 / 100 - 0.5", "RSI 14, centered"),
    ("macd_n", "F0015 / F0004", "MACD histogram relative to price"),
    ("bb_pos", "(F0004 - F0018) / (F0017 - F0019)", "position within Bollinger bands"),
    ("sma_dev", "F0004 / F0014 - 1", "distance from 30-day average"),
    # --- market sensitivity
    ("beta_mkt_250", f"ts_beta({R_INTRA}, {MKT}, 250)", "beta of open->close to the 100-stock average, 250 days"),
    ("beta_mkt_60", f"ts_beta({R_INTRA}, {MKT}, 60)", "same, 60 days"),
    # --- cross-market: last night's US session, per stock
    ("us_exp_nasdaq", us_exposure(NDX), "expected reaction to last night's Nasdaq move"),
    ("us_exp_sox", us_exposure(SOX), "expected reaction to last night's SOX move"),
    ("us_exp_nvda", us_exposure(NVDA), "expected reaction to last night's NVIDIA move"),
    ("us_exp_aapl", us_exposure(AAPL), "expected reaction to last night's Apple move"),
    ("adr_excess", f"fill0(pct(F0040, 1) - {NDX})", "own ADR's move beyond Nasdaq last night (0 if no ADR)"),
    ("adr_vs_local", f"fill0(pct(F0040, 1) - {R_CC})", "own ADR's move minus the stock's own previous-day move (0 if no ADR)"),
    # --- industry-relative (TWSE / TPEx industry codes)
    ("ind_gap_rel", f"ind_demean({R_GAP})", "previous day's gap vs its industry"),
    ("ind_intra_rel_5", f"ind_demean(ts_mean({R_INTRA}, 5))", "5-day open->close vs its industry"),
    ("ind_mom_rel_20", "ind_demean(pct(F0004, 20))", "20-day return vs its industry"),
    ("ind_flow_rel_5", f"ind_demean(ts_sum(F0008 / {V20}, 5))", "5-day foreign flow vs its industry"),
    ("ind_intra_1", f"ind_mean({R_INTRA})", "industry's previous-day open->close (peer lead-lag)"),
    # --- market-wide (same for every stock)
    ("mkt_intra_1", MKT, "previous day's average open->close"),
    ("nasdaq_ret", NDX, "last US session: Nasdaq return"),
    ("spx_ret", SPX, "last US session: S&P 500 return"),
    ("sox_ret", SOX, "last US session: SOX return"),
    ("nvda_ret", NVDA, "last US session: NVIDIA return"),
    ("sox_minus_nasdaq", f"{SOX} - {NDX}", "last US session: semis vs Nasdaq"),
    ("vix_chg", "pct(F0025, 1)", "last US session: VIX change"),
    ("tx_oi_chg", "delta(F0022, 1) / 100000", "change in foreign net futures position"),
    ("taiex_ret", "pct(F0020, 1)", "previous day's TAIEX return"),
    ("kospi_ret", "pct(F0021, 1)", "previous day's KOSPI return"),
]


class HandMiner(Miner):
    def run(self, store, budget=None):
        return [dict(name=n, formula=f, description=d) for n, f, d in HAND][:budget]


MINERS = {"hand": HandMiner}
