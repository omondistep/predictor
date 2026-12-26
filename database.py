"""
SQLite database module for prediction storage, review, and calibration.

Stores every prediction with all scraped features, tracks actual results
after review, and supports model calibration based on historical accuracy.
"""

import sqlite3
import os
import re
import json
from datetime import datetime, timedelta
from pathlib import Path

DB_DIR = Path(__file__).parent
DB_PATH = DB_DIR / "history.db"

# A (league, market, probability-bucket) bias backed by fewer reviewed examples
# than this is noise, not evidence. Storing and applying corrections share this
# threshold so a thin bucket can never move a live probability.
MIN_BIAS_SAMPLES = 25

SCHEMA_TABLES = """
CREATE TABLE IF NOT EXISTS matches (
    id INTEGER PRIMARY KEY,
    forebet_url TEXT UNIQUE,
    home_team TEXT,
    away_team TEXT,
    league TEXT,
    match_date TEXT,
    match_time TEXT,

    -- Scraped features
    home_form TEXT,
    away_form TEXT,
    home_pos INTEGER,
    away_pos INTEGER,
    home_pts REAL,
    away_pts REAL,
    home_games_played INTEGER,
    away_games_played INTEGER,
    h2h_home_wins INTEGER,
    h2h_draws INTEGER,
    h2h_away_wins INTEGER,
    h2h_matches INTEGER,
    home_avg_goals_for REAL,
    home_avg_goals_against REAL,
    away_avg_goals_for REAL,
    away_avg_goals_against REAL,

    -- Scraped odds
    odds_home REAL,
    odds_draw REAL,
    odds_away REAL,
    odds_over25 REAL,
    odds_under25 REAL,
    odds_btts_yes REAL,
    odds_btts_no REAL,

    -- Forebet prediction
    forebet_pred TEXT,
    forebet_home_pct REAL,
    forebet_draw_pct REAL,
    forebet_away_pct REAL,
    forebet_over25_pct REAL,
    forebet_btts_yes_pct REAL,

    -- Our prediction
    our_prediction TEXT,
    our_confidence TEXT,
    our_score_lean TEXT,
    our_stake REAL DEFAULT 0,
    our_market TEXT,
    our_probability REAL,

    -- Which model method was used
    method_used TEXT,
    poisson_prob_home REAL,
    poisson_prob_draw REAL,
    poisson_prob_away REAL,
    ml_prob_home REAL,
    ml_prob_draw REAL,
    ml_prob_away REAL,
    ml_prob_over REAL,
    ml_prob_under REAL,
    forebet_prob_home REAL,
    forebet_prob_draw REAL,
    forebet_prob_away REAL,

    -- Actual result (filled on review)
    actual_home_goals INTEGER,
    actual_away_goals INTEGER,
    actual_result TEXT,
    reviewed INTEGER DEFAULT 0,

    -- Half-time scores
    ht_home_goals INTEGER,
    ht_away_goals INTEGER,

    -- Injury/suspension data (scraped from /en/injured-players)
    home_injured_total INTEGER DEFAULT 0,
    home_forwards_out INTEGER DEFAULT 0,
    home_midfielders_out INTEGER DEFAULT 0,
    home_defenders_out INTEGER DEFAULT 0,
    home_key_players_out INTEGER DEFAULT 0,
    home_suspended INTEGER DEFAULT 0,
    away_injured_total INTEGER DEFAULT 0,
    away_forwards_out INTEGER DEFAULT 0,
    away_midfielders_out INTEGER DEFAULT 0,
    away_defenders_out INTEGER DEFAULT 0,
    away_key_players_out INTEGER DEFAULT 0,
    away_suspended INTEGER DEFAULT 0,

    -- FBref xG data
    home_squad_xg REAL,
    home_squad_xga REAL,
    home_squad_xgd REAL,
    away_squad_xg REAL,
    away_squad_xga REAL,
    away_squad_xgd REAL,

    home_xg_proxy REAL,
    away_xg_proxy REAL,

    created_at TEXT DEFAULT (datetime('now')),
    reviewed_at TEXT
);

CREATE TABLE IF NOT EXISTS calibration_log (
    id INTEGER PRIMARY KEY,
    league TEXT,
    match_id INTEGER,
    our_prediction TEXT,
    actual_result TEXT,
    correct INTEGER,
    confidence TEXT,
    forebet_pred TEXT,
    forebet_correct INTEGER,
    method_used TEXT,
    market TEXT,
    stake REAL,
    odds REAL,
    created_at TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS league_stats (
    league TEXT PRIMARY KEY,
    total_predictions INTEGER DEFAULT 0,
    correct_predictions INTEGER DEFAULT 0,
    under25_pct REAL,
    btts_no_pct REAL,
    draw_pct REAL,
    home_win_pct REAL,
    last_updated TEXT
);

CREATE TABLE IF NOT EXISTS component_accuracy (
    component TEXT,
    league TEXT,
    market TEXT,
    total INTEGER DEFAULT 0,
    correct INTEGER DEFAULT 0,
    last_updated TEXT,
    PRIMARY KEY (component, league, market)
);

CREATE TABLE IF NOT EXISTS kelly_log (
    id INTEGER PRIMARY KEY,
    match_id INTEGER,
    market TEXT,
    pick TEXT,
    model_prob REAL,
    implied_prob REAL,
    kelly_stake REAL,
    odds REAL,
    result INTEGER,
    created_at TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS calibration_bias (
    id INTEGER PRIMARY KEY,
    league TEXT,
    market TEXT,
    threshold TEXT,
    bucket TEXT,
    predicted_mean REAL,
    actual_mean REAL,
    bias REAL,
    sample_count INTEGER DEFAULT 0,
    last_updated TEXT DEFAULT (datetime('now')),
    UNIQUE(league, market, threshold, bucket)
);

CREATE TABLE IF NOT EXISTS model_retrain_log (
    id INTEGER PRIMARY KEY,
    triggered_by TEXT,
    examples_before INTEGER,
    examples_after INTEGER,
    accuracy_1x2_before REAL,
    accuracy_1x2_after REAL,
    accuracy_ou_before REAL,
    accuracy_ou_after REAL,
    resolved_entries_after INTEGER,
    created_at TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS ml_league_accuracy (
    league TEXT,
    market TEXT,
    ml_correct INTEGER DEFAULT 0,
    ml_total INTEGER DEFAULT 0,
    poisson_correct INTEGER DEFAULT 0,
    poisson_total INTEGER DEFAULT 0,
    last_updated TEXT DEFAULT (datetime('now')),
    PRIMARY KEY (league, market)
);

CREATE TABLE IF NOT EXISTS signal_log (
    id INTEGER PRIMARY KEY,
    signal_source TEXT NOT NULL,
    signal_type TEXT NOT NULL,
    league TEXT NOT NULL,
    market TEXT NOT NULL,
    pick TEXT NOT NULL,
    probability REAL,
    confidence TEXT,
    match_id INTEGER,
    forebet_url TEXT,
    actual_result TEXT,
    correct INTEGER,
    resolved_at TEXT,
    created_at TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS signal_accuracy (
    signal_source TEXT NOT NULL,
    league TEXT NOT NULL,
    market TEXT NOT NULL,
    pick TEXT NOT NULL,
    confidence TEXT NOT NULL,
    total INTEGER DEFAULT 0,
    correct INTEGER DEFAULT 0,
    base_rate REAL DEFAULT 0,
    edge REAL DEFAULT 0,
    last_updated TEXT DEFAULT (datetime('now')),
    PRIMARY KEY (signal_source, league, market, pick, confidence)
);

CREATE INDEX IF NOT EXISTS idx_signal_log_source ON signal_log(signal_source);
CREATE INDEX IF NOT EXISTS idx_signal_log_match ON signal_log(match_id);
CREATE INDEX IF NOT EXISTS idx_signal_log_unresolved ON signal_log(match_id) WHERE actual_result IS NULL;
CREATE INDEX IF NOT EXISTS idx_signal_accuracy_source ON signal_accuracy(signal_source);


CREATE TABLE IF NOT EXISTS match_context (
    id INTEGER PRIMARY KEY,
    match_id INTEGER UNIQUE,
    forebet_url TEXT UNIQUE,
    home_team TEXT,
    away_team TEXT,
    league TEXT,
    competition_type TEXT DEFAULT 'league',       -- league | cup | playoff | friendly | international
    motivation_class TEXT DEFAULT 'medium',       -- high | medium | low | dead_rubber
    is_reserve_side INTEGER DEFAULT 0,            -- 0/1
    reserve_side TEXT,                            -- which side: 'home' | 'away' | None
    pro_vs_amateur INTEGER DEFAULT 0,             -- 0/1
    pro_side TEXT,                                -- which side is pro
    cup_round TEXT,                               -- R32, R16, QF, SF, Final, etc.
    table_pos_home INTEGER,
    table_pos_away INTEGER,
    table_pts_home REAL,
    table_pts_away INTEGER,
    table_mp_home INTEGER,
    table_mp_away INTEGER,
    table_gd_home INTEGER,
    table_gd_away INTEGER,
    form_home_w INTEGER DEFAULT 0,
    form_home_d INTEGER DEFAULT 0,
    form_home_l INTEGER DEFAULT 0,
    form_away_w INTEGER DEFAULT 0,
    form_away_d INTEGER DEFAULT 0,
    form_away_l INTEGER DEFAULT 0,
    form_home_goals_for INTEGER DEFAULT 0,
    form_home_goals_against INTEGER DEFAULT 0,
    form_away_goals_for INTEGER DEFAULT 0,
    form_away_goals_against INTEGER DEFAULT 0,
    h2h_home_wins INTEGER DEFAULT 0,
    h2h_draws INTEGER DEFAULT 0,
    h2h_away_wins INTEGER DEFAULT 0,
    h2h_matches INTEGER DEFAULT 0,
    h2h_last_result TEXT,                         -- W/D/L from home perspective
    h2h_last_score TEXT,
    data_quality_score REAL DEFAULT 0.5,          -- 0.0 to 1.0, how much we trust the inputs
    research_notes TEXT,
    last_updated TEXT DEFAULT (datetime('now')),
    FOREIGN KEY (match_id) REFERENCES matches(id)
);

CREATE INDEX IF NOT EXISTS idx_match_context_match ON match_context(match_id);
CREATE INDEX IF NOT EXISTS idx_match_context_url ON match_context(forebet_url);
CREATE INDEX IF NOT EXISTS idx_match_context_league ON match_context(league);


CREATE TABLE IF NOT EXISTS model_market_accuracy (
    model TEXT,
    market TEXT,
    total INTEGER DEFAULT 0,
    correct INTEGER DEFAULT 0,
    last_updated TEXT DEFAULT (datetime('now')),
    PRIMARY KEY (model, market)
);
"""

SCHEMA_INDEXES = """
CREATE INDEX IF NOT EXISTS idx_matches_league ON matches(league);
CREATE INDEX IF NOT EXISTS idx_matches_reviewed ON matches(reviewed);
CREATE UNIQUE INDEX IF NOT EXISTS idx_matches_forebet_url ON matches(forebet_url);
CREATE INDEX IF NOT EXISTS idx_calibration_league ON calibration_log(league);
CREATE INDEX IF NOT EXISTS idx_calibration_method ON calibration_log(method_used);
CREATE INDEX IF NOT EXISTS idx_signal_log_source ON signal_log(signal_source);
CREATE INDEX IF NOT EXISTS idx_signal_log_match ON signal_log(match_id);
CREATE INDEX IF NOT EXISTS idx_signal_accuracy_source ON signal_accuracy(signal_source);
"""


def get_db():
    conn = sqlite3.connect(str(DB_PATH), timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    _migrate(conn)
    return conn


def init_db():
    conn = get_db()
    # 1. Create tables (no-op if they exist)
    conn.executescript(SCHEMA_TABLES)
    # 2. Migrate existing tables that may be missing new columns
    _migrate(conn)
    # 3. Create indexes (after migration so new columns exist)
    conn.executescript(SCHEMA_INDEXES)
    conn.commit()
    conn.close()


_MIGRATIONS = [
    ("matches", "our_stake", "REAL DEFAULT 0"),
    ("matches", "our_market", "TEXT"),
    ("matches", "our_probability", "REAL"),
    ("matches", "method_used", "TEXT"),
    ("matches", "poisson_prob_home", "REAL"),
    ("matches", "poisson_prob_draw", "REAL"),
    ("matches", "poisson_prob_away", "REAL"),
    ("matches", "ml_prob_home", "REAL"),
    ("matches", "ml_prob_draw", "REAL"),
    ("matches", "ml_prob_away", "REAL"),
    ("matches", "ml_prob_over", "REAL"),
    ("matches", "ml_prob_under", "REAL"),
    ("matches", "ml_side", "TEXT"),
    ("matches", "ml_margin", "REAL"),
    ("matches", "forebet_prob_home", "REAL"),
    ("matches", "forebet_prob_draw", "REAL"),
    ("matches", "forebet_prob_away", "REAL"),
    ("matches", "h2h_goals_for", "INTEGER DEFAULT 0"),
    ("matches", "h2h_goals_against", "INTEGER DEFAULT 0"),
    ("matches", "h2h_avg_total_goals", "REAL DEFAULT 0"),
    ("matches", "h2h_weighted_form", "REAL DEFAULT 0.5"),
    ("matches", "home_home_avg_goals_for", "REAL"),
    ("matches", "home_home_avg_goals_against", "REAL"),
    ("matches", "away_away_avg_goals_for", "REAL"),
    ("matches", "away_away_avg_goals_against", "REAL"),
    ("matches", "home_home_matches", "INTEGER"),
    ("matches", "away_away_matches", "INTEGER"),
    ("matches", "home_over15_pct", "INTEGER"),
    ("matches", "home_under15_pct", "INTEGER"),
    ("matches", "away_over15_pct", "INTEGER"),
    ("matches", "away_under15_pct", "INTEGER"),
    ("matches", "home_over25_pct", "INTEGER"),
    ("matches", "home_under25_pct", "INTEGER"),
    ("matches", "away_over25_pct", "INTEGER"),
    ("matches", "away_under25_pct", "INTEGER"),
    ("matches", "home_over35_pct", "INTEGER"),
    ("matches", "home_under35_pct", "INTEGER"),
    ("matches", "away_over35_pct", "INTEGER"),
    ("matches", "away_under35_pct", "INTEGER"),
    ("matches", "home_btts_yes_pct", "INTEGER"),
    ("matches", "home_btts_no_pct", "INTEGER"),
    ("matches", "away_btts_yes_pct", "INTEGER"),
    ("matches", "away_btts_no_pct", "INTEGER"),
    ("matches", "home_scored_pct", "INTEGER"),
    ("matches", "home_conceded_pct", "INTEGER"),
    ("matches", "away_scored_pct", "INTEGER"),
    ("matches", "away_conceded_pct", "INTEGER"),
    ("matches", "home_total_shots_pg", "REAL"),
    ("matches", "home_shots_ontarget_pct", "INTEGER"),
    ("matches", "away_total_shots_pg", "REAL"),
    ("matches", "away_shots_ontarget_pct", "INTEGER"),
    ("matches", "home_clean_sheets_pct", "REAL"),
    ("matches", "away_clean_sheets_pct", "REAL"),
    ("matches", "home_possession_pct", "INTEGER"),
    ("matches", "away_possession_pct", "INTEGER"),
    ("matches", "home_passes_per_game", "REAL"),
    ("matches", "away_passes_per_game", "REAL"),
    ("matches", "home_pass_accuracy_pct", "INTEGER"),
    ("matches", "away_pass_accuracy_pct", "INTEGER"),
    ("matches", "home_total_attacks_pg", "REAL"),
    ("matches", "away_total_attacks_pg", "REAL"),
    ("matches", "home_dangerous_attacks_pg", "REAL"),
    ("matches", "away_dangerous_attacks_pg", "REAL"),
    ("matches", "home_corners_avg", "REAL"),
    ("matches", "away_corners_avg", "REAL"),
    ("matches", "home_fouls_avg", "REAL"),
    ("matches", "away_fouls_avg", "REAL"),
    ("matches", "home_yellow_cards_avg", "REAL"),
    ("matches", "away_yellow_cards_avg", "REAL"),
    ("matches", "home_total_shots", "INTEGER"),
    ("matches", "away_total_shots", "INTEGER"),
    ("matches", "home_clean_sheets", "INTEGER"),
    ("matches", "away_clean_sheets", "INTEGER"),
    ("matches", "ht_home_goals", "INTEGER"),
    ("matches", "ht_away_goals", "INTEGER"),
    ("matches", "home_injured_total", "INTEGER DEFAULT 0"),
    ("matches", "home_forwards_out", "INTEGER DEFAULT 0"),
    ("matches", "home_midfielders_out", "INTEGER DEFAULT 0"),
    ("matches", "home_defenders_out", "INTEGER DEFAULT 0"),
    ("matches", "home_key_players_out", "INTEGER DEFAULT 0"),
    ("matches", "home_suspended", "INTEGER DEFAULT 0"),
    ("matches", "away_injured_total", "INTEGER DEFAULT 0"),
    ("matches", "away_forwards_out", "INTEGER DEFAULT 0"),
    ("matches", "away_midfielders_out", "INTEGER DEFAULT 0"),
    ("matches", "away_defenders_out", "INTEGER DEFAULT 0"),
    ("matches", "away_key_players_out", "INTEGER DEFAULT 0"),
    ("matches", "away_suspended", "INTEGER DEFAULT 0"),
    # FBref xG data
    ("matches", "home_squad_xg", "REAL"),
    ("matches", "home_squad_xga", "REAL"),
    ("matches", "home_squad_xgd", "REAL"),
    ("matches", "away_squad_xg", "REAL"),
    ("matches", "away_squad_xga", "REAL"),
    ("matches", "away_squad_xgd", "REAL"),
    # Proxy xG (computed from Forebet shot/attack data)
    ("matches", "home_xg_proxy", "REAL"),
    ("matches", "away_xg_proxy", "REAL"),
    # Odds integrity verdict from odds_guard (see scripts/audit_reliability.py).
    # "ok" is the only value that permits quoting an edge/ROI; anything else
    # means the stored prices failed validation and must be treated as missing.
    ("matches", "odds_status", "TEXT"),
    ("matches", "odds_overround", "REAL"),
    ("calibration_log", "method_used", "TEXT"),
    ("calibration_log", "market", "TEXT"),
    ("calibration_log", "stake", "REAL"),
    ("calibration_log", "odds", "REAL"),
    ("calibration_log", "model_prob", "REAL"),
    ("model_retrain_log", "resolved_entries_after", "INTEGER"),
    # match_context table columns (added in model improvement)
    ("match_context", "competition_type", "TEXT DEFAULT 'league'"),
    ("match_context", "motivation_class", "TEXT DEFAULT 'medium'"),
    ("match_context", "is_reserve_side", "INTEGER DEFAULT 0"),
    ("match_context", "reserve_side", "TEXT"),
    ("match_context", "pro_vs_amateur", "INTEGER DEFAULT 0"),
    ("match_context", "pro_side", "TEXT"),
    ("match_context", "cup_round", "TEXT"),
    ("match_context", "table_pos_home", "INTEGER"),
    ("match_context", "table_pos_away", "INTEGER"),
    ("match_context", "table_pts_home", "REAL"),
    ("match_context", "table_pts_away", "INTEGER"),
    ("match_context", "table_mp_home", "INTEGER"),
    ("match_context", "table_mp_away", "INTEGER"),
    ("match_context", "table_gd_home", "INTEGER"),
    ("match_context", "table_gd_away", "INTEGER"),
    ("match_context", "form_home_w", "INTEGER DEFAULT 0"),
    ("match_context", "form_home_d", "INTEGER DEFAULT 0"),
    ("match_context", "form_home_l", "INTEGER DEFAULT 0"),
    ("match_context", "form_away_w", "INTEGER DEFAULT 0"),
    ("match_context", "form_away_d", "INTEGER DEFAULT 0"),
    ("match_context", "form_away_l", "INTEGER DEFAULT 0"),
    ("match_context", "form_home_goals_for", "INTEGER DEFAULT 0"),
    ("match_context", "form_home_goals_against", "INTEGER DEFAULT 0"),
    ("match_context", "form_away_goals_for", "INTEGER DEFAULT 0"),
    ("match_context", "form_away_goals_against", "INTEGER DEFAULT 0"),
    ("match_context", "h2h_home_wins", "INTEGER DEFAULT 0"),
    ("match_context", "h2h_draws", "INTEGER DEFAULT 0"),
    ("match_context", "h2h_away_wins", "INTEGER DEFAULT 0"),
    ("match_context", "h2h_matches", "INTEGER DEFAULT 0"),
    ("match_context", "h2h_last_result", "TEXT"),
    ("match_context", "h2h_last_score", "TEXT"),
    ("match_context", "data_quality_score", "REAL DEFAULT 0.5"),
    ("match_context", "research_notes", "TEXT"),
]


def _migrate(conn):
    """Add missing columns to existing tables."""
    existing = set(
        row[1] for row in conn.execute("SELECT * FROM sqlite_master WHERE sql IS NOT NULL")
    )
    for table, column, col_def in _MIGRATIONS:
        if table in existing:
            try:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {col_def}")
            except sqlite3.OperationalError:
                pass  # Column already exists


def canonical_forebet_url(url: str | None) -> str:
    """Strip URL fragment (#google_vignette), query string, and trailing slash."""
    if not url:
        return ""
    return str(url).split("#", 1)[0].split("?", 1)[0].rstrip("/")


def forebet_match_id(url: str | None) -> str | None:
    """Return the trailing Forebet numeric match id from a URL, if present."""
    clean = canonical_forebet_url(url)
    m = re.search(r"-(\d+)$", clean)
    return m.group(1) if m else None


def save_prediction(data: dict) -> int:
    """Save a prediction to the database. Returns match ID."""
    conn = get_db()
    defaults = {
        "our_stake": 0, "our_market": None, "our_probability": None,
        "method_used": None,
        "poisson_prob_home": None, "poisson_prob_draw": None, "poisson_prob_away": None,
        "ml_prob_home": None, "ml_prob_draw": None, "ml_prob_away": None,
        "ml_prob_over": None, "ml_prob_under": None,
        "ml_side": None, "ml_margin": None,
        "forebet_prob_home": None, "forebet_prob_draw": None, "forebet_prob_away": None,
    }
    mh, ma = data.get("ml_prob_home"), data.get("ml_prob_away")
    if mh is not None and ma is not None:
        data.setdefault("ml_side", "Home" if mh >= ma else "Away")
        data.setdefault("ml_margin", abs(mh - ma))
    for k, v in defaults.items():
        data.setdefault(k, v)
    # Canonicalize URL (strip #google_vignette / ?query / trailing slash) and
    # reuse the existing row id for the same URL or trailing Forebet match id
    # so slug variants (e.g. -lib- vs -(lib)-) update instead of duplicating.
    raw_url = data.get("forebet_url")
    clean_url = canonical_forebet_url(raw_url)
    if raw_url is not None:
        data["forebet_url"] = clean_url
    existing = conn.execute(
        "SELECT id, forebet_url FROM matches WHERE forebet_url = ?", (clean_url,)
    ).fetchone() if clean_url else None
    if not existing and clean_url:
        fid = forebet_match_id(clean_url)
        if fid:
            for row in conn.execute(
                "SELECT id, forebet_url FROM matches WHERE forebet_url LIKE ? ORDER BY id ASC",
                (f"%-{fid}%",),
            ):
                if forebet_match_id(row[1]) == fid:
                    existing = row
                    break
    if existing:
        data["id"] = existing[0]
        # Keep existing canonical slug to avoid churning UNIQUE URLs; only
        # replace if the stored URL itself carried a fragment or query string.
        if existing[1] and canonical_forebet_url(existing[1]) == existing[1]:
            data["forebet_url"] = existing[1]
    else:
        data["id"] = None
    conn.execute("""
        INSERT OR REPLACE INTO matches (
            id, forebet_url, home_team, away_team, league,
            match_date, match_time,
            home_form, away_form, home_pos, away_pos,
            home_pts, away_pts, home_games_played, away_games_played,
            h2h_home_wins, h2h_draws, h2h_away_wins, h2h_matches,
            h2h_goals_for, h2h_goals_against, h2h_avg_total_goals, h2h_weighted_form,
            home_avg_goals_for, home_avg_goals_against,
            away_avg_goals_for, away_avg_goals_against,
            home_home_avg_goals_for, home_home_avg_goals_against,
            away_away_avg_goals_for, away_away_avg_goals_against,
            home_home_matches, away_away_matches,
            home_over15_pct, home_under15_pct, away_over15_pct, away_under15_pct,
            home_over25_pct, home_under25_pct, away_over25_pct, away_under25_pct,
            home_over35_pct, home_under35_pct, away_over35_pct, away_under35_pct,
            home_btts_yes_pct, home_btts_no_pct, away_btts_yes_pct, away_btts_no_pct,
            home_scored_pct, home_conceded_pct, away_scored_pct, away_conceded_pct,
            home_total_shots_pg, home_total_shots, home_shots_ontarget_pct,
            away_total_shots_pg, away_total_shots, away_shots_ontarget_pct,
            home_clean_sheets_pct, away_clean_sheets_pct,
            home_clean_sheets, away_clean_sheets,
            home_possession_pct, away_possession_pct,
            home_passes_per_game, away_passes_per_game,
            home_pass_accuracy_pct, away_pass_accuracy_pct,
            home_total_attacks_pg, away_total_attacks_pg,
            home_dangerous_attacks_pg, away_dangerous_attacks_pg,
            home_corners_avg, away_corners_avg,
            home_fouls_avg, away_fouls_avg,
            home_yellow_cards_avg, away_yellow_cards_avg,
            odds_home, odds_draw, odds_away,
            odds_over25, odds_under25, odds_btts_yes, odds_btts_no,
            forebet_pred, forebet_home_pct, forebet_draw_pct, forebet_away_pct,
            forebet_over25_pct, forebet_btts_yes_pct,
            our_prediction, our_confidence, our_score_lean,
            our_stake, our_market, our_probability, method_used,
            poisson_prob_home, poisson_prob_draw, poisson_prob_away,
            ml_prob_home, ml_prob_draw, ml_prob_away,
            ml_prob_over, ml_prob_under, ml_side, ml_margin,
            forebet_prob_home, forebet_prob_draw, forebet_prob_away,
            ht_home_goals, ht_away_goals,
            home_injured_total, home_forwards_out, home_midfielders_out,
            home_defenders_out, home_key_players_out, home_suspended,
            away_injured_total, away_forwards_out, away_midfielders_out,
            away_defenders_out, away_key_players_out, away_suspended
        ) VALUES (
            :id, :forebet_url, :home_team, :away_team, :league,
            :match_date, :match_time,
            :home_form, :away_form, :home_pos, :away_pos,
            :home_pts, :away_pts, :home_games_played, :away_games_played,
            :h2h_home_wins, :h2h_draws, :h2h_away_wins, :h2h_matches,
            :h2h_goals_for, :h2h_goals_against, :h2h_avg_total_goals, :h2h_weighted_form,
            :home_avg_goals_for, :home_avg_goals_against,
            :away_avg_goals_for, :away_avg_goals_against,
            :home_home_avg_goals_for, :home_home_avg_goals_against,
            :away_away_avg_goals_for, :away_away_avg_goals_against,
            :home_home_matches, :away_away_matches,
            :home_over15_pct, :home_under15_pct, :away_over15_pct, :away_under15_pct,
            :home_over25_pct, :home_under25_pct, :away_over25_pct, :away_under25_pct,
            :home_over35_pct, :home_under35_pct, :away_over35_pct, :away_under35_pct,
            :home_btts_yes_pct, :home_btts_no_pct, :away_btts_yes_pct, :away_btts_no_pct,
            :home_scored_pct, :home_conceded_pct, :away_scored_pct, :away_conceded_pct,
            :home_total_shots_pg, :home_total_shots, :home_shots_ontarget_pct,
            :away_total_shots_pg, :away_total_shots, :away_shots_ontarget_pct,
            :home_clean_sheets_pct, :away_clean_sheets_pct,
            :home_clean_sheets, :away_clean_sheets,
            :home_possession_pct, :away_possession_pct,
            :home_passes_per_game, :away_passes_per_game,
            :home_pass_accuracy_pct, :away_pass_accuracy_pct,
            :home_total_attacks_pg, :away_total_attacks_pg,
            :home_dangerous_attacks_pg, :away_dangerous_attacks_pg,
            :home_corners_avg, :away_corners_avg,
            :home_fouls_avg, :away_fouls_avg,
            :home_yellow_cards_avg, :away_yellow_cards_avg,
            :odds_home, :odds_draw, :odds_away,
            :odds_over25, :odds_under25, :odds_btts_yes, :odds_btts_no,
            :forebet_pred, :forebet_home_pct, :forebet_draw_pct, :forebet_away_pct,
            :forebet_over25_pct, :forebet_btts_yes_pct,
            :our_prediction, :our_confidence, :our_score_lean,
            :our_stake, :our_market, :our_probability, :method_used,
            :poisson_prob_home, :poisson_prob_draw, :poisson_prob_away,
            :ml_prob_home, :ml_prob_draw, :ml_prob_away,
            :ml_prob_over, :ml_prob_under, :ml_side, :ml_margin,
            :forebet_prob_home, :forebet_prob_draw, :forebet_prob_away,
            :ht_home_goals, :ht_away_goals,
            :home_injured_total, :home_forwards_out, :home_midfielders_out,
            :home_defenders_out, :home_key_players_out, :home_suspended,
            :away_injured_total, :away_forwards_out, :away_midfielders_out,
            :away_defenders_out, :away_key_players_out, :away_suspended
        )
    """, data)
    conn.commit()
    match_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    conn.close()
    return match_id


def update_injury_data(match_id: int, home_summary: dict, away_summary: dict):
    """Update injury data for an existing match prediction."""
    conn = get_db()
    conn.execute("""
        UPDATE matches SET
            home_injured_total = ?,
            home_forwards_out = ?,
            home_midfielders_out = ?,
            home_defenders_out = ?,
            home_key_players_out = ?,
            home_suspended = ?,
            away_injured_total = ?,
            away_forwards_out = ?,
            away_midfielders_out = ?,
            away_defenders_out = ?,
            away_key_players_out = ?,
            away_suspended = ?
        WHERE id = ?
    """, (
        home_summary.get("total_injured", 0),
        home_summary.get("forwards_out", 0),
        home_summary.get("midfielders_out", 0),
        home_summary.get("defenders_out", 0),
        home_summary.get("key_players_out", 0),
        home_summary.get("suspended", 0),
        away_summary.get("total_injured", 0),
        away_summary.get("forwards_out", 0),
        away_summary.get("midfielders_out", 0),
        away_summary.get("defenders_out", 0),
        away_summary.get("key_players_out", 0),
        away_summary.get("suspended", 0),
        match_id,
    ))
    conn.commit()
    conn.close()


def populate_injury_data():
    """Scrape injuries and update all unreviewed matches with injury data."""
    from forebet_scraper import scrape_injuries, get_team_injury_summary
    injuries = scrape_injuries()
    if not injuries:
        print("  No injury data scraped")
        return 0

    conn = get_db()
    rows = conn.execute("""
        SELECT id, home_team, away_team FROM matches
        WHERE reviewed = 0 AND home_injured_total = 0
    """).fetchall()
    conn.close()

    updated = 0
    for row in rows:
        home_summary = get_team_injury_summary(injuries, row["home_team"])
        away_summary = get_team_injury_summary(injuries, row["away_team"])
        if home_summary["total_injured"] > 0 or away_summary["total_injured"] > 0:
            update_injury_data(row["id"], home_summary, away_summary)
            updated += 1

    print(f"  Updated injury data for {updated} matches")
    return updated


def compute_proxy_xg(match_id: int, data: dict):
    """Compute proxy xG from Forebet shot/attack stats and save to DB.
    
    Uses: shots_pg, shots_on_target_pct, dangerous_attacks_pg, possession_pct
    Formula: xG = shots * SOT% * league_avg_sot_conversion * attack_quality * possession_weight
    
    Calibration constants from 2661 historical matches:
      - SOT conversion rate: 0.4025 goals per shot on target
      - Average dangerous attacks: 48.1 per game
    """
    SOT_CONV = 0.4025
    AVG_DANG = 48.1

    def _proxy_xg(shots_pg, sot_pct, dang_pg, poss_pct):
        if not shots_pg or not sot_pct:
            return None
        sot = shots_pg * (sot_pct / 100.0)
        quality = min((dang_pg or AVG_DANG) / AVG_DANG, 2.0)
        poss_w = 0.7 + 0.6 * ((poss_pct or 50) / 100.0)
        return round(sot * SOT_CONV * quality * poss_w, 4)

    hxg = _proxy_xg(
        data.get("home_total_shots_pg"),
        data.get("home_shots_ontarget_pct"),
        data.get("home_dangerous_attacks_pg"),
        data.get("home_possession_pct"),
    )
    axg = _proxy_xg(
        data.get("away_total_shots_pg"),
        data.get("away_shots_ontarget_pct"),
        data.get("away_dangerous_attacks_pg"),
        data.get("away_possession_pct"),
    )

    if hxg is not None or axg is not None:
        conn = get_db()
        conn.execute(
            "UPDATE matches SET home_xg_proxy = ?, away_xg_proxy = ? WHERE id = ?",
            (hxg, axg, match_id),
        )
        conn.commit()
        conn.close()


def get_unreviewed_matches(limit: int = 50) -> list:
    """Get unreviewed matches that have already been played (past dates only)."""
    today = datetime.now().strftime("%d/%m/%Y")
    today_parts = today.split("/")
    today_int = int(today_parts[2]) * 10000 + int(today_parts[1]) * 100 + int(today_parts[0])
    conn = get_db()
    rows = conn.execute("""
        SELECT id, forebet_url, home_team, away_team, match_date, league
        FROM matches
        WHERE reviewed = 0
          AND match_date IS NOT NULL
          AND CAST(SUBSTR(match_date, 7, 4) AS INTEGER) * 10000
              + CAST(SUBSTR(match_date, 4, 2) AS INTEGER) * 100
              + CAST(SUBSTR(match_date, 1, 2) AS INTEGER) < ?
        ORDER BY match_date DESC LIMIT ?
    """, (today_int, limit)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def _prediction_correct(pred: str, home_goals: int, away_goals: int) -> bool:
    """Check if a prediction matches the actual result.
    Supports: Home win, Away win, Draw, Home, Away,
    Over X.5, Under X.5, 1X, X2, 12, and Forebet format (1/X/2)."""
    if not pred:
        return False
    p = pred.strip()
    total = home_goals + away_goals

    # Forebet format: 1=Home, X=Draw, 2=Away
    if p in ("1", "2", "X"):
        if p == "1": return home_goals > away_goals
        if p == "2": return away_goals > home_goals
        if p == "X": return home_goals == away_goals

    # Over/Under goals
    m = re.match(r"(Over|Under)\s+(\d+\.?\d*)", p)
    if m:
        direction = m.group(1)
        threshold = float(m.group(2))
        if direction == "Over":
            return total > threshold
        else:
            return total <= threshold

    # Match result predictions
    if p in ("Home win", "Home"):
        return home_goals > away_goals
    if p in ("Away win", "Away"):
        return away_goals > home_goals
    if p == "Draw":
        return home_goals == away_goals

    # Both teams to score
    if p in ("Yes", "No"):
        both = home_goals > 0 and away_goals > 0
        return (p == "Yes" and both) or (p == "No" and not both)

    # Double chance
    if p == "1X":
        return home_goals >= away_goals
    if p == "X2":
        return away_goals >= home_goals
    if p == "12":
        return home_goals != away_goals

    return False


def _pick_odds(match, market: str, pick: str):
    """Stored price for this pick, or None when that market has no price.

    Only the 2.5 goal line's O/U prices are stored (odds_over25/under25), so
    an Over 1.5 or Under 3.5 pick must not inherit them: quoting the 2.5 price
    for another line logs a price from a different market, and any EV computed
    from it is fiction.
    """
    if market == "1X2":
        return {"Home win": match["odds_home"], "Draw": match["odds_draw"],
                "Away win": match["odds_away"]}.get(pick)
    if market == "O/U":
        if (pick or "").split()[-1:] != ["2.5"]:
            return None
        return match["odds_over25"] if "Over" in pick else match["odds_under25"]
    if market == "BTTS":
        return match["odds_btts_yes"] if pick == "Yes" else match["odds_btts_no"]
    if market == "DNB":
        return match["odds_home"] if "Home" in pick else match["odds_away"]
    return None


def update_result(match_id: int, home_goals: int, away_goals: int,
                  ht_home_goals=None, ht_away_goals=None):
    """Record actual result for a match.

    Picks on the First-Half ("1H") market are scored against the half-time
    result when HT scores are supplied; without them the calibration entry is
    skipped (a 1H pick cannot be judged by the full-time score). HT scores, when
    given, are also persisted so the reviews never judge a 1H pick on FT."""
    result = "Home win" if home_goals > away_goals else (
        "Away win" if away_goals > home_goals else "Draw"
    )
    conn = get_db()
    conn.execute("""
        UPDATE matches SET
            actual_home_goals = ?, actual_away_goals = ?,
            actual_result = ?, reviewed = 1,
            reviewed_at = datetime('now')
        WHERE id = ?
    """, (home_goals, away_goals, result, match_id))
    if ht_home_goals is not None and ht_away_goals is not None:
        conn.execute("""
            UPDATE matches SET ht_home_goals = ?, ht_away_goals = ?
            WHERE id = ?
        """, (ht_home_goals, ht_away_goals, match_id))
    conn.commit()

    # Log calibration
    match = conn.execute("""
        SELECT our_prediction, our_confidence, forebet_pred, league,
               our_stake, our_market, our_probability, method_used,
               odds_home, odds_draw, odds_away,
               odds_over25, odds_under25, odds_btts_yes, odds_btts_no
        FROM matches WHERE id = ?
    """, (match_id,)).fetchone()
    if match:
        market = match["our_market"] or ""
        pick = match["our_prediction"] or ""
        # First-Half picks score against the HT result; skip when no HT data
        if market == "1H":
            if ht_home_goals is not None and ht_away_goals is not None:
                if ht_home_goals > ht_away_goals:
                    ht_outcome = "Home win"
                elif ht_home_goals < ht_away_goals:
                    ht_outcome = "Away win"
                else:
                    ht_outcome = "Draw"
                our_correct = 1 if pick == ht_outcome else 0
            else:
                our_correct = None
            fb_correct = 0
            odds = None
        else:
            # DNB picks on a draw are pushes — skip calibration log
            if market == "DNB" and home_goals == away_goals:
                our_correct = None
            else:
                our_correct = 1 if _prediction_correct(match["our_prediction"], home_goals, away_goals) else 0
            fb_correct = 1 if match["forebet_pred"] and _prediction_correct(match["forebet_pred"], home_goals, away_goals) else 0

            odds = _pick_odds(match, market, pick)

        if our_correct is not None:
            # Repeated result updates must not duplicate the primary row
            # (repeated runs of the same finished match would otherwise
            # inflate every count downstream of calibration_log).
            existing = conn.execute(
                "SELECT 1 FROM calibration_log WHERE match_id = ? AND market = ? "
                "AND our_prediction = ? AND confidence = ?",
                (match_id, match["our_market"], match["our_prediction"],
                 match["our_confidence"])).fetchone()
            if existing is None:
                conn.execute("""
                    INSERT INTO calibration_log
                        (league, match_id, our_prediction, actual_result,
                         correct, confidence, forebet_pred, forebet_correct,
                         method_used, market, stake, odds, model_prob)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    match["league"], match_id, match["our_prediction"], result,
                    our_correct, match["our_confidence"], match["forebet_pred"], fb_correct,
                    match["method_used"], match["our_market"],
                    match["our_stake"], odds, match["our_probability"]
                ))
                # Update league stats
                _update_league_stats(conn, match["league"])
                # Update component accuracy
                _update_component_accuracy(conn, match, our_correct)
    conn.commit()
    conn.close()


# ---------------------------------------------------------------------------
# Canonical calibration rows
# ---------------------------------------------------------------------------
#
# ``calibration_log`` accumulates one row per prediction run and per
# candidate pick, so a single match easily carries several rows for the
# same pick (a result-time log plus a ``store_market_results`` pass) and
# several rows for the same market line (repeated runs, Over/Under
# pairs). Consumers that measure "the pick's" accuracy or fit a
# per-line isotonic map need exactly one row per match (the primary
# pick) and one observation per (match, market, line).


_CANONICAL_SELECT = """
    SELECT
        c.id, c.league, c.match_id, c.our_prediction, c.actual_result,
        c.correct, c.confidence, c.forebet_pred, c.forebet_correct,
        c.method_used, c.market, c.stake, c.odds, c.model_prob,
        c.created_at,
        m.our_market AS m_our_market,
        m.our_prediction AS m_our_prediction,
        m.our_confidence AS m_our_confidence,
        m.actual_home_goals, m.actual_away_goals,
        m.poisson_prob_home, m.poisson_prob_draw, m.poisson_prob_away,
        m.ml_prob_home, m.ml_prob_draw, m.ml_prob_away,
        m.forebet_prob_home, m.forebet_prob_draw, m.forebet_prob_away,
        m.league AS m_league,
        m.odds_home, m.odds_draw, m.odds_away,
        m.odds_over25, m.odds_under25, m.odds_btts_yes, m.odds_btts_no,
        m.reviewed_at
    FROM calibration_log c
    JOIN matches m ON m.id = c.match_id
    WHERE m.actual_home_goals IS NOT NULL
      AND m.actual_away_goals IS NOT NULL
    ORDER BY c.created_at ASC, c.id ASC
"""


def _is_primary_calibration_row(row) -> bool:
    """True when a calibration row is the match's current primary pick.

    The primary is the row whose (market, our_prediction, confidence)
    matches the match record's stored primary fields.
    """
    return (
        row["market"] is not None
        and row["m_our_market"] is not None
        and row["market"] == row["m_our_market"]
        and row["our_prediction"] == row["m_our_prediction"]
        and row["confidence"] == row["m_our_confidence"]
    )


def get_canonical_calibration_rows() -> list:
    """One calibration row per resolved match: the row matching the
    match's stored primary pick (market/prediction/confidence).

    Duplicates from repeated prediction runs collapse to the earliest
    row; among rows sharing the earliest ``created_at`` the one with a
    non-null ``model_prob`` wins. Rows without a matching primary are
    dropped. Each returned dict carries the calibration_log columns
    plus the joined match fields (actual scores, stated component
    probabilities, ``reviewed_at``) the analysis consumers need.
    """
    conn = get_db()
    rows = conn.execute(_CANONICAL_SELECT).fetchall()
    conn.close()

    best = {}
    for row in rows:
        if not _is_primary_calibration_row(row):
            continue
        key = (row["created_at"],
               0 if row["model_prob"] is not None else 1,
               row["id"])
        cur = best.get(row["match_id"])
        if cur is None or key < cur[0]:
            best[row["match_id"]] = (key, row)

    out = [entry[1] for entry in best.values()]
    out.sort(key=lambda r: (r["created_at"], r["id"]))
    return [dict(r) for r in out]


def _ou_line_of_pick(pred: str):
    """Line number of an O/U pick ("Over/Under 2.5"), or None."""
    import re
    if not pred:
        return None
    m = re.search(r"(\d+\.?\d*)\s*$", pred.strip())
    if not m:
        return None
    try:
        return float(m.group(1))
    except ValueError:
        return None


def get_canonical_outcome_observations() -> list:
    """One observation per (match_id, market, line).

    O/U observations collapse Over/Under pairs onto the Over side
    (``p_over`` / ``y_over``); BTTS collapses Yes/No onto the Yes side
    (``p_yes`` / ``y_yes``). Observations come from resolved matches
    and rows that carry a stored ``model_prob``; duplicates from
    repeated prediction runs collapse to the earliest row.

    Each record also carries ``match_id``, ``created_at`` and the row's
    league labels (``league`` / ``m_league``) so consumers can group
    by competition without re-joining.
    """
    conn = get_db()
    rows = conn.execute("""
        SELECT c.id, c.match_id, c.market, c.our_prediction, c.model_prob,
               c.correct, c.created_at, c.league,
               m.league AS m_league
        FROM calibration_log c
        JOIN matches m ON m.id = c.match_id
        WHERE m.actual_home_goals IS NOT NULL
          AND m.actual_away_goals IS NOT NULL
          AND c.market IN ('O/U', 'BTTS')
          AND c.model_prob IS NOT NULL
          AND c.correct IS NOT NULL
    """).fetchall()
    conn.close()

    best = {}
    for row in rows:
        if row["market"] == "O/U":
            line = _ou_line_of_pick(row["our_prediction"] or "")
            if line is None or line not in (1.5, 2.5, 3.5):
                continue
            key = (row["match_id"], "O/U", line)
        else:  # BTTS: only the Yes side is observed
            key = (row["match_id"], "BTTS", "Yes")
        cur = best.get(key)
        if cur is None or (row["created_at"], row["id"]) < (cur["created_at"], cur["id"]):
            best[key] = row

    out = []
    for key in sorted(best, key=lambda k: (k[0], k[1], str(k[2]))):
        row = best[key]
        if row["market"] == "O/U":
            pred = row["our_prediction"] or ""
            if pred.startswith("Over"):
                p = row["model_prob"]
                y = int(row["correct"])
            else:
                p = 1.0 - row["model_prob"]
                y = 1 - int(row["correct"])
            out.append({
                "match_id": row["match_id"],
                "market": "O/U",
                "line": key[2],
                "p_over": float(p),
                "y_over": int(y),
                "created_at": row["created_at"],
                "league": row["league"],
                "m_league": row["m_league"],
            })
        else:
            pred = row["our_prediction"] or ""
            if pred.startswith("Yes"):
                p = row["model_prob"]
                y = int(row["correct"])
            else:
                p = 1.0 - row["model_prob"]
                y = 1 - int(row["correct"])
            out.append({
                "match_id": row["match_id"],
                "market": "BTTS",
                "line": "Yes",
                "p_yes": float(p),
                "y_yes": int(y),
                "created_at": row["created_at"],
                "league": row["league"],
                "m_league": row["m_league"],
            })
    return out


def _update_component_accuracy(conn, match: dict, our_correct: int):
    """Track accuracy per component, league, and market for dynamic weighting."""
    # Lazy import to avoid circular import (predict.py imports database.py).
    from predict import detect_league
    method = match["method_used"] or "unknown"
    league = detect_league(match["league"] or "") or "unknown"
    market = match["our_market"] or "unknown"

    def _upsert_comp(comp, correct):
        conn.execute("""
            INSERT OR REPLACE INTO component_accuracy
                (component, league, market, total, correct, last_updated)
            VALUES (?, ?, ?,
                COALESCE((SELECT total + 1 FROM component_accuracy
                    WHERE component=? AND league=? AND market=?), 1),
                COALESCE((SELECT correct + ? FROM component_accuracy
                    WHERE component=? AND league=? AND market=?), ?),
                datetime('now')
            )
        """, (comp, league, market, comp, league, market,
              correct, comp, league, market, correct))

    if "ensemble" in method:
        if "poisson" in method and "ml" in method:
            _upsert_comp("ml", our_correct)
            _upsert_comp("poisson", our_correct)
        elif "poisson" in method:
            _upsert_comp("poisson", our_correct)
        else:
            _upsert_comp("ml", our_correct)
        # Track forebet component when ensemble used
        if "forebet" in method or "fb=" in method or "fb-weights" in method:
            _upsert_comp("forebet", our_correct)
    else:
        _upsert_comp("poisson", our_correct)


def _update_league_stats(conn, league: str):
    """Update aggregated stats for a league."""
    stats = conn.execute("""
        SELECT
            COUNT(*) as total,
            SUM(CASE WHEN our_prediction = actual_result THEN 1 ELSE 0 END) as correct
        FROM calibration_log WHERE league = ?
    """, (league,)).fetchone()
    if stats and stats["total"] > 0:
        conn.execute("""
            INSERT OR REPLACE INTO league_stats
                (league, total_predictions, correct_predictions, last_updated)
            VALUES (?, ?, ?, datetime('now'))
        """, (league, stats["total"], stats["correct"]))


def get_calibration_summary() -> dict:
    """Get overall accuracy stats.

    Uses the canonical rows (one per resolved match, primary pick only),
    so repeated-run and candidate duplicates do not inflate the counts.
    """
    rows = get_canonical_calibration_rows()
    total = len(rows)
    our_correct = sum(int(r["correct"]) for r in rows if r["correct"] is not None)
    fb_correct = sum(int(r["forebet_correct"]) for r in rows
                     if r["forebet_correct"] is not None)

    by_league = {}
    by_confidence = {}
    order_league = []
    order_conf = []
    for r in rows:
        league = r["league"] or "unknown"
        conf = r["confidence"] or "unknown"
        d = by_league.setdefault(league, {"total": 0, "our_correct": 0})
        d["total"] += 1
        if r["correct"] is not None:
            d["our_correct"] += int(r["correct"])
        if league not in order_league:
            order_league.append(league)
        d2 = by_confidence.setdefault(conf, {"total": 0, "correct": 0})
        d2["total"] += 1
        if r["correct"] is not None:
            d2["correct"] += int(r["correct"])
        if conf not in order_conf:
            order_conf.append(conf)

    def _pct(our, total):
        return round(100.0 * our / total, 1) if total else 0

    return {
        "total": total,
        "our_correct": our_correct,
        "our_pct": _pct(our_correct, total),
        "fb_correct": fb_correct,
        "fb_pct": _pct(fb_correct, total),
        "by_league": [
            {"league": k, "total": by_league[k]["total"],
             "our_correct": by_league[k]["our_correct"],
             "our_pct": _pct(by_league[k]["our_correct"], by_league[k]["total"])}
            for k in order_league
        ],
        "by_confidence": [
            {"confidence": k, "total": by_confidence[k]["total"],
             "pct": _pct(by_confidence[k]["correct"], by_confidence[k]["total"])}
            for k in order_conf
        ],
    }


def get_component_accuracy(component: str = None, league: str = None, market: str = None) -> list:
    """Get accuracy stats by component, optionally filtered."""
    conn = get_db()
    query = "SELECT component, league, market, total, correct FROM component_accuracy WHERE 1=1"
    params = []
    if component:
        query += " AND component=?"
        params.append(component)
    if league:
        query += " AND league=?"
        params.append(league)
    if market:
        query += " AND market=?"
        params.append(market)
    query += " ORDER BY total DESC"
    rows = conn.execute(query, params).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_league_accuracy(league: str) -> float:
    """Get accuracy for a specific league (canonical rows only)."""
    rows = [r for r in get_canonical_calibration_rows() if (r["league"] or "unknown") == league]
    total = len(rows)
    correct = sum(int(r["correct"]) for r in rows if r["correct"] is not None)
    if not total:
        return 0
    return round(100.0 * correct / total, 1)


# ─────────────────────────────────────────────────────────────────────────────
# Per-league empirical base rates (learned from history.db results).
# Used to score picks against their market's base rate instead of raw
# probability, so naturally-wide markets (e.g. Under 3.5) stop dominating.
# ─────────────────────────────────────────────────────────────────────────────
_BASE_RATES_CACHE = {}
_GLOBAL_BASE_RATES = None
_GLOBAL_BASE_COUNT = 0
_BASE_RATE_PRIOR_WEIGHT = 15.0  # league sample is blended toward the global rate

_BASE_RATE_KEYS = (
    "under_15", "over_15", "under_25", "over_25", "under_35", "over_35",
    "under_45", "over_45", "under_55", "over_55",
    "home", "draw", "away", "btts_yes", "btts_no",
    "dc_1x", "dc_x2", "dc_12", "dnb_home", "dnb_away",
)


def _compute_base_rates(rows: list) -> dict:
    """Compute empirical outcome rates from (home_goals, away_goals) rows."""
    n = len(rows)
    if n == 0:
        return {}
    rates = {k: 0 for k in _BASE_RATE_KEYS}
    hw = dw = aw = 0
    for h, a in rows:
        t = h + a
        if t <= 1:
            rates["under_15"] += 1
        else:
            rates["over_15"] += 1
        if t <= 2:
            rates["under_25"] += 1
        else:
            rates["over_25"] += 1
        if t <= 3:
            rates["under_35"] += 1
        else:
            rates["over_35"] += 1
        if t <= 4:
            rates["under_45"] += 1
        else:
            rates["over_45"] += 1
        if t <= 5:
            rates["under_55"] += 1
        else:
            rates["over_55"] += 1
        if h > a:
            hw += 1
        elif h == a:
            dw += 1
        else:
            aw += 1
        if h > 0 and a > 0:
            rates["btts_yes"] += 1
        else:
            rates["btts_no"] += 1
        if h >= a:
            rates["dc_1x"] += 1
        if h <= a:
            rates["dc_x2"] += 1
        if h != a:
            rates["dc_12"] += 1
    for k in rates:
        rates[k] /= n
    rates["home"], rates["draw"], rates["away"] = hw / n, dw / n, aw / n
    nz = hw + aw
    rates["dnb_home"] = hw / nz if nz else 0.5
    rates["dnb_away"] = aw / nz if nz else 0.5
    return rates


def get_base_rates(league: str = "") -> dict:
    """Empirical base rates for a league, blended toward global rates.

    Returns a dict keyed by _BASE_RATE_KEYS. Per-league results come from
    matches where actual scores are known; small league samples are shrunk
    toward the all-league average so a couple of matches can't skew rates.
    """
    global _GLOBAL_BASE_RATES, _GLOBAL_BASE_COUNT
    if _GLOBAL_BASE_RATES is None:
        conn = get_db()
        rows = [tuple(r) for r in conn.execute(
            "SELECT actual_home_goals, actual_away_goals FROM matches "
            "WHERE actual_home_goals IS NOT NULL AND actual_away_goals IS NOT NULL")]
        conn.close()
        _GLOBAL_BASE_COUNT = len(rows)
        _GLOBAL_BASE_RATES = _compute_base_rates(rows)

    key = league or "__global__"
    if key in _BASE_RATES_CACHE:
        return _BASE_RATES_CACHE[key]

    conn = get_db()
    rows = [tuple(r) for r in conn.execute(
        "SELECT actual_home_goals, actual_away_goals FROM matches "
        "WHERE league = ? AND actual_home_goals IS NOT NULL AND actual_away_goals IS NOT NULL",
        (league,))]
    conn.close()

    global_rates = _GLOBAL_BASE_RATES
    if not rows:
        _BASE_RATES_CACHE[key] = global_rates
        return global_rates

    league_rates = _compute_base_rates(rows)
    n = len(rows)
    blended = {}
    for k in _BASE_RATE_KEYS:
        blended[k] = (n * league_rates[k] + _BASE_RATE_PRIOR_WEIGHT * global_rates[k]) \
                     / (n + _BASE_RATE_PRIOR_WEIGHT)
    _BASE_RATES_CACHE[key] = blended
    return blended


def pick_base_rate(base_rates: dict, market: str, pick: str) -> float:
    """Historical hit-rate baseline for a specific market/pick."""
    key = {
        ("O/U", "Over 1.5"): "over_15", ("O/U", "Under 1.5"): "under_15",
        ("O/U", "Over 2.5"): "over_25", ("O/U", "Under 2.5"): "under_25",
        ("O/U", "Over 3.5"): "over_35", ("O/U", "Under 3.5"): "under_35",
        ("O/U", "Over 4.5"): "over_45", ("O/U", "Under 4.5"): "under_45",
        ("O/U", "Over 5.5"): "over_55", ("O/U", "Under 5.5"): "under_55",
        ("1X2", "Home win"): "home", ("1X2", "Draw"): "draw", ("1X2", "Away win"): "away",
        ("BTTS", "Yes"): "btts_yes", ("BTTS", "No"): "btts_no",
        ("DC", "1X"): "dc_1x", ("DC", "X2"): "dc_x2", ("DC", "12"): "dc_12",
        ("DNB", "Home"): "dnb_home", ("DNB", "Away"): "dnb_away",
    }.get((market, pick))
    if not key:
        return 0.5
    return base_rates.get(key, 0.5) if base_rates else 0.5


# ─────────────────────────────────────────────────────────────────────────────
# Match Context — motivation, reserve sides, cup stage, pro/amateur, table data
# ─────────────────────────────────────────────────────────────────────────────

def save_match_context(data: dict) -> None:
    """Upsert match context row. Keyed by forebet_url + match_id."""
    conn = get_db()
    if data.get("forebet_url") is not None:
        data["forebet_url"] = canonical_forebet_url(data.get("forebet_url"))
    # Check if context already exists for this URL
    existing = conn.execute(
        "SELECT id FROM match_context WHERE forebet_url = ?",
        (data.get("forebet_url"),)
    ).fetchone()

    fields = [
        "match_id", "forebet_url", "home_team", "away_team", "league",
        "competition_type", "motivation_class", "is_reserve_side", "reserve_side",
        "pro_vs_amateur", "pro_side", "cup_round",
        "table_pos_home", "table_pos_away", "table_pts_home", "table_pts_away",
        "table_mp_home", "table_mp_away", "table_gd_home", "table_gd_away",
        "form_home_w", "form_home_d", "form_home_l",
        "form_away_w", "form_away_d", "form_away_l",
        "form_home_goals_for", "form_home_goals_against",
        "form_away_goals_for", "form_away_goals_against",
        "h2h_home_wins", "h2h_draws", "h2h_away_wins", "h2h_matches",
        "h2h_last_result", "h2h_last_score", "data_quality_score", "research_notes",
    ]
    values = {f: data.get(f) for f in fields}

    if existing:
        set_clause = ", ".join(f"{f} = :{f}" for f in fields if f != "forebet_url")
        conn.execute(f"""
            UPDATE match_context SET {set_clause}, last_updated = datetime('now')
            WHERE forebet_url = :forebet_url
        """, values)
    else:
        cols = ", ".join(fields)
        placeholders = ", ".join(f":{f}" for f in fields)
        conn.execute(f"""
            INSERT INTO match_context ({cols}, last_updated)
            VALUES ({placeholders}, datetime('now'))
        """, values)
    conn.commit()
    conn.close()


def get_match_context(forebet_url: str = None, match_id: int = None) -> dict | None:
    """Get match context by forebet_url or match_id."""
    conn = get_db()
    if forebet_url:
        row = conn.execute(
            "SELECT * FROM match_context WHERE forebet_url = ?", (forebet_url,)
        ).fetchone()
    elif match_id:
        row = conn.execute(
            "SELECT * FROM match_context WHERE match_id = ?", (match_id,)
        ).fetchone()
    else:
        conn.close()
        return None
    conn.close()
    return dict(row) if row else None


def get_competition_base_rates(competition_key: str = None, league: str = "") -> dict:
    """Empirical base rates for a competition (league/cup tier), blended toward
    global rates when sample is thin.

    competition_key is a normalized string like "england-league-two",
    "belgium-nationale-1-amateur", "brazil-serie-b", etc. Falls back to league
    rates, then global.
    """
    global _GLOBAL_BASE_RATES, _GLOBAL_BASE_COUNT
    if _GLOBAL_BASE_RATES is None:
        conn = get_db()
        rows = [tuple(r) for r in conn.execute(
            "SELECT actual_home_goals, actual_away_goals FROM matches "
            "WHERE actual_home_goals IS NOT NULL AND actual_away_goals IS NOT NULL")]
        conn.close()
        _GLOBAL_BASE_COUNT = len(rows)
        _GLOBAL_BASE_RATES = _compute_base_rates(rows)

    key = competition_key or league or "__global__"
    cache_key = f"comp_{key}"
    if cache_key in _BASE_RATES_CACHE:
        return _BASE_RATES_CACHE[cache_key]

    conn = get_db()
    # Try competition-specific rows first (match_context.league stores comp key)
    rows = [tuple(r) for r in conn.execute(
        "SELECT m.actual_home_goals, m.actual_away_goals FROM matches m "
        "JOIN match_context c ON c.match_id = m.id "
        "WHERE (c.league = ? OR m.league = ?) "
        "AND m.actual_home_goals IS NOT NULL AND m.actual_away_goals IS NOT NULL",
        (competition_key, league))]
    conn.close()

    global_rates = _GLOBAL_BASE_RATES
    if not rows:
        _BASE_RATES_CACHE[cache_key] = global_rates
        return global_rates

    comp_rates = _compute_base_rates(rows)
    n = len(rows)
    blended = {}
    for k in _BASE_RATE_KEYS:
        blended[k] = (n * comp_rates[k] + _BASE_RATE_PRIOR_WEIGHT * global_rates[k]) \
                     / (n + _BASE_RATE_PRIOR_WEIGHT)
    _BASE_RATES_CACHE[cache_key] = blended
    return blended


def compute_context_signal(ctx: dict) -> dict:
    """Compute a context-based adjustment signal from match_context data.

    Returns dict with:
        signal: float in [-1, 1] (positive = home favored by context)
        confidence: float in [0, 1] (how much we trust the context)
        reasons: list of human-readable reason strings
    """
    if not ctx:
        return {"signal": 0.0, "confidence": 0.0, "reasons": []}

    signal = 0.0
    confidence = 0.0
    reasons = []

    # ── Reserve side: strongest negative signal for that side ──
    if ctx.get("is_reserve_side"):
        reserve = ctx.get("reserve_side")
        if reserve == "home":
            signal -= 0.25
            reasons.append(f"Reserve side at home ({ctx.get('home_team')})")
        elif reserve == "away":
            signal += 0.25
            reasons.append(f"Reserve side away ({ctx.get('away_team')})")
        confidence += 0.30

    # ── Pro vs Amateur: pro side favored ──
    if ctx.get("pro_vs_amateur"):
        pro = ctx.get("pro_side")
        if pro == "home":
            signal += 0.20
            reasons.append(f"Pro side at home ({ctx.get('home_team')})")
        elif pro == "away":
            signal -= 0.20
            reasons.append(f"Pro side away ({ctx.get('away_team')})")
        confidence += 0.25

    # ── Motivation class ──
    motivation = ctx.get("motivation_class", "medium")
    if motivation == "dead_rubber":
        # Both sides already qualified/relegated → draw-prone, low intensity
        signal += 0.0  # No directional bias, but lower confidence
        reasons.append("Dead rubber (both sides safe) — expect caution")
        confidence += 0.10
    elif motivation == "high":
        # High stakes (relegation battle, promotion playoff, cup final)
        # Home side typically has slight edge in high-stakes home games
        if ctx.get("cup_round") in ("Final", "SF", "QF"):
            # Knockout: home advantage matters more
            signal += 0.05
        reasons.append(f"High motivation ({motivation})")
        confidence += 0.15

    # ── Table position differential ──
    tp_home = ctx.get("table_pos_home")
    tp_away = ctx.get("table_pos_away")
    if tp_home and tp_away:
        pos_diff = tp_away - tp_home  # positive = home is higher in table
        # Normalize: 1 position ≈ 0.02 signal, cap at 0.15
        pos_signal = max(-0.15, min(0.15, pos_diff * 0.02))
        signal += pos_signal
        if abs(pos_signal) > 0.03:
            reasons.append(f"Table gap: {ctx.get('home_team')} #{tp_home} vs {ctx.get('away_team')} #{tp_away}")
        confidence += 0.10

    # ── Points per game differential ──
    ppg_home = None
    ppg_away = None
    if ctx.get("table_pts_home") and ctx.get("table_mp_home"):
        ppg_home = ctx["table_pts_home"] / ctx["table_mp_home"]
    if ctx.get("table_pts_away") and ctx.get("table_mp_away"):
        ppg_away = ctx["table_pts_away"] / ctx["table_mp_away"]
    if ppg_home and ppg_away:
        ppg_diff = ppg_home - ppg_away
        ppg_signal = max(-0.12, min(0.12, ppg_diff * 0.06))
        signal += ppg_signal
        confidence += 0.10

    # ── Goal differential differential ──
    gd_home = ctx.get("table_gd_home")
    gd_away = ctx.get("table_gd_away")
    if gd_home is not None and gd_away is not None:
        gd_diff = gd_home - gd_away
        gd_signal = max(-0.10, min(0.10, gd_diff * 0.01))
        signal += gd_signal
        confidence += 0.08

    # ── Form differential (from context form fields) ──
    hw = ctx.get("form_home_w") or 0
    hd = ctx.get("form_home_d") or 0
    hl = ctx.get("form_home_l") or 0
    aw = ctx.get("form_away_w") or 0
    ad = ctx.get("form_away_d") or 0
    al = ctx.get("form_away_l") or 0
    if (hw + hd + hl) > 0 and (aw + ad + al) > 0:
        h_form_pts = (3 * hw + hd) / (hw + hd + hl) / 3.0  # 0..1
        a_form_pts = (3 * aw + ad) / (aw + ad + al) / 3.0
        form_diff = h_form_pts - a_form_pts
        form_signal = max(-0.10, min(0.10, form_diff * 0.10))
        signal += form_signal
        confidence += 0.10

    # ── Data quality ──
    dq = ctx.get("data_quality_score", 0.5)
    confidence *= dq  # Scale confidence by data quality

    # Clamp
    signal = max(-1.0, min(1.0, signal))
    confidence = max(0.0, min(1.0, confidence))

    return {"signal": signal, "confidence": confidence, "reasons": reasons}


def get_context_aware_base_rates(league: str, competition_type: str = None,
                                  motivation_class: str = None) -> dict:
    """Get base rates adjusted for competition type and motivation.

    Cup competitions are more draw-prone and volatile than league games.
    Dead rubbers are more draw-prone. High-motivation playoff games
    are more home-dominant.
    """
    base = get_base_rates(league)

    # Competition-type adjustments
    if competition_type == "cup":
        base["draw"] = min(base.get("draw", 0.25) + 0.04, 0.50)
        base["home"] = max(base.get("home", 0.45) - 0.02, 0.20)
        base["away"] = max(base.get("away", 0.30) - 0.02, 0.10)
    elif competition_type == "playoff":
        base["home"] = min(base.get("home", 0.45) + 0.03, 0.60)
        base["draw"] = max(base.get("draw", 0.25) - 0.02, 0.10)
    elif competition_type == "international":
        base["draw"] = min(base.get("draw", 0.25) + 0.05, 0.50)

    # Motivation adjustments
    if motivation_class == "dead_rubber":
        base["draw"] = min(base.get("draw", 0.25) + 0.06, 0.55)
        base["home"] = max(base.get("home", 0.45) - 0.03, 0.20)
        base["away"] = max(base.get("away", 0.30) - 0.03, 0.10)
    elif motivation_class == "high":
        base["home"] = min(base.get("home", 0.45) + 0.03, 0.60)

    # Renormalize
    total = base.get("home", 0) + base.get("draw", 0) + base.get("away", 0)
    if total > 0:
        base["home"] /= total
        base["draw"] /= total
        base["away"] /= total

    return base


def store_market_results(match_id: int, all_picks: list, actual_home_goals: int, actual_away_goals: int, actual_outcome: str, match_data: dict = None):
    """Store accuracy results for all market picks from a match."""
    if not all_picks:
        return

    conn = get_db()
    match = conn.execute(
        "SELECT league, method_used, our_market, our_prediction, our_confidence "
        "FROM matches WHERE id = ?", (match_id,)).fetchone()
    if not match:
        conn.close()
        return

    total_goals = actual_home_goals + actual_away_goals
    league = match["league"] or "unknown"
    method = match["method_used"] or "unknown"

    odds_map = {}
    if match_data:
        odds_map = {
            "Home win": match_data.get("odds_home"),
            "Draw": match_data.get("odds_draw"),
            "Away win": match_data.get("odds_away"),
            "Over 2.5": match_data.get("odds_over25"),
            "Under 2.5": match_data.get("odds_under25"),
            "Yes": match_data.get("odds_btts_yes"),
            "No": match_data.get("odds_btts_no"),
        }

    # The match's stored primary pick is already logged by update_result
    # (or by this loop's first pass); candidate rows for it must not be
    # inserted a second time.
    primary_key = None
    if match["our_market"] is not None:
        primary_key = (match["our_market"], match["our_prediction"],
                       match["our_confidence"])

    # Dedupe on (match_id, market, our_prediction, confidence) so
    # repeated prediction runs do not pile up duplicate rows.
    existing_keys = {
        (r[0], r[1], r[2], r[3])
        for r in conn.execute(
            "SELECT match_id, market, our_prediction, confidence FROM calibration_log")
    }

    # Extract Forebet's prediction for each market from match_data
    fb_pred_1x2 = (match_data or {}).get("forebet_pred") if match_data else None
    fb_over25_pct = (match_data or {}).get("forebet_over25_pct") if match_data else None
    fb_btts_yes_pct = (match_data or {}).get("forebet_btts_yes_pct") if match_data else None

    for p in all_picks:
        market = p.get("market", "")
        pick = p.get("pick", "")
        model_prob = p.get("model_prob")
        confidence = p.get("confidence", "")

        # The primary pick is logged by update_result; skip it here.
        if primary_key is not None and (market, pick) == (primary_key[0], primary_key[1]):
            continue
        row_key = (match_id, market, pick, confidence)
        if row_key in existing_keys:
            continue
        existing_keys.add(row_key)

        correct = None
        if market == "1X2":
            correct = 1 if pick == actual_outcome else 0
        elif market == "O/U":
            if "Over" in pick:
                thresh = float(pick.split()[-1])
                correct = 1 if total_goals > thresh else 0
            elif "Under" in pick:
                thresh = float(pick.split()[-1])
                correct = 1 if total_goals <= thresh else 0
        elif market == "BTTS":
            both_scored = actual_home_goals > 0 and actual_away_goals > 0
            if pick == "Yes":
                correct = 1 if both_scored else 0
            elif pick == "No":
                correct = 1 if not both_scored else 0
        elif market == "DNB":
            if actual_outcome == "Draw":
                correct = None  # Push — stake returned
            elif pick == "Home":
                correct = 1 if actual_outcome == "Home win" else 0
            elif pick == "Away":
                correct = 1 if actual_outcome == "Away win" else 0
        elif market == "DC":
            if pick == "1X":
                correct = 1 if actual_outcome in ("Home win", "Draw") else 0
            elif pick == "X2":
                correct = 1 if actual_outcome in ("Away win", "Draw") else 0
            elif pick == "12":
                correct = 1 if actual_outcome in ("Home win", "Away win") else 0
        elif market == "1H":
            hh = (match_data or {}).get("ht_home_goals")
            ha = (match_data or {}).get("ht_away_goals")
            if hh is not None and ha is not None:
                ht_outcome = "Home win" if hh > ha else ("Away win" if hh < ha else "Draw")
                correct = 1 if pick == ht_outcome else 0

        if correct is None:
            continue

        odds = odds_map.get(pick)

        # Compute Forebet's prediction and correctness for this market
        fb_pred = None
        fb_correct = None
        if market == "1X2" and fb_pred_1x2:
            fb_pred = fb_pred_1x2
            fb_correct = 1 if _prediction_correct(fb_pred_1x2, actual_home_goals, actual_away_goals) else 0
        elif market == "O/U" and fb_over25_pct is not None:
            fb_pred = "Over 2.5" if fb_over25_pct > 50 else "Under 2.5"
            fb_correct = 1 if _prediction_correct(fb_pred, actual_home_goals, actual_away_goals) else 0
        elif market == "BTTS" and fb_btts_yes_pct is not None:
            fb_pred = "Yes" if fb_btts_yes_pct > 50 else "No"
            fb_correct = 1 if _prediction_correct(fb_pred, actual_home_goals, actual_away_goals) else 0

        conn.execute("""
            INSERT INTO calibration_log
                (league, match_id, our_prediction, actual_result,
                 correct, confidence, forebet_pred, forebet_correct,
                 method_used, market, stake, odds, model_prob)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            league, match_id, pick, actual_outcome,
            correct, confidence, fb_pred, fb_correct,
            method, market, 0, odds, model_prob
        ))

    conn.commit()
    conn.close()


def get_market_accuracy(market: str = None, league: str = None, days_back: int = 365) -> list:
    """Get per-market accuracy stats from the canonical rows."""
    cutoff = (datetime.now() - timedelta(days=days_back)).strftime("%Y-%m-%d")
    agg = {}
    for r in get_canonical_calibration_rows():
        if days_back and r["created_at"] < cutoff:
            continue
        if market is not None and r["market"] != market:
            continue
        if league is not None and (r["league"] or "unknown") != league:
            continue
        d = agg.setdefault(r["market"] or "default", {"total": 0, "correct": 0})
        d["total"] += 1
        if r["correct"] is not None:
            d["correct"] += int(r["correct"])
    out = []
    for m in sorted(agg, key=lambda k: -agg[k]["total"]):
        d = agg[m]
        out.append({
            "market": m,
            "total": d["total"],
            "correct": d["correct"],
            "accuracy": round(100.0 * d["correct"] / d["total"], 1) if d["total"] else 0,
        })
    return out


def get_market_accuracy_history(market: str, days_back: int = 365, window: int = 50) -> list:
    """Rolling accuracy history for a market (canonical rows only)."""
    cutoff = (datetime.now() - timedelta(days=days_back)).strftime("%Y-%m-%d")
    rows = [r for r in get_canonical_calibration_rows()
            if r["market"] == market and r["created_at"] >= cutoff]
    rows.sort(key=lambda r: (r["created_at"], r["id"]))
    results = []
    for i, r in enumerate(rows):
        start = max(0, i - window + 1)
        window_data = rows[start:i + 1]
        total = len(window_data)
        correct = sum(int(x["correct"]) for x in window_data if x["correct"] is not None)
        results.append({
            "date": r["created_at"],
            "accuracy": round(100.0 * correct / total, 1) if total else 0,
            "total": total,
            "correct": correct,
        })
    return results


def get_calibration_data_for_market(market: str, min_samples: int = 10) -> list:
    """Get calibration data for isotonic regression (predicted prob vs actual outcome)."""
    conn = get_db()
    rows = conn.execute("""
        SELECT odds, correct
        FROM calibration_log
        WHERE market = ? AND odds IS NOT NULL AND odds > 1.0
        ORDER BY created_at ASC
    """, (market,)).fetchall()
    conn.close()

    if len(rows) < min_samples:
        return []

    # Convert odds to implied probability
    results = []
    for r in rows:
        implied_prob = 1.0 / r["odds"]
        results.append({
            "predicted_prob": implied_prob,
            "actual": r["correct"]
        })

    return results


def get_dynamic_weights(league: str = None, market: str = None, min_samples: int = 5) -> dict:
    """Compute dynamic ensemble weights based on tracked component accuracy."""
    conn = get_db()
    rows = conn.execute("""
        SELECT component, SUM(total) as total, SUM(correct) as correct
        FROM component_accuracy
        WHERE (league = ? OR ? IS NULL)
          AND (market = ? OR ? IS NULL)
        GROUP BY component
    """, (league, league, market, market)).fetchall()
    conn.close()

    weights = {"ml": 0.25, "poisson": 0.35, "forebet": 0.25, "default": 0.15}
    if not rows:
        return weights

    total_weight = 0
    accuracies = {}
    for r in rows:
        comp = r["component"]
        total = r["total"]
        correct = r["correct"]
        if total >= min_samples:
            acc = correct / total
            accuracies[comp] = acc
            total_weight += acc

    if total_weight > 0 and accuracies:
        raw = {k: v / total_weight for k, v in accuracies.items()}
        # Blend with default weights to avoid overfitting
        blend = 0.7
        for k in raw:
            weights[k] = raw[k] * blend + weights.get(k, 0.2) * (1 - blend)
        # Normalize
        tw = sum(weights.values())
        if tw > 0:
            for k in weights:
                weights[k] /= tw

    return weights


def train_weights_from_history(market: str = "1X2", min_samples: int = 10,
                               days: int = None):
    """Train ensemble weights from historical predictions.

    For each league, computes per-source accuracy from calibration_log
    and updates component_accuracy table. This allows the model to learn
    which source (Forebet, Poisson, ML) is most accurate per league.  Forebet
    accuracy uses `forebet_correct` (Forebet's own pick vs result); when
    Forebet is more accurate than our model in a league its `forebet` weight
    rises.  `days`, if set, restricts to the last N days (e.g. recent-7d
    form); default None uses all history.  House rule: keep `min_samples`
    >= ~25 in practice for anything you act on.

    Returns dict with summary of changes.
    """
    conn = get_db()

    # optional recency window applied to every calibration_log read here
    _day_filter = ""
    _day_params: list = []
    if days:
        _day_filter = " AND created_at >= datetime('now', ?)"
        _day_params.append(f"-{int(days)} days")

    # Get all leagues with enough 1X2 predictions
    leagues = conn.execute(f"""
        SELECT league, COUNT(*) as total,
               SUM(CASE WHEN correct = 1 THEN 1 ELSE 0 END) as ensemble_correct,
               SUM(CASE WHEN forebet_correct = 1 THEN 1 ELSE 0 END) as forebet_correct,
               SUM(CASE WHEN forebet_correct IS NOT NULL THEN 1 ELSE 0 END) as has_forebet
        FROM calibration_log
        WHERE market = ? AND actual_result IS NOT NULL{_day_filter}
        GROUP BY league
        HAVING total >= ?
    """, [market] + _day_params + [min_samples]).fetchall()
    
    updated = 0
    results = {}
    
    for row in leagues:
        league = row["league"]
        total = row["total"]
        ens_correct = row["ensemble_correct"] or 0
        fb_correct = row["forebet_correct"] or 0
        has_fb = row["has_forebet"] or 0
        
        # Skip if no forebet data
        if has_fb < min_samples:
            continue
        
        # Compute accuracies
        ens_acc = ens_correct / total if total > 0 else 0
        fb_acc = fb_correct / has_fb if has_fb > 0 else 0
        
        # Infer Poisson+ML contribution
        # If ensemble matches forebet pick and both correct: forebet contributed
        # If ensemble differs from forebet and ensemble correct: poisson/ml contributed
        # Simple approximation: poisson_ml_acc = (ensemble_correct - forebet_contribution) / total
        # where forebet_contribution = forebet_correct * (overlap with ensemble)
        
        # Get overlap: how often ensemble pick matches forebet pick
        # forebet_pred can be: "1" (home), "2" (away), "X" (draw), or "H", "A", "D"
        overlap_row = conn.execute(f"""
            SELECT COUNT(*) as overlap,
                   SUM(CASE WHEN correct = 1 THEN 1 ELSE 0 END) as overlap_correct
            FROM calibration_log
            WHERE market = ? AND league = ?
              AND actual_result IS NOT NULL
              AND forebet_pred IS NOT NULL{_day_filter}
              AND (
                (forebet_pred IN ('H', '1') AND our_prediction = 'Home win')
                OR (forebet_pred IN ('D', 'X') AND our_prediction = 'Draw')
                OR (forebet_pred IN ('A', '2') AND our_prediction = 'Away win')
              )
        """, [market, league] + _day_params).fetchone()
        
        overlap = overlap_row["overlap"] or 0
        overlap_correct = overlap_row["overlap_correct"] or 0
        
        # When ensemble agrees with forebet, forebet accuracy = overlap_correct/overlap
        # When ensemble disagrees, poisson/ml accuracy = (ens_correct - overlap_correct)/(total - overlap)
        fb_when_agree = overlap_correct / overlap if overlap > 0 else fb_acc
        
        # Poisson/ML accuracy: when ensemble pick != forebet pick, the ensemble is driven by poisson/ml
        non_fb_total = total - overlap
        non_fb_correct = ens_correct - overlap_correct
        pm_acc = non_fb_correct / non_fb_total if non_fb_total > 0 else ens_acc
        
        # Also compute: what's the ensemble accuracy when it disagrees with forebet?
        # This tells us how well poisson/ml perform independently
        ensemble_vs_forebet_acc = non_fb_correct / non_fb_total if non_fb_total > 0 else 0
        
        # Ensure we have minimum accuracy (don't let 0% destroy a source)
        fb_acc_eff = max(fb_acc, 0.15)
        pm_acc_eff = max(pm_acc, 0.15)
        
        # Compute optimal weights (proportional to accuracy)
        total_acc = fb_acc_eff + pm_acc_eff
        w_fb_raw = fb_acc_eff / total_acc
        w_pm_raw = pm_acc_eff / total_acc
        
        # Split poisson/ml 50/50 (we don't have separate tracking yet)
        w_poisson = w_pm_raw * 0.55
        w_ml = w_pm_raw * 0.45
        w_forebet = w_fb_raw
        
        # Store in component_accuracy
        conn.execute("""
            INSERT OR REPLACE INTO component_accuracy
                (component, league, market, total, correct, last_updated)
            VALUES (?, ?, ?, ?, ?, datetime('now'))
        """, ("forebet", league, market, has_fb, fb_correct))
        
        # For poisson+ml, we approximate from ensemble performance when forebet wasn't the driver
        if non_fb_total > 0:
            conn.execute("""
                INSERT OR REPLACE INTO component_accuracy
                    (component, league, market, total, correct, last_updated)
                VALUES (?, ?, ?, ?, ?, datetime('now'))
            """, ("poisson", league, market, non_fb_total, int(pm_acc * non_fb_total)))
            conn.execute("""
                INSERT OR REPLACE INTO component_accuracy
                    (component, league, market, total, correct, last_updated)
                VALUES (?, ?, ?, ?, ?, datetime('now'))
            """, ("ml", league, market, non_fb_total, int(pm_acc * non_fb_total)))
        
        results[league] = {
            "total": total,
            "forebet_acc": round(fb_acc * 100, 1),
            "poisson_ml_acc": round(pm_acc * 100, 1),
            "ensemble_acc": round(ens_acc * 100, 1),
            "weights": {
                "forebet": round(w_forebet, 3),
                "poisson": round(w_poisson, 3),
                "ml": round(w_ml, 3)
            }
        }
        updated += 1
    
    conn.commit()
    conn.close()
    
    return {"leagues_updated": updated, "details": results}


def record_ml_league_result(league: str, market: str, ml_correct: bool, poisson_correct: bool):
    """Record ML vs Poisson accuracy for a specific league and market."""
    conn = get_db()
    conn.execute("""
        INSERT INTO ml_league_accuracy (league, market, ml_correct, ml_total, poisson_correct, poisson_total, last_updated)
        VALUES (?, ?, ?, ?, ?, ?, datetime('now'))
        ON CONFLICT(league, market) DO UPDATE SET
            ml_correct = ml_correct + excluded.ml_correct,
            ml_total = ml_total + excluded.ml_total,
            poisson_correct = poisson_correct + excluded.poisson_correct,
            poisson_total = poisson_total + excluded.poisson_total,
            last_updated = datetime('now')
    """, (league, market, int(ml_correct), 1, int(poisson_correct), 1))
    conn.commit()
    conn.close()


def get_ml_league_accuracy(league: str, market: str, min_samples: int = 5) -> dict:
    """Get ML vs Poisson accuracy for a league/market.
    
    Returns dict with:
        ml_accuracy: float or None
        poisson_accuracy: float or None
        ml_total: int
        poisson_total: int
        use_ml: bool (True if ML is more accurate and has enough samples)
    """
    conn = get_db()
    row = conn.execute("""
        SELECT ml_correct, ml_total, poisson_correct, poisson_total
        FROM ml_league_accuracy
        WHERE league = ? AND market = ?
    """, (league, market)).fetchone()
    conn.close()
    
    result = {
        "ml_accuracy": None,
        "poisson_accuracy": None,
        "ml_total": 0,
        "poisson_total": 0,
        "use_ml": False,
    }
    
    if not row:
        return result
    
    ml_total = row["ml_total"] or 0
    poisson_total = row["poisson_total"] or 0
    ml_correct = row["ml_correct"] or 0
    poisson_correct = row["poisson_correct"] or 0
    
    result["ml_total"] = ml_total
    result["poisson_total"] = poisson_total
    
    if ml_total >= min_samples:
        result["ml_accuracy"] = ml_correct / ml_total
    if poisson_total >= min_samples:
        result["poisson_accuracy"] = poisson_correct / poisson_total
    
    if ml_total >= min_samples and poisson_total >= min_samples:
        result["use_ml"] = result["ml_accuracy"] >= result["poisson_accuracy"]
    elif ml_total >= min_samples:
        result["use_ml"] = result["ml_accuracy"] > 0.45
    
    return result


# ── Bettor staking log ──────────────────────────────────────────────────────
# kelly_log records every ticketed bettor pick so audit [E] can measure real
# ROI instead of reporting an empty table forever.  result: NULL = unsettled,
# 1 = win, 0 = loss, 2 = push (stake returned, e.g. a drawn DNB).

def record_kelly_pick(match_id, market, pick, model_prob, implied_prob,
                      kelly_stake, odds):
    """Log a ticketed pick.  Dedupes on (match_id, market, pick, odds) while
    the row is still unsettled, so re-running `bettor slip`/`card` on the same
    slate does not double-count a position."""
    if match_id is None or not market or not pick:
        return
    conn = get_db()
    try:
        dup = conn.execute(
            "SELECT 1 FROM kelly_log WHERE match_id IS ? AND market = ? "
            "AND pick = ? AND odds IS ? AND result IS NULL",
            (match_id, market, pick, odds)).fetchone()
        if not dup:
            conn.execute(
                "INSERT INTO kelly_log (match_id, market, pick, model_prob, "
                "implied_prob, kelly_stake, odds, result) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, NULL)",
                (match_id, market, pick, model_prob, implied_prob,
                 kelly_stake, odds))
            conn.commit()
    finally:
        conn.close()


def _settle_pick(market, pick, hg, ag, hh=None, ha=None):
    """1 = win, 0 = loss, 2 = push, None = cannot settle yet."""
    market = (market or "").upper()
    pick = (pick or "").strip()
    if market == "1H":
        if hh is None or ha is None:
            return None
        hg, ag = hh, ha
    if hg is None or ag is None:
        return None
    total = hg + ag
    if market == "1X2" or market == "1H":
        if "HOME" in pick.upper() or pick in ("1", "Home win"):
            return 1 if hg > ag else 0
        if "AWAY" in pick.upper() or pick in ("2", "Away win"):
            return 1 if ag > hg else 0
        if pick.upper() == "DRAW" or pick.upper() == "X":
            return 1 if hg == ag else 0
        return None
    if market == "O/U":
        m = re.search(r"(\d+(?:\.\d+)?)", pick)
        if not m:
            return None
        line = float(m.group(1))
        over = total > line
        if pick.upper().startswith("OVER"):
            return 1 if over else 0
        if pick.upper().startswith("UNDER"):
            return 0 if over else 1
        return None
    if market == "BTTS":
        both = hg > 0 and ag > 0
        if pick.upper() == "YES":
            return 1 if both else 0
        if pick.upper() == "NO":
            return 0 if both else 1
        return None
    if market == "DNB":
        if hg == ag:
            return 2
        if "HOME" in pick.upper():
            return 1 if hg > ag else 0
        if "AWAY" in pick.upper():
            return 1 if ag > hg else 0
        return None
    if market == "DC":
        p = pick.upper().replace(" ", "")
        if hg == ag:
            return 1 if "X" in p else 0
        if hg > ag:
            return 1 if "1" in p else 0
        return 1 if "2" in p else 0
    return None


def settle_kelly_log():
    """Resolve unsettled kelly_log rows whose match has a final score.
    Returns the number of rows settled this call."""
    conn = get_db()
    settled = 0
    try:
        rows = conn.execute(
            "SELECT id, match_id, market, pick FROM kelly_log "
            "WHERE result IS NULL AND match_id IS NOT NULL").fetchall()
        for r in rows:
            m = conn.execute(
                "SELECT actual_home_goals, actual_away_goals, "
                "ht_home_goals, ht_away_goals FROM matches WHERE id = ?",
                (r["match_id"],)).fetchone()
            if not m:
                continue
            res = _settle_pick(r["market"], r["pick"],
                               m["actual_home_goals"], m["actual_away_goals"],
                               m["ht_home_goals"], m["ht_away_goals"])
            if res is not None:
                conn.execute("UPDATE kelly_log SET result = ? WHERE id = ?",
                             (res, r["id"]))
                settled += 1
        if settled:
            conn.commit()
    finally:
        conn.close()
    return settled


# ── External signal measurement ─────────────────────────────────────────────
# These functions let any external signal (LLM agent, human analyst, tipster,
# etc.) be measured against the same reliability gate as the internal model.
# A signal is only stakeable if its measured hit rate beats its base rate with
# statistical significance — exactly like the internal model's buckets.


def record_signal_prediction(
    signal_source: str,
    signal_type: str,
    league: str,
    market: str,
    pick: str,
    probability: float | None = None,
    confidence: str | None = None,
    match_id: int | None = None,
    forebet_url: str | None = None,
) -> int:
    """Record an external signal prediction for later measurement.

    Returns the new row id. The signal is marked unresolved until a match
    result is recorded against it via resolve_signal_predictions().
    """
    from predict import detect_league

    league = detect_league(league or "") or "unknown"
    conn = get_db()
    cur = conn.execute(
        """
        INSERT INTO signal_log
            (signal_source, signal_type, league, market, pick, probability,
             confidence, match_id, forebet_url, actual_result, correct,
             resolved_at, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, datetime('now'))
        """,
        (signal_source, signal_type, league, market, pick, probability,
         confidence, match_id, forebet_url),
    )
    conn.commit()
    row_id = cur.lastrowid
    conn.close()
    return row_id


def resolve_signal_prediction(row_id: int, actual_result: str, correct: bool) -> None:
    """Mark a single signal prediction as resolved against an actual result."""
    conn = get_db()
    conn.execute(
        """
        UPDATE signal_log
        SET actual_result = ?, correct = ?, resolved_at = datetime('now')
        WHERE id = ?
        """,
        (actual_result, 1 if correct else 0, row_id),
    )
    conn.commit()
    conn.close()


def resolve_signal_predictions_for_match(match_id: int) -> int:
    """Resolve all unresolved signal predictions for a given match.

    Looks up the match's actual result from history.db and marks each
    matching signal as correct or incorrect. Returns the number of signals
    resolved.
    """
    # Lazy import to avoid circular import (predict.py imports database.py).
    from predict import _pick_correct_for_result

    conn = get_db()
    match = conn.execute(
        "SELECT actual_home_goals, actual_away_goals FROM matches WHERE id = ?",
        (match_id,),
    ).fetchone()

    if not match or match["actual_home_goals"] is None or match["actual_away_goals"] is None:
        conn.close()
        return 0

    hg = match["actual_home_goals"]
    ag = match["actual_away_goals"]

    # Compute actual result string for storage
    if hg > ag:
        actual_result = "Home win"
    elif hg < ag:
        actual_result = "Away win"
    else:
        actual_result = "Draw"

    unresolved = conn.execute(
        """
        SELECT id, pick, market FROM signal_log
        WHERE match_id = ? AND actual_result IS NULL
        """,
        (match_id,),
    ).fetchall()

    count = 0
    for row in unresolved:
        correct = _pick_correct_for_result(row["market"], row["pick"], hg, ag)
        if correct is None:
            # Push (e.g. DNB on draw) — mark as unresolved but not incorrect
            continue
        conn.execute(
            """
            UPDATE signal_log
            SET actual_result = ?, correct = ?, resolved_at = datetime('now')
            WHERE id = ?
            """,
            (actual_result, 1 if correct else 0, row["id"]),
        )
        count += 1

    conn.commit()
    conn.close()
    return count


def get_signal_accuracy(
    signal_source: str | None = None,
    league: str | None = None,
    market: str | None = None,
    min_samples: int = 5,
) -> list[dict]:
    """Get per-bucket accuracy for external signals.

    Each row: signal_source, league, market, pick, confidence,
    total, correct, accuracy, base_rate, edge.
    """
    conn = get_db()
    where = ["1=1"]
    args: list = []
    if signal_source:
        where.append("signal_source = ?")
        args.append(signal_source)
    if league:
        where.append("league = ?")
        args.append(league)
    if market:
        where.append("market = ?")
        args.append(market)

    rows = conn.execute(
        f"""
        SELECT signal_source, league, market, pick, confidence,
               SUM(total) as total, SUM(correct) as correct
        FROM signal_accuracy
        WHERE {' AND '.join(where)}
        GROUP BY signal_source, league, market, pick, confidence
        """,
        args,
    ).fetchall()
    conn.close()

    results = []
    for r in rows:
        total = r["total"] or 0
        correct = r["correct"] or 0
        acc = correct / total if total else 0.0
        base = pick_base_rate(
            get_base_rates(r["league"] or ""),
            r["market"],
            r["pick"],
        )
        if base is None:
            base = 0.40
        edge = (acc - base) * 100
        results.append({
            "signal_source": r["signal_source"],
            "league": r["league"],
            "market": r["market"],
            "pick": r["pick"],
            "confidence": r["confidence"],
            "total": total,
            "correct": correct,
            "accuracy": round(acc, 4),
            "base_rate": round(base, 4),
            "edge_pts": round(edge, 2),
            "meets_min_samples": total >= min_samples,
        })
    return results


def compute_signal_reliability(signal_source: str) -> dict:
    """Compute reliability-ledger-style stats for one signal source.

    Mirrors the structure of data/reliability.json but scoped to this signal.
    Returns buckets with hit rate, base rate, edge, and tier (RELIABLE/WATCH/HELD).
    """
    rows = get_signal_accuracy(signal_source=signal_source, min_samples=1)
    # Aggregate all time base rates from matches for the signal's leagues
    buckets = []
    for r in rows:
        n = r["total"]
        if n < 25:  # gate's min sample floor
            tier = "HELD"
            reason = f"insufficient samples (n={n})"
        elif r["edge_pts"] > 0 and r["meets_min_samples"]:
            tier = "RELIABLE"
            reason = "edge over base rate with sufficient samples"
        else:
            tier = "WATCH"
            reason = "measured but no edge over base rate"
        buckets.append({
            "market": r["market"],
            "selection": r["pick"],
            "confidence": r["confidence"],
            "hit_rate": r["accuracy"],
            "base_rate": r["base_rate"],
            "edge_pts": r["edge_pts"],
            "n": n,
            "tier": tier,
            "reason": reason,
        })
    return {
        "signal_source": signal_source,
        "total_buckets": len(buckets),
        "reliable": sum(1 for b in buckets if b["tier"] == "RELIABLE"),
        "watch": sum(1 for b in buckets if b["tier"] == "WATCH"),
        "held": sum(1 for b in buckets if b["tier"] == "HELD"),
        "buckets": buckets,
    }


def refresh_signal_accuracy(signal_source: str | None = None) -> int:
    """Aggregate resolved signal_log rows into signal_accuracy.

    Re-reads all resolved (correct IS NOT NULL) signal_log entries and
    rewrites signal_accuracy as aggregated counts per
    (signal_source, league, market, pick, confidence). Returns the number
    of aggregated buckets written.
    """
    conn = get_db()
    where = ["actual_result IS NOT NULL", "correct IS NOT NULL"]
    args: list = []
    if signal_source:
        where.append("signal_source = ?")
        args.append(signal_source)

    rows = conn.execute(
        f"""
        SELECT signal_source, league, market, pick, confidence,
               COUNT(*) as total, SUM(correct) as correct
        FROM signal_log
        WHERE {' AND '.join(where)}
        GROUP BY signal_source, league, market, pick, confidence
        """,
        args,
    ).fetchall()

    conn.execute("DELETE FROM signal_accuracy")
    count = 0
    for r in rows:
        total = r["total"] or 0
        correct = r["correct"] or 0
        base = pick_base_rate(
            get_base_rates(r["league"] or ""),
            r["market"],
            r["pick"],
        ) or 0.40
        acc = correct / total if total else 0.0
        edge = (acc - base) * 100
        conn.execute(
            """
            INSERT INTO signal_accuracy
                (signal_source, league, market, pick, confidence,
                 total, correct, base_rate, edge, last_updated)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
            """,
            (r["signal_source"], r["league"], r["market"], r["pick"],
             r["confidence"] or "unknown", total, correct, round(base, 4),
             round(edge, 2)),
        )
        count += 1

    conn.commit()
    conn.close()
    return count


def record_model_market_result(model: str, market: str, correct: bool):
    """Record per-model per-market accuracy for the Best-alt weighting.

    model is one of "fb" (Forebet-based model) or "ml" (ML-only model).
    """
    conn = get_db()
    conn.execute("""
        INSERT INTO model_market_accuracy (model, market, total, correct, last_updated)
        VALUES (?, ?, 1, ?, datetime('now'))
        ON CONFLICT(model, market) DO UPDATE SET
            total = total + 1,
            correct = correct + excluded.correct,
            last_updated = datetime('now')
    """, (model, market, int(bool(correct))))
    conn.commit()
    conn.close()


def get_model_market_accuracy(model: str = None, market: str = None,
                              min_samples: int = 5) -> dict:
    """Get per-model per-market accuracy from model_market_accuracy.

    Returns dict mapping "{model}|{market}" → {total, correct, accuracy},
    or with model/market given, the stats for that single row.
    """
    conn = get_db()
    query = """
        SELECT model, market, total, correct
        FROM model_market_accuracy
        WHERE total >= ?
    """
    params = [min_samples]
    if model:
        query += " AND model = ?"
        params.append(model)
    if market:
        query += " AND market = ?"
        params.append(market)
    rows = conn.execute(query, params).fetchall()
    conn.close()

    out = {}
    for r in rows:
        key = f"{r['model']}|{r['market']}"
        out[key] = {
            "total": r["total"],
            "correct": r["correct"],
            "accuracy": (r["correct"] / r["total"]) if r["total"] > 0 else None,
        }
    return out


def get_predictions_for_review() -> list:
    """Get predictions with their Forebet URLs for review process."""
    conn = get_db()
    rows = conn.execute("""
        SELECT id, forebet_url, home_team, away_team, match_date,
               our_prediction, our_confidence, our_score_lean,
               forebet_pred, reviewed
        FROM matches
        ORDER BY match_date DESC LIMIT 200
    """).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def import_betting_results(filepath: str) -> int:
    """Parse betting_results.txt and import into DB as unreviewed matches.
    Format: id, odds, date, teams, market, pick, score
    (improvement 8: feed betting results into model training)
    """
    try:
        with open(filepath) as f:
            lines = [l.strip() for l in f if l.strip()]
    except FileNotFoundError:
        print(f"File not found: {filepath}")
        return 0

    imported = 0
    conn = get_db()
    i = 0
    while i < len(lines):
        try:
            # Parse blocks: match_id, odds, date, teams, market, pick, score
            if not lines[i][0].isdigit():
                i += 1
                continue
            match_id = int(lines[i])
            odds = float(lines[i+1]) if i+1 < len(lines) and lines[i+1].replace('.','',1).isdigit() else 0
            date = lines[i+2] if i+2 < len(lines) else ""
            teams = lines[i+3] if i+3 < len(lines) else ""
            market = lines[i+4] if i+4 < len(lines) else ""
            pick = lines[i+5] if i+5 < len(lines) else ""
            score = lines[i+6] if i+6 < len(lines) else ""

            # Parse teams
            parts = teams.split(" – ")
            home = parts[0].strip() if parts else ""
            away = parts[1].strip() if len(parts) > 1 else ""

            # Parse score
            actual_h = actual_a = None
            score_m = re.match(r"(\d+):(\d+)", score)
            if score_m:
                actual_h, actual_a = int(score_m.group(1)), int(score_m.group(2))

            if home and away:
                conn.execute("""
                    INSERT OR REPLACE INTO matches
                        (forebet_url, home_team, away_team, match_date,
                         odds_home, our_prediction, our_confidence,
                         actual_home_goals, actual_away_goals, actual_result,
                         reviewed)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                """, (
                    f"betting_results_{match_id}", home, away, date,
                    odds, pick, "Medium",
                    actual_h, actual_a,
                    "Home win" if actual_h and actual_a and actual_h > actual_a
                    else "Away win" if actual_h and actual_a and actual_h < actual_a
                    else "Draw" if actual_h is not None and actual_a is not None
                    else None
                ))
                imported += 1
            i += 7
        except (ValueError, IndexError):
            i += 1
            continue

    conn.commit()
    conn.close()
    print(f"Imported {imported} betting results from {filepath}")
    return imported


def save_calibration_bias(league: str, market: str, threshold: str, bucket: str,
                         predicted_mean: float, actual_mean: float, sample_count: int):
    """Store a bias correction entry for a league/market/bucket."""
    bias = actual_mean - predicted_mean
    conn = get_db()
    conn.execute("""
        INSERT OR REPLACE INTO calibration_bias
            (league, market, threshold, bucket,
             predicted_mean, actual_mean, bias, sample_count, last_updated)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
    """, (league or "unknown", market, threshold, bucket,
          predicted_mean, actual_mean, bias, sample_count))
    conn.commit()
    conn.close()
    return bias


def get_calibration_biases(league: str = None, market: str = None,
                           min_samples: int = MIN_BIAS_SAMPLES) -> list:
    """Get bias corrections, optionally filtered."""
    conn = get_db()
    query = """
        SELECT league, market, threshold, bucket,
               predicted_mean, actual_mean, bias, sample_count, last_updated
        FROM calibration_bias
        WHERE sample_count >= ?
    """
    params = [min_samples]
    if league:
        query += " AND league = ?"
        params.append(league)
    if market:
        query += " AND market = ?"
        params.append(market)
    query += " ORDER BY ABS(bias) DESC"
    rows = conn.execute(query, params).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_calibration_data_for_retraining(min_samples: int = 20) -> dict:
    """Get aggregated calibration data to decide if retraining is needed."""
    conn = get_db()
    total = conn.execute("SELECT COUNT(*) as cnt FROM calibration_log").fetchone()["cnt"]
    recent = conn.execute("""
        SELECT COUNT(*) as cnt FROM calibration_log
        WHERE created_at >= datetime('now', '-30 days')
    """).fetchone()["cnt"]
    # What the model can actually learn from: resolved matches, not the raw
    # calibration_log count (which grows with every prediction, resolved or not).
    resolved = conn.execute("""
        SELECT COUNT(*) as cnt FROM matches
        WHERE reviewed = 1 AND actual_home_goals IS NOT NULL
    """).fetchone()["cnt"]

    # Accuracy drift must be measured on settled picks only. Counting the
    # unresolved backlog as wrong put 1X2 at 39.2% and fired the drift trigger
    # on every single results run.
    acc_sql = """
        SELECT c.market as market,
               COUNT(*) as total,
               SUM(c.correct) as correct,
               ROUND(100.0 * SUM(c.correct) / COUNT(*), 1) as pct
        FROM calibration_log c
        JOIN matches m ON m.id = c.match_id
        WHERE c.market IS NOT NULL
          AND m.reviewed = 1
          AND m.actual_home_goals IS NOT NULL
          {recent_clause}
        GROUP BY c.market
    """
    acc_by_market = conn.execute(
        acc_sql.format(recent_clause="")
    ).fetchall()
    recent_acc_by_market = conn.execute(
        acc_sql.format(recent_clause="AND m.reviewed_at >= date('now', '-30 days')")
    ).fetchall()

    last_retrain = conn.execute("""
        SELECT MAX(created_at) as last_time,
               examples_after as last_examples,
               resolved_entries_after as last_resolved_entries
        FROM model_retrain_log
    """).fetchone()

    conn.close()
    return {
        "total_calibration_entries": total,
        "recent_30d": recent,
        "resolved_entries": resolved,
        "accuracy_by_market": [dict(r) for r in acc_by_market],
        "recent_accuracy_by_market": [dict(r) for r in recent_acc_by_market],
        "last_retrain_time": last_retrain["last_time"] if last_retrain else None,
        "last_retrain_examples": last_retrain["last_examples"] if last_retrain else 0,
        "last_retrain_resolved_entries": (
            last_retrain["last_resolved_entries"] if last_retrain else None
        ),
    }


def log_retrain(triggered_by: str, examples_before: int, examples_after: int,
                acc_1x2_before: float, acc_1x2_after: float,
                acc_ou_before: float, acc_ou_after: float,
                resolved_entries: int = None):
    """Log a model retrain event."""
    conn = get_db()
    conn.execute("""
        INSERT INTO model_retrain_log
            (triggered_by, examples_before, examples_after,
             accuracy_1x2_before, accuracy_1x2_after,
             accuracy_ou_before, accuracy_ou_after, resolved_entries_after)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (triggered_by, examples_before, examples_after,
          acc_1x2_before, acc_1x2_after,
          acc_ou_before, acc_ou_after, resolved_entries))
    conn.commit()
    conn.close()


# ── Pending results tracking ─────────────────────────────────────
# A lightweight JSON file that tracks which matches still need their
# results scraped.  Every predict run appends; update_results removes
# entries once scores are written to the DB.

PENDING_PATH = DB_DIR / "data" / "pending_results.json"


def _load_pending() -> list:
    if PENDING_PATH.exists():
        try:
            return json.loads(PENDING_PATH.read_text())
        except Exception:
            return []
    return []


def _save_pending(entries: list):
    PENDING_PATH.parent.mkdir(parents=True, exist_ok=True)
    PENDING_PATH.write_text(json.dumps(entries, indent=2))


def add_pending_result(match_id: int, forebet_url: str, home_team: str, away_team: str):
    """Add a match to the pending-results tracker (idempotent by URL)."""
    entries = _load_pending()
    if any(e.get("forebet_url") == forebet_url for e in entries):
        return
    entries.append({
        "match_id": match_id,
        "forebet_url": forebet_url,
        "home_team": home_team,
        "away_team": away_team,
        "added": datetime.now().isoformat(),
    })
    _save_pending(entries)


def remove_pending_result(forebet_url: str):
    """Remove a match from the pending-results tracker."""
    entries = _load_pending()
    entries = [e for e in entries if e.get("forebet_url") != forebet_url]
    _save_pending(entries)


def get_pending_results() -> list:
    """Return all pending result entries."""
    return _load_pending()


# Auto-initialize on import
if not DB_PATH.exists():
    init_db()
