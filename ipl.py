# Module imports.
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
import streamlit as st

# Set up page configuration.
st.set_page_config(
    page_title="ipl",
    page_icon='data:image/svg+xml,<svg xmlns="http://www.w3.org/2000/svg" enable-background="new 0 0 24 24" height="24px" viewBox="0 0 24 24" width="24px" fill="%23FFFFFF"><g><path d="M0,0h24v24H0V0z" fill="none"/></g><g><path d="M20,10V8h-4V4h-2v4h-4V4H8v4H4v2h4v4H4v2h4v4h2v-4h4v4h2v-4h4v-2h-4v-4H20z M14,14h-4v-4h4V14z"/></g></svg>',
    layout="wide",
)

# Maps historical team names to current abbreviations.
team_abbreviations: Dict[str, str] = {
    "Punjab Kings": "PBKS",
    "Delhi Capitals": "DC",
    "Delhi Daredevils": "DC",
    "Sunrisers Hyderabad": "SRH",
    "Kolkata Knight Riders": "KKR",
    "Mumbai Indians": "MI",
    "Chennai Super Kings": "CSK",
    "Royal Challengers Bengaluru": "RCB",
    "Royal Challengers Bangalore": "RCB",
    "Rajasthan Royals": "RR",
    "Gujarat Titans": "GT",
    "Lucknow Super Giants": "LSG",
    "Deccan Chargers": "DC",
    "Pune Warriors": "PWI",
    "Kochi Tuskers Kerala": "KTK",
    "Rising Pune Supergiant": "RPS",
    "Rising Pune Supergiants": "RPS",
    "Gujarat Lions": "GL",
    "Kings XI Punjab": "PBKS",
}

# Maps abbreviations back to full names for display tabs.
abbrev_to_full: Dict[str, str] = {
    "PBKS": "Punjab Kings",
    "DC": "Delhi Capitals",
    "SRH": "Sunrisers Hyderabad",
    "KKR": "Kolkata Knight Riders",
    "MI": "Mumbai Indians",
    "CSK": "Chennai Super Kings",
    "RCB": "Royal Challengers Bengaluru",
    "RR": "Rajasthan Royals",
    "GT": "Gujarat Titans",
    "LSG": "Lucknow Super Giants",
    "PWI": "Pune Warriors",
    "KTK": "Kochi Tuskers Kerala",
    "RPS": "Rising Pune Supergiant",
    "GL": "Gujarat Lions",
}

# Standardizes venue names.
venue_mapping: Dict[str, str] = {
    "Wankhede Stadium, Mumbai": "Wankhede Stadium",
    "Arun Jaitley Stadium, Delhi": "Arun Jaitley Stadium",
    "Arun Jaitley": "Arun Jaitley Stadium",
    "Feroz Shah Kotla": "Arun Jaitley Stadium",
    "Brabourne Stadium, Mumbai": "Brabourne Stadium",
    "Dr DY Patil Sports Academy, Mumbai": "Dr DY Patil Sports Academy",
    "Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium, Visakhapatnam": "Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium",
    "Eden Gardens, Kolkata": "Eden Gardens",
    "Himachal Pradesh Cricket Association Stadium, Dharamsala": "Himachal Pradesh Cricket Association Stadium",
    "M Chinnaswamy Stadium, Bengaluru": "M Chinnaswamy Stadium",
    "M.Chinnaswamy Stadium": "M Chinnaswamy Stadium",
    "MA Chidambaram Stadium, Chepauk, Chennai": "MA Chidambaram Stadium",
    "MA Chidambaram Stadium, Chepauk": "MA Chidambaram Stadium",
    "Maharaja Yadavindra Singh International Cricket Stadium, Mullanpur": "Maharaja Yadavindra Singh International Cricket Stadium",
    "Maharaja Yadavindra Singh International Cricket Stadium, New Chandigarh": "Maharaja Yadavindra Singh International Cricket Stadium",
    "Maharashtra Cricket Association Stadium, Pune": "Maharashtra Cricket Association Stadium",
    "Punjab Cricket Association IS Bindra Stadium, Mohali": "Punjab Cricket Association IS Bindra Stadium",
    "Punjab Cricket Association IS Bindra Stadium": "Punjab Cricket Association IS Bindra Stadium",
    "Punjab Cricket Association IS Bindra Stadium, Mohali, Chandigarh": "Punjab Cricket Association IS Bindra Stadium",
    "Punjab Cricket Association Stadium, Mohali": "Punjab Cricket Association IS Bindra Stadium",
    "Rajiv Gandhi International Stadium, Uppal, Hyderabad": "Rajiv Gandhi International Stadium",
    "Rajiv Gandhi International Stadium, Uppal": "Rajiv Gandhi International Stadium",
    "Sawai Mansingh Stadium, Jaipur": "Sawai Mansingh Stadium",
    "Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium, Lucknow": "Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium",
    "Barsapara Cricket Stadium, Guwahati": "Barsapara Cricket Stadium",
    "Narendra Modi Stadium, Ahmedabad": "Narendra Modi Stadium",
    "Sardar Patel Stadium, Motera": "Narendra Modi Stadium",
    "OUTsurance Oval": "Mangaung Oval",
    "Zayed Cricket Stadium, Abu Dhabi": "Sheikh Zayed Stadium",
}


# Adds vertical whitespace.
def space_20() -> None:
    st.markdown("<div style='height: 20px;'></div>", unsafe_allow_html=True)


# Rounds numeric columns.
def round_df(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    # Identify numeric columns.
    cols: pd.Index = df.select_dtypes(include=[np.number]).columns

    # Use loc for assignment to avoid SettingWithCopyWarning if df is a slice.
    df_copy = df.copy()

    for col in cols:
        # Check if all values in the column are essentially integers.
        if (df_copy[col] % 1 == 0).all():
            df_copy.loc[:, col] = df_copy[col].astype(int)
        else:
            df_copy.loc[:, col] = df_copy[col].round(1)

    return df_copy


# Formats date to year-month-day.
def format_dash_date(date_val: Any) -> str:
    try:
        if pd.isna(date_val):
            return ""
        return pd.to_datetime(date_val).strftime("%Y.%m.%d")
    except Exception:
        return str(date_val).replace("|", "-").replace("/", "-")


# Parses a min-to-max range string.
def parse_input_range(input_str: str) -> Tuple[int | None, int | None]:
    try:
        if "-" in input_str:
            parts = input_str.split("-")
            return int(parts[0]), int(parts[1])
        else:
            val = int(input_str)
            return val, val
    except Exception:
        return None, None


# Loads and merges base data.
@st.cache_data
def load_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    try:
        # Data loading.
        df_id = pd.read_parquet("data/ipl/id.parquet")
        df_info = pd.read_parquet("data/ipl/info.parquet")

        # Extract season and venue from info and merge into id.
        season_map = df_info[df_info["field"] == "season"][
            ["match_id", "value1"]
        ].rename(columns={"value1": "season"})
        venue_map = df_info[df_info["field"] == "venue"][["match_id", "value1"]].rename(
            columns={"value1": "venue"}
        )

        # Ensure join keys are numeric.
        df_id["match_id"] = pd.to_numeric(df_id["match_id"], errors="coerce")
        season_map["match_id"] = pd.to_numeric(season_map["match_id"], errors="coerce")
        venue_map["match_id"] = pd.to_numeric(venue_map["match_id"], errors="coerce")

        df_id = df_id.merge(season_map, on="match_id", how="left")
        df_id = df_id.merge(venue_map, on="match_id", how="left")

        # Normalize names.
        for col in["batting_team", "bowling_team"]:
            df_id[col] = df_id[col].map(team_abbreviations).fillna(df_id[col])
        df_id["venue"] = df_id["venue"].map(venue_mapping).fillna(df_id["venue"])

        # Precalculate event flags.
        df_id["is_bf"] = (df_id["wides"].fillna(0) == 0).astype(int)
        df_id["is_legal_ball"] = (
            (df_id["wides"].fillna(0) == 0) & (df_id["noballs"].fillna(0) == 0)
        ).astype(int)
        df_id["is_4"] = (df_id["runs_off_bat"] == 4).astype(int)
        df_id["is_6"] = (df_id["runs_off_bat"] == 6).astype(int)
        df_id["is_1"] = (df_id["runs_off_bat"] == 1).astype(int)
        df_id["is_2"] = (df_id["runs_off_bat"] == 2).astype(int)
        df_id["is_3"] = (df_id["runs_off_bat"] == 3).astype(int)
        df_id["is_dot_bow"] = (
            (df_id["runs_off_bat"] == 0) & (df_id["extras"] == 0)
        ).astype(int)
        df_id["is_dot_bat"] = (
            (df_id["runs_off_bat"] == 0) & (df_id["wides"].fillna(0) == 0)
        ).astype(int)

        return df_id, df_info
    except Exception as e:
        st.error(f"error loading data: {e}")
        return pd.DataFrame(), pd.DataFrame()


# Extracts metadata and pivots margins.
def process_info_metadata(
    df_id: pd.DataFrame, df_info: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, set], pd.DataFrame]:
    winners = df_info[df_info["field"] == "winner"][["match_id", "value1"]].rename(
        columns={"value1": "winner"}
    )
    winners["winner"] = (
        winners["winner"].map(team_abbreviations).fillna(winners["winner"])
    )

    squad_info = df_info[df_info["field"] == "player"][["match_id", "value1", "value2"]]
    squad_info.columns =["match_id", "team", "player"]
    squad_info["team"] = (
        squad_info["team"].map(team_abbreviations).fillna(squad_info["team"])
    )

    player_to_teams = squad_info.groupby("player")["team"].apply(set).to_dict()

    dates = df_info[df_info["field"] == "date"][["match_id", "value1"]].rename(
        columns={"value1": "date"}
    )
    toss_w = df_info[df_info["field"] == "toss_winner"][["match_id", "value1"]].rename(
        columns={"value1": "toss_winner"}
    )
    toss_w["toss_winner"] = (
        toss_w["toss_winner"].map(team_abbreviations).fillna(toss_w["toss_winner"])
    )
    toss_d = df_info[df_info["field"] == "toss_decision"][["match_id", "value1"]
    ].rename(columns={"value1": "toss_decision"})

    match_meta = df_id[["match_id", "venue", "season"]].drop_duplicates().copy()
    match_meta = (
        match_meta.merge(dates, on="match_id", how="left")
        .merge(winners, on="match_id", how="left")
        .merge(toss_w, on="match_id", how="left")
        .merge(toss_d, on="match_id", how="left")
    )

    # Force margins to numeric.
    margins = df_info[df_info["field"].isin(["winner_runs", "winner_wickets"])][
        ["match_id", "field", "value1"]
    ]
    margins["value1"] = pd.to_numeric(margins["value1"], errors="coerce")

    margin_p = margins.pivot_table(
        index="match_id", columns="field", values="value1", aggfunc="first"
    ).reset_index()
    match_meta = match_meta.merge(margin_p, on="match_id", how="left")

    return winners, squad_info, player_to_teams, match_meta


# Batting stats engine.
def get_batting_stats(
    df: pd.DataFrame, winners_df: pd.DataFrame, squad_df: pd.DataFrame
) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    rel_matches = df["match_id"].unique()
    mat_counts = (
        squad_df[squad_df["match_id"].isin(rel_matches)]
        .groupby("player")["match_id"]
        .nunique()
        .reset_index(name="mat")
    )

    match_batting = (
        df.groupby(["match_id", "striker"])
        .agg(
            runs=("runs_off_bat", "sum"),
            bf=("is_bf", "sum"),
            fours=("is_4", "sum"),
            sixes=("is_6", "sum"),
            ones=("is_1", "sum"),
            twos=("is_2", "sum"),
            threes=("is_3", "sum"),
            dots=("is_dot_bat", "sum"),
            innings_val=("innings", "first"),
            batting_team=("batting_team", "first"),
        )
        .reset_index()
    )

    inn_counts = (
        match_batting[match_batting["bf"] > 0]
        .groupby("striker")["match_id"]
        .nunique()
        .reset_index(name="inn")
        .rename(columns={"striker": "player"})
    )

    dismissals = (
        df[df["player_dismissed"].notna()]
        .groupby(["match_id", "player_dismissed"])
        .size()
        .reset_index()
    )
    match_batting = match_batting.merge(
        dismissals,
        left_on=["match_id", "striker"],
        right_on=["match_id", "player_dismissed"],
        how="left",
    )
    # 0 is the column name created by the size aggregation.
    match_batting["is_out"] = match_batting[0].fillna(0).astype(int)

    match_batting = match_batting.merge(
        winners_df.rename(columns={"winner": "winner_team"}), on="match_id", how="left"
    )

    # Not out in winning cause.
    match_batting["is_nw"] = (
        (match_batting["is_out"] == 0)
        & (match_batting["winner_team"].notna())
        & (match_batting["batting_team"] == match_batting["winner_team"])
    ).astype(int)

    stats = (
        match_batting.groupby("striker")
        .agg(
            runs=("runs", "sum"),
            bf=("bf", "sum"),
            hs=("runs", "max"),
            outs=("is_out", "sum"),
            fours=("fours", "sum"),
            sixes=("sixes", "sum"),
            ones=("ones", "sum"),
            twos=("twos", "sum"),
            threes=("threes", "sum"),
            dots=("dots", "sum"),
            ducks=(
                "runs",
                lambda x: (
                    (x == 0) & (match_batting.loc[x.index, "is_out"] == 1)
                ).sum(),
            ),
            median=("runs", "median"),
            thirties=("runs", lambda x: (x >= 30).sum()),
            fifties=("runs", lambda x: (x >= 50).sum()),
            hundreds=("runs", lambda x: (x >= 100).sum()),
            nw=("is_nw", "sum"),
        )
        .reset_index()
        .rename(columns={"striker": "player"})
    )

    stats = (
        stats.merge(mat_counts, on="player", how="left")
        .merge(inn_counts, on="player", how="left")
        .fillna(0)
    )

    # Derived metrics.
    stats["no"] = stats["inn"] - stats["outs"]
    # Average is runs per out.
    stats["ba-av"] = np.where(stats["outs"] > 0, stats["runs"] / stats["outs"], 0)
    # Strike rate is runs per balls faced times 100.
    stats["ba-sr"] = np.where(stats["bf"] > 0, stats["runs"] / stats["bf"] * 100, 0)
    stats["dot %"] = np.where(stats["bf"] > 0, (stats["dots"] / stats["bf"] * 100), 0)
    # Boundary percentage is boundary runs per total runs.
    stats["bnd %"] = np.where(
        stats["runs"] > 0,
        ((stats["fours"] * 4) + (stats["sixes"] * 6)) / stats["runs"] * 100,
        0,
    )

    col_order =[
        "player",
        "mat",
        "inn",
        "bf",
        "runs",
        "hs",
        "median",
        "ba-av",
        "ba-sr",
        "fours",
        "sixes",
        "ones",
        "twos",
        "threes",
        "dots",
        "ducks",
        "thirties",
        "fifties",
        "hundreds",
        "outs",
        "no",
        "nw",
        "dot %",
        "bnd %",
    ]
    return stats[col_order]


# Bowling stats engine.
def get_bowling_stats(df: pd.DataFrame, squad_df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    # Use a copy to avoid SettingWithCopyWarning if df is a slice.
    df_working = df.copy()

    rel_matches = df_working["match_id"].unique()
    mat_counts = (
        squad_df[squad_df["match_id"].isin(rel_matches)]
        .groupby("player")["match_id"]
        .nunique()
        .reset_index(name="mat")
    )

    df_working["ov_num"] = df_working["ball"].astype(int)
    over_stats = (
        df_working.groupby(["match_id", "innings", "bowler", "ov_num"])
        .agg(
            r=("runs_off_bat", "sum"),
            w=("wides", "sum"),
            n=("noballs", "sum"),
            legal=("is_legal_ball", "sum"),
        )
        .reset_index()
    )
    # Maiden over is 0 runs off bat, 0 wides, 0 no-balls, and exactly 6 legal balls.
    maidens = (
        over_stats[
            (
                over_stats["r"] + over_stats["w"].fillna(0) + over_stats["n"].fillna(0)
                == 0
            )
            & (over_stats["legal"] == 6)
        ]
        .groupby("bowler")
        .size()
        .reset_index(name="maidens")
        .rename(columns={"bowler": "player"})
    )

    match_bowling = (
        df_working.groupby(["match_id", "bowler"])
        .agg(
            r_con=("runs_off_bat", "sum"),
            wides=("wides", "sum"),
            nobs=("noballs", "sum"),
            legal_balls=("is_legal_ball", "sum"),
            wickets=(
                "wicket_type",
                lambda x: ((x.notna()) & (~x.isin(["run out", "retired hurt"]))).sum(),
            ),
            fours=("is_4", "sum"),
            sixes=("is_6", "sum"),
            dots=("is_dot_bow", "sum"),
        )
        .reset_index()
    )

    inn_counts = (
        match_bowling[match_bowling["legal_balls"] > 0]
        .groupby("bowler")["match_id"]
        .nunique()
        .reset_index(name="inn")
        .rename(columns={"bowler": "player"})
    )
    match_bowling["total_runs"] = (
        match_bowling["r_con"]
        + match_bowling["wides"].fillna(0)
        + match_bowling["nobs"].fillna(0)
    )

    stats = (
        match_bowling.groupby("bowler")
        .agg(
            balls=("legal_balls", "sum"),
            rcon=("total_runs", "sum"),
            wickets=("wickets", "sum"),
            fours=("fours", "sum"),
            sixes=("sixes", "sum"),
            dots=("dots", "sum"),
            nb=("nobs", "sum"),
            wd=("wides", "sum"),
            three_w=("wickets", lambda x: (x >= 3).sum()),
            four_w=("wickets", lambda x: (x >= 4).sum()),
            five_w=("wickets", lambda x: (x >= 5).sum()),
        )
        .reset_index()
        .rename(
            columns={
                "bowler": "player",
                "three_w": "three-w",
                "four_w": "four-w",
                "five_w": "five-w",
            }
        )
    )

    # Best figures: most wickets, then least runs.
    match_bowling["rank_val"] = (
        match_bowling["wickets"] * 1000 - match_bowling["total_runs"]
    )
    best_idx = match_bowling.groupby("bowler")["rank_val"].idxmax()
    best_df = match_bowling.loc[best_idx, ["bowler", "wickets", "total_runs"]].rename(
        columns={"bowler": "player"}
    )
    best_df["best"] = (
        best_df["wickets"].astype(int).astype(str)
        + "|"
        + best_df["total_runs"].astype(int).astype(str)
    )

    stats = (
        stats.merge(mat_counts, on="player", how="left")
        .merge(inn_counts, on="player", how="left")
        .merge(best_df[["player", "best"]], on="player", how="left")
        .merge(maidens, on="player", how="left")
        .fillna(0)
    )

    # Derived metrics.
    stats["overs"] = stats["balls"].apply(lambda x: f"{int(x // 6)}.{int(x % 6)}")
    # Economy is runs per over.
    stats["econ"] = np.where(
        stats["balls"] > 0, stats["rcon"] / (stats["balls"] / 6), 0
    )
    # Strike rate is balls per wicket.
    stats["bw-sr"] = np.where(
        stats["wickets"] > 0, stats["balls"] / stats["wickets"], stats["balls"]
    )
    # Average is runs per wicket.
    stats["bw-av"] = np.where(
        stats["wickets"] > 0, stats["rcon"] / stats["wickets"], stats["rcon"]
    )
    stats["dot %"] = np.where(
        stats["balls"] > 0, (stats["dots"] / stats["balls"] * 100), 0
    )
    stats["bnd %"] = np.where(
        stats["balls"] > 0,
        ((stats["fours"] + stats["sixes"]) / stats["balls"] * 100),
        0,
    )

    col_order =[
        "player",
        "mat",
        "inn",
        "overs",
        "balls",
        "rcon",
        "wickets",
        "econ",
        "bw-sr",
        "bw-av",
        "dots",
        "maidens",
        "wd",
        "nb",
        "three-w",
        "four-w",
        "five-w",
        "fours",
        "sixes",
        "best",
        "dot %",
        "bnd %",
    ]
    return stats[col_order]


# Formats match list rows.
def format_match_summary_row(
    mid: int, meta: pd.Series, m_scores: pd.DataFrame, t_map: Dict[int, str]
) -> Dict[str, str] | None:
    g = m_scores[m_scores["match_id"] == mid]

    # Score format: runs, wickets, overs, team.
    def fmt_score(row: pd.Series) -> str:
        return f"{int(row['total'])}_{int(row['wickets'])}_{row['ov']} {row['batting_team']}"

    r1 = g[g["innings"] == 1]
    if r1.empty:
        return None

    s1 = fmt_score(r1.iloc[0])

    r2 = g[g["innings"] == 2]
    if r2.empty:
        s2 = "not-played"
        res_str = "no-result"
    else:
        s2 = fmt_score(r2.iloc[0])

        if pd.notna(meta["winner"]):
            t1_team = r1.iloc[0]["batting_team"]
            t2_team = r2.iloc[0]["batting_team"]
            loser = t2_team if meta["winner"] == t1_team else t1_team

            # Format winner, loser, and margin.
            m_r, m_w = meta["winner_runs"], meta["winner_wickets"]
            if pd.notna(m_r) and m_r > 0:
                m_str = f"{int(m_r)}r"
            elif pd.notna(m_w) and m_w > 0:
                m_str = f"{int(m_w)}w"
            else:
                m_str = "0r"
            res_str = f"✓{meta['winner']}_{loser}_{m_str}"
        else:
            # Super over check.
            s3, s4 = g[g["innings"] == 3], g[g["innings"] == 4]
            if not s3.empty and not s4.empty:
                t3_tot, t4_tot = s3.iloc[0]["total"], s4.iloc[0]["total"]
                so_winner = (
                    s3.iloc[0]["batting_team"]
                    if t3_tot > t4_tot
                    else s4.iloc[0]["batting_team"]
                )
                res_str = f"✓{so_winner}_super-over"
            else:
                res_str = "no-result"

    return {
        "date": format_dash_date(meta["date"]),
        "match": t_map.get(mid, ""),
        "1inningscore": s1,
        "2inningscore": s2,
        "result": res_str,
    }


# Profile page logic.
def profile_page() -> None:
    df_id, df_info = load_data()
    if df_id.empty:
        return
    winners_df, squad_df, player_teams, _ = process_info_metadata(df_id, df_info)

    u_players: List[str] = sorted(df_id["striker"].dropna().unique())
    u_teams: List[str] = sorted(list(set(team_abbreviations.values())))

    sel_teams: List[str] = st.sidebar.multiselect(
        "team", options=u_teams, default=u_teams, placeholder=""
    )

    f_players = u_players
    if sel_teams and len(sel_teams) < len(u_teams):
        f_players =[
            p
            for p in u_players
            if any(t in sel_teams for t in player_teams.get(p, set()))
        ]

    sel_players: List[str] = st.sidebar.multiselect(
        "player", options=f_players, default=f_players, placeholder=""
    )
    set_inn: int = st.sidebar.number_input("set_innings", 0, 4, 0)
    m_balls: int = st.sidebar.number_input("min_balls", 0, 10000, 0, 100)
    m_runs: int = st.sidebar.number_input("min_runs", 0, 10000, 0, 100)

    ov_raw: str = st.sidebar.text_input("range_overs", "1-20")
    yr_raw: str = st.sidebar.text_input("range_years", "2008-2026")
    o_min, o_max = parse_input_range(ov_raw)
    y_min, y_max = parse_input_range(yr_raw)
    if o_min is None or y_min is None:
        st.warning("please ensure year and over ranges are valid.")
        return

    # Filter data based on season and over range.
    mask = (
        pd.to_numeric(df_id["season"], errors="coerce")
        .fillna(0)
        .astype(int)
        .between(y_min, y_max)
    ) & ((df_id["ball"].astype(int) + 1).between(o_min, o_max))

    if set_inn != 0:
        mask &= df_id["innings"] == set_inn
    else:
        mask &= df_id["innings"].isin([1, 2])

    df_f = df_id[mask].copy()

    # Subset by team: these are views if filtered, but safe since functions copy internally.
    if not sel_teams or len(sel_teams) == len(u_teams):
        df_bat_f = df_f
        df_bow_f = df_f
    else:
        df_bat_f = df_f[df_f["batting_team"].isin(sel_teams)]
        df_bow_f = df_f[df_f["bowling_team"].isin(sel_teams)]

    b_s = get_batting_stats(df_bat_f, winners_df, squad_df)
    w_s = get_bowling_stats(df_bow_f, squad_df)

    with st.container():
        st.info("batting profile")
        space_20()
        if not b_s.empty:
            b_f = b_s[
                (b_s["player"].isin(sel_players))
                & (b_s["bf"] >= m_balls)
                & (b_s["runs"] >= m_runs)
            ]
            st.dataframe(
                round_df(b_f).sort_values("runs", ascending=False),
                width="stretch",
                hide_index=True,
            )

        space_20()
        st.info("bowling profile")
        space_20()
        if not w_s.empty:
            # Variable mballs filters balls faced, and mruns filters runs conceded for bowling.
            w_f = w_s[
                (w_s["player"].isin(sel_players))
                & (w_s["balls"] >= m_balls)
                & (w_s["rcon"] >= m_runs)
            ]
            st.dataframe(
                round_df(w_f).sort_values("wickets", ascending=False),
                width="stretch",
                hide_index=True,
            )


# Yearly breakdown page.
def in_year_page() -> None:
    df_id, df_info = load_data()
    if df_id.empty:
        return
    winners_df, squad_df, player_teams, _ = process_info_metadata(df_id, df_info)

    u_players: List[str] = sorted(df_id["striker"].dropna().unique())
    u_teams: List[str] = sorted(list(set(team_abbreviations.values())))
    sel_teams: List[str] = st.sidebar.multiselect(
        "team", options=u_teams, default=u_teams, placeholder=""
    )

    f_players = u_players
    if sel_teams and len(sel_teams) < len(u_teams):
        f_players =[
            p
            for p in u_players
            if any(t in sel_teams for t in player_teams.get(p, set()))
        ]

    sel_player: str | None = st.sidebar.selectbox(
        "player", options=f_players, index=None, placeholder=""
    )
    if not sel_player:
        return

    player_mids_df = squad_df[squad_df["player"] == sel_player]
    if sel_teams and len(sel_teams) < len(u_teams):
        player_mids_df = player_mids_df[player_mids_df["team"].isin(sel_teams)]

    player_mids = player_mids_df["match_id"].unique()
    # Base context for the selected player matches.
    df_p_context = df_id[df_id["match_id"].isin(player_mids)].copy()
    df_p_context = df_p_context[df_p_context["innings"].isin([1, 2])].copy()

    def get_yearly_breakdown(
        data: pd.DataFrame,
        calc_func: callable,
        player_name: str,
        is_batting: bool = True,
    ) -> pd.DataFrame:
        # Calculates stats year-by-year and returns combined DataFrame.
        all_stats = (
            calc_func(data, winners_df, squad_df)
            if is_batting
            else calc_func(data, squad_df)
        )
        all_row = all_stats[all_stats["player"] == player_name].copy()
        if all_row.empty:
            return pd.DataFrame()
        all_row.insert(0, "year", "All")

        years = sorted(data["season"].unique(), reverse=True)
        breakdown_list = [all_row]
        for yr in years:
            df_yr = data[data["season"] == yr]
            yr_stats_all = (
                calc_func(df_yr, winners_df, squad_df)
                if is_batting
                else calc_func(df_yr, squad_df)
            )
            yr_row = yr_stats_all[yr_stats_all["player"] == player_name].copy()
            if not yr_row.empty:
                yr_row.insert(0, "year", yr)
                breakdown_list.append(yr_row)

        final_df = pd.concat(breakdown_list, ignore_index=True)
        if "player" in final_df.columns:
            final_df = final_df.drop(columns=["player"])
        return round_df(final_df)

    with st.container():
        st.info(f"batting profile of {sel_player} across years")
        space_20()
        b_brk = get_yearly_breakdown(df_p_context, get_batting_stats, sel_player, True)
        if not b_brk.empty:
            st.dataframe(b_brk, width="stretch", hide_index=True)

        space_20()
        st.info(f"bowling profile of {sel_player} across years")
        space_20()
        w_brk = get_yearly_breakdown(df_p_context, get_bowling_stats, sel_player, False)
        if not w_brk.empty:
            st.dataframe(w_brk, width="stretch", hide_index=True)


# Venue breakdown page.
def in_venue_page() -> None:
    df_id, df_info = load_data()
    if df_id.empty:
        return
    winners_df, squad_df, player_teams, _ = process_info_metadata(df_id, df_info)

    unique_venues: List[str] = sorted(df_id["venue"].dropna().unique())
    sel_v: str | None = st.sidebar.selectbox(
        "select_venue", options=unique_venues, index=None, placeholder=""
    )
    u_teams: List[str] = sorted(list(set(team_abbreviations.values())))
    sel_teams: List[str] = st.sidebar.multiselect(
        "team", options=u_teams, default=u_teams, placeholder=""
    )

    if sel_v:
        # Mode 1: show all player stats at a specific venue.
        v_mids = df_id[df_id["venue"] == sel_v]["match_id"].unique()
        v_players: List[str] = sorted(
            squad_df[squad_df["match_id"].isin(v_mids)]["player"].unique()
        )
        if sel_teams and len(sel_teams) < len(u_teams):
            v_players =[
                p
                for p in v_players
                if any(t in sel_teams for t in player_teams.get(p, set()))
            ]
        sel_players: List[str] = st.sidebar.multiselect(
            "player", options=v_players, default=v_players, placeholder=""
        )
        df_v = df_id[(df_id["venue"] == sel_v) & (df_id["innings"].isin([1, 2]))].copy()

        with st.container():
            st.info(f"batting profile at {sel_v}")
            space_20()
            b_stats = get_batting_stats(df_v, winners_df, squad_df)
            if not b_stats.empty:
                b_f = b_stats[b_stats["player"].isin(sel_players)]
                st.dataframe(
                    round_df(b_f).sort_values("runs", ascending=False),
                    width="stretch",
                    hide_index=True,
                )

            space_20()
            st.info(f"bowling profile at {sel_v}")
            space_20()
            w_stats = get_bowling_stats(df_v, squad_df)
            if not w_stats.empty:
                w_f = w_stats[w_stats["player"].isin(sel_players)]
                st.dataframe(
                    round_df(w_f).sort_values("wickets", ascending=False),
                    width="stretch",
                    hide_index=True,
                )
    else:
        # Mode 2: show breakdown of a specific player across all venues.
        all_players: List[str] = sorted(df_id["striker"].dropna().unique())
        if sel_teams and len(sel_teams) < len(u_teams):
            all_players =[
                p
                for p in all_players
                if any(t in sel_teams for t in player_teams.get(p, set()))
            ]
        sel_player: str | None = st.sidebar.selectbox(
            "player", options=all_players, index=None, placeholder=""
        )
        if not sel_player:
            return

        player_mids_df = squad_df[squad_df["player"] == sel_player]
        if sel_teams and len(sel_teams) < len(u_teams):
            player_mids_df = player_mids_df[player_mids_df["team"].isin(sel_teams)]

        player_mids = player_mids_df["match_id"].unique()
        df_p_context = df_id[df_id["match_id"].isin(player_mids)].copy()
        df_p_context = df_p_context[df_p_context["innings"].isin([1, 2])].copy()

        def get_venue_breakdown(
            data: pd.DataFrame,
            calc_func: callable,
            player_name: str,
            is_batting: bool = True,
        ) -> pd.DataFrame:
            # Calculates stats venue-by-venue and returns combined DataFrame.
            all_stats = (
                calc_func(data, winners_df, squad_df)
                if is_batting
                else calc_func(data, squad_df)
            )
            all_r = all_stats[all_stats["player"] == player_name].copy()
            if all_r.empty:
                return pd.DataFrame()
            all_r.insert(0, "venue", "All")
            rows = [all_r]

            for vname in sorted(data["venue"].dropna().unique()):
                v_data = data[data["venue"] == vname]
                v_stats_all = (
                    calc_func(v_data, winners_df, squad_df)
                    if is_batting
                    else calc_func(v_data, squad_df)
                )
                v_r = v_stats_all[v_stats_all["player"] == player_name].copy()
                if not v_r.empty:
                    v_r.insert(0, "venue", vname)
                    rows.append(v_r)
            res = pd.concat(rows, ignore_index=True)
            if "player" in res.columns:
                res = res.drop(columns=["player"])
            return res

        with st.container():
            st.info(f"batting profile of {sel_player} across venues")
            space_20()
            b_break = get_venue_breakdown(
                df_p_context, get_batting_stats, sel_player, True
            )
            if not b_break.empty:
                st.dataframe(
                    round_df(b_break),
                    width="stretch",
                    hide_index=True,
                )

            space_20()
            st.info(f"bowling profile of {sel_player} across venues")
            space_20()
            w_break = get_venue_breakdown(
                df_p_context, get_bowling_stats, sel_player, False
            )
            if not w_break.empty:
                st.dataframe(
                    round_df(w_break),
                    width="stretch",
                    hide_index=True,
                )


# Match performance page.
def in_match_page() -> None:
    df_id, df_info = load_data()
    if df_id.empty:
        return
    winners_df, squad_df, player_teams, match_meta = process_info_metadata(
        df_id, df_info
    )

    u_players: List[str] = sorted(df_id["striker"].dropna().unique())
    u_teams: List[str] = sorted(list(set(team_abbreviations.values())))
    sel_teams: List[str] = st.sidebar.multiselect(
        "team", options=u_teams, default=u_teams, placeholder=""
    )

    f_players = u_players
    if sel_teams and len(sel_teams) < len(u_teams):
        f_players =[
            p
            for p in u_players
            if any(t in sel_teams for t in player_teams.get(p, set()))
        ]

    sel_player: str | None = st.sidebar.selectbox(
        "player", options=f_players, index=None, placeholder=""
    )
    if not sel_player:
        return

    player_mids_df = squad_df[squad_df["player"] == sel_player]
    if sel_teams and len(sel_teams) < len(u_teams):
        player_mids_df = player_mids_df[player_mids_df["team"].isin(sel_teams)]

    player_mids = player_mids_df["match_id"].unique()
    df_p_context = df_id[df_id["match_id"].isin(player_mids)].copy()
    df_p_context = df_p_context[df_p_context["innings"].isin([1, 2])].copy()

    # Fix for empty match column using first batting and bowling team logic.
    match_teams = df_id.drop_duplicates("match_id")[["match_id", "batting_team", "bowling_team"]
    ]
    t_map = {
        row["match_id"]: f"{row['batting_team']}_{row['bowling_team']}"
        for _, row in match_teams.iterrows()
    }

    # Batting performance across matches.
    st.info(f"batting profile of {sel_player} across matches")
    space_20()
    if not df_p_context.empty:
        all_bat_stats = get_batting_stats(df_p_context, winners_df, squad_df)
        agg_bat = all_bat_stats[all_bat_stats["player"] == sel_player]
        st.dataframe(round_df(agg_bat), width="stretch", hide_index=True)
        space_20()

        df_bat_p = df_p_context[df_p_context["striker"] == sel_player]
        m_bat = (
            df_bat_p.groupby("match_id")
            .agg(
                bf=("is_bf", "sum"),
                runs=("runs_off_bat", "sum"),
                fours=("is_4", "sum"),
                sixes=("is_6", "sum"),
                ones=("is_1", "sum"),
                twos=("is_2", "sum"),
                threes=("is_3", "sum"),
                dots=("is_dot_bat", "sum"),
                bat_team=("batting_team", "first"),
            )
            .reset_index()
        )

        outs = (
            df_p_context[df_p_context["player_dismissed"] == sel_player]
            .groupby("match_id")
            .size()
            .reset_index(name="outs")
        )
        m_bat = m_bat.merge(outs, on="match_id", how="left").fillna({"outs": 0})

        # Modifications on mbat derived from groupby and safe.
        m_bat["ducks"] = ((m_bat["runs"] == 0) & (m_bat["outs"] == 1)).astype(int)
        m_bat["no"] = (m_bat["outs"] == 0).astype(int)
        m_bat["ba-av"] = m_bat["runs"]
        m_bat["ba-sr"] = np.where(m_bat["bf"] > 0, m_bat["runs"] / m_bat["bf"] * 100, 0)
        m_bat["thirties"] = (m_bat["runs"] >= 30).astype(int)
        m_bat["fifties"] = (m_bat["runs"] >= 50).astype(int)
        m_bat["hundred"] = (m_bat["runs"] >= 100).astype(int)
        m_bat["dot %"] = np.where(m_bat["bf"] > 0, m_bat["dots"] / m_bat["bf"] * 100, 0)
        m_bat["bnd %"] = np.where(
            m_bat["runs"] > 0,
            ((m_bat["fours"] * 4) + (m_bat["sixes"] * 6)) / m_bat["runs"] * 100,
            0,
        )

        m_bat = m_bat.merge(
            match_meta[["match_id", "date", "winner"]], on="match_id", how="left"
        )
        m_bat["match"] = m_bat["match_id"].map(t_map)
        m_bat["nw"] = (
            (m_bat["no"] == 1) & (m_bat["bat_team"] == m_bat["winner"])
        ).astype(int)
        m_bat["dt"] = pd.to_datetime(m_bat["date"])
        m_bat = m_bat.sort_values("dt", ascending=False)
        m_bat["date"] = m_bat["dt"].apply(format_dash_date)

        col_view =[
            "date",
            "match",
            "bf",
            "runs",
            "ducks",
            "ba-av",
            "ba-sr",
            "thirties",
            "fifties",
            "hundred",
            "fours",
            "sixes",
            "ones",
            "twos",
            "threes",
            "outs",
            "no",
            "nw",
            "dot %",
            "bnd %",
        ]
        st.dataframe(
            round_df(m_bat[col_view]),
            width="stretch",
            hide_index=True,
        )

    space_20()
    # Bowling performance across matches.
    st.info(f"bowling profile {sel_player} across matches")
    space_20()
    if not df_p_context.empty:
        all_bow_stats = get_bowling_stats(df_p_context, squad_df)
        agg_bow = all_bow_stats[all_bow_stats["player"] == sel_player]
        st.dataframe(round_df(agg_bow), width="stretch", hide_index=True)
        space_20()

        df_bow_p = df_p_context[df_p_context["bowler"] == sel_player]
        m_bow = (
            df_bow_p.groupby("match_id")
            .agg(
                balls=("is_legal_ball", "sum"),
                r_bat=("runs_off_bat", "sum"),
                wickets=(
                    "wicket_type",
                    lambda x: (
                        (x.notna()) & (~x.isin(["run out", "retired hurt"]))
                    ).sum(),
                ),
                fours=("is_4", "sum"),
                sixes=("is_6", "sum"),
                dots=("is_dot_bow", "sum"),
                wd=("wides", "sum"),
                nb=("noballs", "sum"),
            )
            .reset_index()
        )

        # Modifications on mbow derived from groupby and safe.
        m_bow["rcon"] = m_bow["r_bat"] + m_bow["wd"].fillna(0) + m_bow["nb"].fillna(0)
        m_bow["overs"] = m_bow["balls"].apply(lambda x: f"{x // 6}.{x % 6}")
        m_bow["maidens"] = 0
        m_bow["econ"] = np.where(
            m_bow["balls"] > 0, m_bow["rcon"] / (m_bow["balls"] / 6), 0
        )
        m_bow["bw-av"] = np.where(
            m_bow["wickets"] > 0, m_bow["rcon"] / m_bow["wickets"], m_bow["rcon"]
        )
        m_bow["bw-sr"] = np.where(
            m_bow["wickets"] > 0, m_bow["balls"] / m_bow["wickets"], m_bow["balls"]
        )
        m_bow["three-w"] = (m_bow["wickets"] >= 3).astype(int)
        m_bow["four-w"] = (m_bow["wickets"] >= 4).astype(int)
        m_bow["five-w"] = (m_bow["wickets"] >= 5).astype(int)
        m_bow["best"] = m_bow["wickets"].astype(str) + "|" + m_bow["rcon"].astype(str)
        m_bow["dot %"] = np.where(
            m_bow["balls"] > 0, (m_bow["dots"] / m_bow["balls"] * 100), 0
        )
        m_bow["bnd %"] = np.where(
            m_bow["balls"] > 0,
            (m_bow["fours"] + m_bow["sixes"]) / m_bow["balls"] * 100,
            0,
        )

        m_bow = m_bow.merge(match_meta[["match_id", "date"]], on="match_id", how="left")
        m_bow["match"] = m_bow["match_id"].map(t_map)
        m_bow["dt"] = pd.to_datetime(m_bow["date"])
        m_bow = m_bow.sort_values("dt", ascending=False)
        m_bow["date"] = m_bow["dt"].apply(format_dash_date)

        col_view_bow =[
            "date",
            "match",
            "overs",
            "balls",
            "rcon",
            "wickets",
            "maidens",
            "econ",
            "bw-av",
            "bw-sr",
            "nb",
            "wd",
            "three-w",
            "four-w",
            "five-w",
            "best",
            "fours",
            "sixes",
            "dot %",
            "bnd %",
        ]
        st.dataframe(
            round_df(m_bow[col_view_bow]),
            width="stretch",
            hide_index=True,
        )


# Opponent analysis page.
def opponent_page() -> None:
    df_id, df_info = load_data()
    if df_id.empty:
        return
    winners_df, squad_df, player_teams, _ = process_info_metadata(df_id, df_info)

    u_players: List[str] = sorted(df_id["striker"].dropna().unique())
    u_teams: List[str] = sorted(list(set(team_abbreviations.values())))
    sel_teams: List[str] = st.sidebar.multiselect(
        "team", options=u_teams, default=u_teams, placeholder=""
    )

    f_players = u_players
    if sel_teams and len(sel_teams) < len(u_teams):
        f_players =[
            p
            for p in u_players
            if any(t in sel_teams for t in player_teams.get(p, set()))
        ]

    sel_player: str | None = st.sidebar.selectbox(
        "player", options=f_players, index=None, placeholder=""
    )
    m_balls: int = st.sidebar.number_input("min_balls", 0, 200, 0, 6)
    if not sel_player:
        return

    player_mids_df = squad_df[squad_df["player"] == sel_player]
    if sel_teams and len(sel_teams) < len(u_teams):
        player_mids_df = player_mids_df[player_mids_df["team"].isin(sel_teams)]

    player_mids = player_mids_df["match_id"].unique()
    df_p_context = df_id[df_id["match_id"].isin(player_mids)].copy()
    df_p_context = df_p_context[df_p_context["innings"].isin([1, 2])].copy()

    st.info(f"bowlers against {sel_player}")
    space_20()
    if not df_p_context.empty:
        # Summary batting stats for how the selected player performed overall.
        all_bat_stats = get_batting_stats(df_p_context, winners_df, squad_df)
        agg_bat = all_bat_stats[all_bat_stats["player"] == sel_player]
        st.dataframe(
            round_df(
                agg_bat[[
                        "player",
                        "inn",
                        "bf",
                        "runs",
                        "ba-av",
                        "ba-sr",
                        "fours",
                        "sixes",
                        "outs",
                        "dot %",
                        "bnd %",
                    ]
                ]
            ),
            width="stretch",
            hide_index=True,
        )
        space_20()

        # Breakdown against specific bowlers.
        df_bat = df_p_context[df_p_context["striker"] == sel_player].copy()
        df_bat["is_out"] = (df_bat["player_dismissed"] == sel_player).astype(int)
        brk_bat = (
            df_bat.groupby("bowler")
            .agg(
                inn=("match_id", "nunique"),
                bf=("is_bf", "sum"),
                runs=("runs_off_bat", "sum"),
                fours=("is_4", "sum"),
                sixes=("is_6", "sum"),
                outs=("is_out", "sum"),
                dots=("is_dot_bat", "sum"),
            )
            .reset_index()
            .rename(columns={"bowler": "bowlers"})
        )

        brk_bat["ba-sr"] = np.where(
            brk_bat["bf"] > 0, (brk_bat["runs"] / brk_bat["bf"] * 100), 0
        )
        brk_bat["bw-av"] = np.where(
            brk_bat["outs"] > 0, brk_bat["runs"] / brk_bat["outs"], brk_bat["runs"]
        )
        brk_bat["bw-sr"] = np.where(
            brk_bat["outs"] > 0, brk_bat["bf"] / brk_bat["outs"], brk_bat["bf"]
        )
        brk_bat["dot %"] = np.where(
            brk_bat["bf"] > 0, (brk_bat["dots"] / brk_bat["bf"] * 100), 0
        )
        brk_bat["bnd %"] = np.where(
            brk_bat["runs"] > 0,
            (((brk_bat["fours"] * 4) + (brk_bat["sixes"] * 6)) / brk_bat["runs"] * 100),
            0,
        )

        brk_bat = brk_bat[brk_bat["bf"] >= m_balls]
        st.dataframe(
            round_df(
                brk_bat[[
                        "bowlers",
                        "inn",
                        "bf",
                        "runs",
                        "bw-av",
                        "bw-sr",
                        "ba-sr",
                        "fours",
                        "sixes",
                        "outs",
                        "dot %",
                        "bnd %",
                    ]
                ]
            ).sort_values("runs", ascending=False),
            width="stretch",
            hide_index=True,
        )

    space_20()
    st.info(f"batters against {sel_player}")
    space_20()
    if not df_p_context.empty:
        # Summary bowling stats for how the selected player performed overall.
        all_bow_stats = get_bowling_stats(df_p_context, squad_df)

        # Ensure aggbow is an explicit copy before assignment.
        agg_bow = all_bow_stats[all_bow_stats["player"] == sel_player].copy()

        agg_bow["con"] = (agg_bow["fours"] * 4) + (agg_bow["sixes"] * 6)
        agg_bow["outs"] = agg_bow["wickets"]

        st.dataframe(
            round_df(
                agg_bow[[
                        "player",
                        "inn",
                        "overs",
                        "balls",
                        "rcon",
                        "wickets",
                        "bw-av",
                        "bw-sr",
                        "con",
                        "fours",
                        "sixes",
                        "outs",
                        "dot %",
                        "bnd %",
                    ]
                ]
            ),
            width="stretch",
            hide_index=True,
        )
        space_20()

        # Breakdown against specific batters.
        df_bow = df_p_context[df_p_context["bowler"] == sel_player].copy()
        df_bow["v_wkt"] = (
            (df_bow["wicket_type"].notna()) & (df_bow["wicket_type"] != "run out")
        ).astype(int)
        df_bow["t_runs"] = (
            df_bow["runs_off_bat"]
            + df_bow["wides"].fillna(0)
            + df_bow["noballs"].fillna(0)
        )
        brk_bow = (
            df_bow.groupby("striker")
            .agg(
                inn=("match_id", "nunique"),
                bf=("is_bf", "sum"),
                legal=("is_legal_ball", "sum"),
                runs=("runs_off_bat", "sum"),
                truns=("t_runs", "sum"),
                fours=("is_4", "sum"),
                sixes=("is_6", "sum"),
                outs=("v_wkt", "sum"),
                dots=("is_dot_bow", "sum"),
            )
            .reset_index()
            .rename(columns={"striker": "batter"})
        )

        brk_bow["ba-av"] = np.where(
            brk_bow["outs"] > 0, brk_bow["runs"] / brk_bow["outs"], brk_bow["runs"]
        )
        brk_bow["ba-sr"] = np.where(
            brk_bow["bf"] > 0, (brk_bow["runs"] / brk_bow["bf"] * 100), 0
        )
        brk_bow["bw-sr"] = np.where(
            brk_bow["outs"] > 0, brk_bow["legal"] / brk_bow["outs"], brk_bow["legal"]
        )
        brk_bow["econ"] = np.where(
            brk_bow["legal"] > 0, (brk_bow["truns"] / (brk_bow["legal"] / 6)), 0
        )
        brk_bow["dot %"] = np.where(
            brk_bow["legal"] > 0, (brk_bow["dots"] / brk_bow["legal"] * 100), 0
        )
        brk_bow["bnd %"] = np.where(
            brk_bow["runs"] > 0,
            (((brk_bow["fours"] * 4) + (brk_bow["sixes"] * 6)) / brk_bow["runs"] * 100),
            0,
        )

        brk_bow = brk_bow[brk_bow["bf"] >= m_balls]
        st.dataframe(
            round_df(
                brk_bow[[
                        "batter",
                        "inn",
                        "bf",
                        "runs",
                        "ba-av",
                        "ba-sr",
                        "bw-sr",
                        "econ",
                        "fours",
                        "sixes",
                        "outs",
                        "dot %",
                        "bnd %",
                    ]
                ]
            ).sort_values("runs", ascending=False),
            width="stretch",
            hide_index=True,
        )


# Head-to-head duel page.
def duel_page() -> None:
    df_id, df_info = load_data()
    if df_id.empty:
        return

    u_players: List[str] = sorted(df_id["striker"].dropna().unique())
    sel_bat: str | None = st.sidebar.selectbox(
        "batter", options=u_players, index=None, placeholder=""
    )
    sel_bow: str | None = st.sidebar.selectbox(
        "bowler", options=u_players, index=None, placeholder=""
    )
    if not sel_bat or not sel_bow:
        return

    # Filter data and create explicit copy.
    df_h = df_id[(df_id["striker"] == sel_bat) & (df_id["bowler"] == sel_bow)].copy()
    st.info(f"{sel_bat} against {sel_bow}")
    space_20()

    def get_duel_agg(data: pd.DataFrame) -> pd.DataFrame:
        # Aggregates duel stats for a given DataFrame slice.
        if data.empty:
            return pd.DataFrame()

        # Calculate total runs conceded including extras for economy calculation.
        total_runs_conceded = (
            data["runs_off_bat"].sum()
            + data["wides"].fillna(0).sum()
            + data["noballs"].fillna(0).sum()
        )

        agg_res = {
            "inn": [data["match_id"].nunique()],
            "bf": [data["is_bf"].sum()],
            "runs": [data["runs_off_bat"].sum()],
            "outs": [(data["player_dismissed"] == sel_bat).sum()],
            "fours": [data["is_4"].sum()],
            "sixes": [data["is_6"].sum()],
            "dots": [data["is_dot_bow"].sum()],
            "wd": [data["wides"].fillna(0).sum()],
            "nb": [data["noballs"].fillna(0).sum()],
            "legal": [data["is_legal_ball"].sum()],
        }
        res = pd.DataFrame(agg_res)
        res["ba-av"] = np.where(res["outs"] > 0, res["runs"] / res["outs"], res["runs"])
        res["ba-sr"] = np.where(res["bf"] > 0, res["runs"] / res["bf"] * 100, 0)

        # Calculate economy using total runs conceded.
        res["econ"] = np.where(
            res["legal"] > 0,
            total_runs_conceded / (res["legal"] / 6),
            0,
        )
        return res[[
                "inn",
                "bf",
                "runs",
                "outs",
                "ba-av",
                "ba-sr",
                "econ",
                "fours",
                "sixes",
                "dots",
                "wd",
                "nb",
            ]
        ]

    all_row = get_duel_agg(df_h)
    if all_row.empty:
        st.info("no encounters between these players")
        return

    all_row.insert(0, "year", "All")
    breakdown = [all_row]
    for yr in sorted(df_h["season"].dropna().unique(), reverse=True):
        yr_row = get_duel_agg(df_h[df_h["season"] == yr])
        if not yr_row.empty:
            yr_row.insert(0, "year", yr)
            breakdown.append(yr_row)

    st.dataframe(
        round_df(pd.concat(breakdown, ignore_index=True)),
        width="stretch",
        hide_index=True,
    )


# Venue stats page.
def venue_page() -> None:
    df_id, df_info = load_data()
    if df_id.empty:
        return
    # Process metadata for winners and match info.
    _, _, _, match_meta = process_info_metadata(df_id, df_info)
    st.info("venue records")
    space_20()

    # Aggregate scores by match and innings.
    m_scores = (
        df_id.groupby(["match_id", "innings"])
        .agg(
            runs=("runs_off_bat", "sum"),
            extras=("extras", "sum"),
            l_balls=("is_legal_ball", "sum"),
            wickets=("wicket_type", lambda x: x.notna().sum()),
            batting_team=("batting_team", "first"),
            venue=("venue", "first"),
        )
        .reset_index()
    )

    m_scores["total"] = m_scores["runs"] + m_scores["extras"]
    m_scores["overs_int"] = (m_scores["l_balls"] // 6).astype(int)
    m_scores["ov"] = m_scores["l_balls"].apply(lambda x: f"{x // 6}.{x % 6}")
    full_m = m_scores.merge(match_meta, on="match_id", suffixes=("", "_m"))

    # Define helper for venue aggregation.
    def get_v_agg(df: pd.DataFrame) -> pd.DataFrame:
        # Calculates aggregated metrics per venue.
        res =[]
        # Get team information for innings 1 and 2 per match.
        inn1_teams = m_scores[m_scores["innings"] == 1][["match_id", "batting_team"]
        ].rename(columns={"batting_team": "team1"})
        inn2_teams = m_scores[m_scores["innings"] == 2][["match_id", "batting_team"]
        ].rename(columns={"batting_team": "team2"})

        for v_name, g in df.groupby("venue"):
            m_list = g["match_id"].unique()
            # Join venue match list with winner and team-per-innings data.
            m_m = match_meta[match_meta["match_id"].isin(m_list)].copy()
            m_m = m_m.merge(inn1_teams, on="match_id", how="left").merge(
                inn2_teams, on="match_id", how="left"
            )

            # No-result matches where winner is missing.
            nr = m_m["winner"].isna().sum()

            # Column wtw indicates toss winner won the match.
            wtw = (m_m["toss_winner"] == m_m["winner"]).sum()

            # Column ltw indicates toss winner did not win, but a winner exists.
            ltw = ((m_m["toss_winner"] != m_m["winner"]) & m_m["winner"].notna()).sum()

            # Column wb1 indicates winner matches the team that batted in innings 1.
            bat1_w = (m_m["winner"] == m_m["team1"]).sum()

            # Column wb2 indicates winner matches the team that batted in innings 2.
            bat2_w = (m_m["winner"] == m_m["team2"]).sum()

            # Averages: mean total per innings.
            av1 = g[g["innings"] == 1]["total"].mean()
            av2 = g[g["innings"] == 2]["total"].mean()

            # Metrics avrpw and avrpo represent runs per wicket and runs per over.
            v_r, v_w, v_b = g["total"].sum(), g["wickets"].sum(), g["l_balls"].sum()
            av_rpw = v_r / v_w if v_w > 0 else 0
            av_rpo = (v_r / v_b) * 6 if v_b > 0 else 0

            # High and low scores looking at completed or full innings.
            comp_g = g[(g["wickets"] == 10) | (g["l_balls"] >= 120)]
            if comp_g.empty:
                comp_g = g

            # Handle cases where index is potentially problematic and use a copy when indexing by boolean mask.
            if not comp_g.empty:
                h = comp_g.loc[comp_g["total"].idxmax()]
                l = comp_g.loc[comp_g["total"].idxmin()]

                h_s = f"{h['batting_team']} {format_dash_date(h['date'])} {int(h['total'])}_{int(h['wickets'])}_{int(h['overs_int'])}"
                l_s = f"{l['batting_team']} {format_dash_date(l['date'])} {int(l['total'])}_{int(l['wickets'])}_{int(l['overs_int'])}"
            else:
                h_s = "n/a"
                l_s = "n/a"

            res.append(
                {
                    "venue": v_name,
                    "matches": len(m_list),
                    "wb1": bat1_w,
                    "wb2": bat2_w,
                    "nr": nr,
                    "wtw": wtw,
                    "ltw": ltw,
                    "av1": av1,
                    "av2": av2,
                    "av-rpw": av_rpw,
                    "av-rpo": av_rpo,
                    "high": h_s,
                    "low": l_s,
                }
            )
        return pd.DataFrame(res)

    v_agg_df = get_v_agg(full_m)
    st.dataframe(round_df(v_agg_df), width="stretch", hide_index=True)
    space_20()

    sel_v: str | None = st.sidebar.selectbox(
        "select_venue",
        options=sorted(v_agg_df["venue"].unique()),
        index=None,
        placeholder="",
    )
    if sel_v:
        st.info(f"matches played at {sel_v}")
        space_20()
        v_m = full_m[full_m["venue"] == sel_v].copy()
        match_teams = df_id.drop_duplicates("match_id")[["match_id", "batting_team", "bowling_team"]
        ]
        t_map = {
            row["match_id"]: f"{row['batting_team']}_{row['bowling_team']}"
            for _, row in match_teams.iterrows()
        }

        summ =[]
        for mid in v_m["match_id"].unique():
            meta_row = match_meta[match_meta["match_id"] == mid].iloc[0]
            row_data = format_match_summary_row(mid, meta_row, m_scores, t_map)
            if row_data:
                summ.append(row_data)

        summ_df = pd.DataFrame(summ)
        if not summ_df.empty:
            summ_df["dt"] = pd.to_datetime(summ_df["date"])
            summ_df = summ_df.sort_values("dt", ascending=False)
            st.dataframe(
                summ_df.drop(columns=["dt"]),
                width="stretch",
                hide_index=True,
            )


# Match list and scorecard page.
def match_page() -> None:
    df_id, df_info = load_data()
    if df_id.empty:
        return
    _, squad_df, _, match_meta = process_info_metadata(df_id, df_info)

    all_years: List[Any] = sorted(
        pd.to_numeric(df_id["season"], errors="coerce").dropna().astype(int).unique(),
        reverse=True,
    )
    sel_years: List[Any] = st.sidebar.multiselect(
        "year", options=all_years, default=all_years, placeholder=""
    )

    if not sel_years or len(sel_years) == len(all_years):
        f_meta = match_meta.copy()
    else:
        # Filter matches by selected years.
        f_meta = match_meta[
            pd.to_numeric(match_meta["season"], errors="coerce")
            .fillna(0)
            .astype(int)
            .isin(sel_years)
        ].copy()

    f_meta["dt_obj"] = pd.to_datetime(f_meta["date"])
    f_meta = f_meta.sort_values("dt_obj", ascending=False)

    match_teams = df_id.drop_duplicates("match_id")[["match_id", "batting_team", "bowling_team"]
    ]
    t_map = {
        row["match_id"]: f"{row['batting_team']}_{row['bowling_team']}"
        for _, row in match_teams.iterrows()
    }

    f_meta["select_label"] = f_meta.apply(
        lambda x: f"{format_dash_date(x['date'])} {t_map.get(x['match_id'], '')}",
        axis=1,
    )
    sel_match_label: str | None = st.sidebar.selectbox(
        "select_match",
        options=f_meta["select_label"].unique(),
        index=None,
        placeholder="",
    )

    st.info("summary of every match")
    space_20()
    m_scores = (
        df_id.groupby(["match_id", "innings"])
        .agg(
            runs=("runs_off_bat", "sum"),
            extras=("extras", "sum"),
            l_balls=("is_legal_ball", "sum"),
            wickets=("wicket_type", lambda x: x.notna().sum()),
            batting_team=("batting_team", "first"),
        )
        .reset_index()
    )
    m_scores["total"] = m_scores["runs"] + m_scores["extras"]
    m_scores["ov"] = m_scores["l_balls"].apply(lambda x: f"{x // 6}.{x % 6}")

    full_m_list = []
    for mid in f_meta["match_id"]:
        meta_row = f_meta[f_meta["match_id"] == mid].iloc[0]
        row_data = format_match_summary_row(mid, meta_row, m_scores, t_map)
        if row_data:
            full_m_list.append(row_data)

    st.dataframe(pd.DataFrame(full_m_list), width="stretch", hide_index=True)

    if sel_match_label:
        sel_mid = f_meta[f_meta["select_label"] == sel_match_label]["match_id"].iloc[0]
        match_data = df_id[df_id["match_id"] == sel_mid].copy()
        meta_row = f_meta[f_meta["match_id"] == sel_mid].iloc[0]

        t1_name, t2_name = t_map[sel_mid].split("_")
        tab1, tab2 = st.tabs([abbrev_to_full.get(t1_name, t1_name), abbrev_to_full.get(t2_name, t2_name)]
        )

        for tab, t_name, inn_no in zip([tab1, tab2],[t1_name, t2_name], [1, 2]):
            with tab:
                space_20()
                inn_df = match_data[match_data["innings"] == inn_no].copy()

                if inn_df.empty:
                    st.info(f"innings {inn_no} not recorded or played.")
                    continue

                bat_pos = (
                    inn_df.groupby("striker")["ball"].min().sort_values().reset_index()
                )
                bat_pos["pos"] = range(len(bat_pos))

                bat_df = (
                    inn_df.groupby("striker")
                    .agg(
                        runs=("runs_off_bat", "sum"),
                        bf=("is_bf", "sum"),
                        fours=("is_4", "sum"),
                        sixes=("is_6", "sum"),
                    )
                    .reset_index()
                    .rename(
                        columns={
                            "striker": "batter",
                            "bf": "balls faced",
                            "fours": "4s",
                            "sixes": "6s",
                        }
                    )
                )

                outs = inn_df[inn_df["player_dismissed"].notna()][
                    ["player_dismissed", "wicket_type", "bowler"]
                ]
                outs["out by"] = outs.apply(
                    lambda x: f"{x['wicket_type']} b {x['bowler']}", axis=1
                )

                bat_df = bat_df.merge(
                    outs[["player_dismissed", "out by"]].copy(),
                    left_on="batter",
                    right_on="player_dismissed",
                    how="left",
                ).fillna({"out by": "not out"})
                bat_df["ba-sr"] = np.where(
                    bat_df["balls faced"] > 0,
                    bat_df["runs"] / bat_df["balls faced"] * 100,
                    0,
                )
                bat_df = bat_df.merge(
                    bat_pos[["striker", "pos"]], left_on="batter", right_on="striker"
                ).sort_values("pos")
                st.dataframe(
                    round_df(
                        bat_df[[
                                "batter",
                                "out by",
                                "runs",
                                "balls faced",
                                "4s",
                                "6s",
                                "ba-sr",
                            ]
                        ]
                    ),
                    width="stretch",
                    hide_index=True,
                )

                space_20()
                bow_df = (
                    inn_df.groupby("bowler")
                    .agg(
                        balls=("is_legal_ball", "sum"),
                        rcon=("runs_off_bat", "sum"),
                        wickets=(
                            "wicket_type",
                            lambda x: (
                                (x.notna()) & (~x.isin(["run out", "retired hurt"]))
                            ).sum(),
                        ),
                    )
                    .reset_index()
                )
                bow_df["overs"] = bow_df["balls"].apply(lambda x: f"{x // 6}.{x % 6}")
                bow_df["econ"] = np.where(
                    bow_df["balls"] > 0, (bow_df["rcon"] / (bow_df["balls"] / 6)), 0
                )
                st.dataframe(
                    round_df(bow_df[["bowler", "overs", "rcon", "wickets", "econ"]]),
                    width="stretch",
                    hide_index=True,
                )

                space_20()
                score_row = m_scores[
                    (m_scores["match_id"] == sel_mid) & (m_scores["innings"] == inn_no)
                ]

                # Handle result display logic within the scorecard context.
                if not score_row.empty:
                    i_s = score_row.iloc[0]
                    squad = squad_df[
                        (squad_df["match_id"] == sel_mid) & (squad_df["team"] == t_name)
                    ]["player"].tolist()

                    res_str = "no-result"
                    if pd.notna(meta_row["winner"]):
                        t1_chk, t2_chk = t1_name, t2_name
                        loser = t2_chk if meta_row["winner"] == t1_chk else t1_chk
                        m_r, m_w = meta_row["winner_runs"], meta_row["winner_wickets"]
                        if pd.notna(m_r) and m_r > 0:
                            m_str = f"{int(m_r)}r"
                        elif pd.notna(m_w) and m_w > 0:
                            m_str = f"{int(m_w)}w"
                        else:
                            m_str = "0r"
                        res_str = f"✓{meta_row['winner']}_{loser}_{m_str}"
                    else:
                        # Check for super over.
                        s3 = m_scores[
                            (m_scores["match_id"] == sel_mid)
                            & (m_scores["innings"] == 3)
                        ]
                        if not s3.empty:
                            s4 = m_scores[
                                (m_scores["match_id"] == sel_mid)
                                & (m_scores["innings"] == 4)
                            ]
                            if not s4.empty:
                                so_winner = (
                                    s3.iloc[0]["batting_team"]
                                    if s3.iloc[0]["total"] > s4.iloc[0]["total"]
                                    else s4.iloc[0]["batting_team"]
                                )
                                res_str = f"✓{so_winner}_super-over"

                    st.dataframe(
                        pd.DataFrame([
                                {
                                    "total": f"{int(i_s['total'])}_{int(i_s['wickets'])}_{i_s['ov']}",
                                    "extras": int(i_s["extras"]),
                                    "wd": int(inn_df["wides"].fillna(0).sum()),
                                    "nb": int(inn_df["noballs"].fillna(0).sum()),
                                    "not batted": ", ".join([
                                            p
                                            for p in squad
                                            if p not in bat_df["batter"].tolist()
                                        ]
                                    ),
                                    "venue": meta_row["venue"],
                                    "result": res_str,
                                }
                            ]
                        ),
                        width="stretch",
                        hide_index=True,
                    )


# Super over page.
def decider_page() -> None:
    df_id, df_info = load_data()
    if df_id.empty:
        return
    _, _, _, match_meta = process_info_metadata(df_id, df_info)

    super_mids = df_id[df_id["innings"] > 2]["match_id"].unique()
    f_meta = match_meta[match_meta["match_id"].isin(super_mids)].copy()
    f_meta["dt"] = pd.to_datetime(f_meta["date"])
    f_meta = f_meta.sort_values("dt", ascending=False)

    match_teams = df_id.drop_duplicates("match_id")[["match_id", "batting_team", "bowling_team"]
    ]
    t_map = {
        row["match_id"]: f"{row['batting_team']}_{row['bowling_team']}"
        for _, row in match_teams.iterrows()
    }

    st.info("summary of every drawn match")
    space_20()
    m_scores = (
        df_id.groupby(["match_id", "innings"])
        .agg(
            runs=("runs_off_bat", "sum"),
            extras=("extras", "sum"),
            l_balls=("is_legal_ball", "sum"),
            wickets=("wicket_type", lambda x: x.notna().sum()),
            batting_team=("batting_team", "first"),
        )
        .reset_index()
    )
    m_scores["total"] = m_scores["runs"] + m_scores["extras"]
    m_scores["ov"] = m_scores["l_balls"].apply(lambda x: f"{x // 6}.{x % 6}")

    full_drawn_list = []
    for mid in f_meta["match_id"]:
        g = m_scores[m_scores["match_id"] == mid]
        meta = f_meta[f_meta["match_id"] == mid].iloc[0]

        def get_score(inn: int) -> str:
            r = g[g["innings"] == inn]
            return (
                f"{int(r.iloc[0]['total'])}_{int(r.iloc[0]['wickets'])}_{r.iloc[0]['ov']} {r.iloc[0]['batting_team']}"
                if not r.empty
                else "N/A"
            )

        s3, s4 = g[g["innings"] == 3], g[g["innings"] == 4]
        res_str = "no-result"
        if not s3.empty and not s4.empty:
            win_val = (
                s3.iloc[0]["batting_team"]
                if s3.iloc[0]["total"] > s4.iloc[0]["total"]
                else s4.iloc[0]["batting_team"]
            )
            res_str = f"✓{win_val}_super-over"

        full_drawn_list.append(
            {
                "date": format_dash_date(meta["date"]),
                "match": t_map.get(mid, ""),
                "1inningscore": get_score(1),
                "2inningscore": get_score(2),
                "3inningscore": get_score(3),
                "4inningscore": get_score(4),
                "result": res_str,
            }
        )
    st.dataframe(
        pd.DataFrame(full_drawn_list),
        width="stretch",
        hide_index=True,
    )
    space_20()

    f_meta["select_label"] = f_meta.apply(
        lambda x: f"{format_dash_date(x['date'])} {t_map.get(x['match_id'], '')}",
        axis=1,
    )
    sel_drawn: str | None = st.sidebar.selectbox(
        "drawn_match",
        options=f_meta["select_label"].unique(),
        index=None,
        placeholder="",
    )

    if sel_drawn:
        sel_mid = f_meta[f_meta["select_label"] == sel_drawn]["match_id"].iloc[0]
        match_data = df_id[df_id["match_id"] == sel_mid].copy()
        meta_row = f_meta[f_meta["match_id"] == sel_mid].iloc[0]

        bat_3 = m_scores[(m_scores["match_id"] == sel_mid) & (m_scores["innings"] == 3)]
        bat_4 = m_scores[(m_scores["match_id"] == sel_mid) & (m_scores["innings"] == 4)]

        if not bat_3.empty and not bat_4.empty:
            t3, t4 = bat_3.iloc[0]["batting_team"], bat_4.iloc[0]["batting_team"]
            tabs = st.tabs([abbrev_to_full.get(t3, t3), abbrev_to_full.get(t4, t4)])

            for tab, t_name, in_no in zip(tabs, [t3, t4], [3, 4]):
                with tab:
                    space_20()
                    inn_df = match_data[match_data["innings"] == in_no].copy()
                    if inn_df.empty:
                        continue

                    bat_df = (
                        inn_df.groupby("striker")
                        .agg(
                            runs=("runs_off_bat", "sum"),
                            bf=("is_bf", "sum"),
                            fours=("is_4", "sum"),
                            sixes=("is_6", "sum"),
                        )
                        .reset_index()
                        .rename(
                            columns={
                                "striker": "batter",
                                "bf": "balls faced",
                                "fours": "4s",
                                "sixes": "6s",
                            }
                        )
                    )

                    outs = inn_df[inn_df["player_dismissed"].notna()][
                        ["player_dismissed", "wicket_type", "bowler"]
                    ]
                    outs["out by"] = outs.apply(
                        lambda x: f"{x['wicket_type']} b {x['bowler']}", axis=1
                    )
                    bat_df = bat_df.merge(
                        outs[["player_dismissed", "out by"]].copy(),
                        left_on="batter",
                        right_on="player_dismissed",
                        how="left",
                    ).fillna({"out by": "not out"})
                    bat_df["ba-sr"] = np.where(
                        bat_df["balls faced"] > 0,
                        bat_df["runs"] / bat_df["balls faced"] * 100,
                        0,
                    )
                    st.dataframe(
                        round_df(
                            bat_df[[
                                    "batter",
                                    "out by",
                                    "runs",
                                    "balls faced",
                                    "4s",
                                    "6s",
                                    "ba-sr",
                                ]
                            ]
                        ),
                        width="stretch",
                        hide_index=True,
                    )

                    space_20()
                    bow_df = (
                        inn_df.groupby("bowler")
                        .agg(
                            balls=("is_legal_ball", "sum"),
                            rcon=("runs_off_bat", "sum"),
                            wickets=(
                                "wicket_type",
                                lambda x: (
                                    (x.notna()) & (~x.isin(["run out", "retired hurt"]))
                                ).sum(),
                            ),
                        )
                        .reset_index()
                    )
                    bow_df["overs"] = bow_df["balls"].apply(
                        lambda x: f"{x // 6}.{x % 6}"
                    )
                    bow_df["econ"] = np.where(
                        bow_df["balls"] > 0, (bow_df["rcon"] / (bow_df["balls"] / 6)), 0
                    )
                    st.dataframe(
                        round_df(
                            bow_df[["bowler", "overs", "rcon", "wickets", "econ"]]
                        ),
                        width="stretch",
                        hide_index=True,
                    )

                    space_20()
                    i_s = m_scores[
                        (m_scores["match_id"] == sel_mid)
                        & (m_scores["innings"] == in_no)
                    ].iloc[0]
                    s3_s, s4_s = (
                        m_scores[
                            (m_scores["match_id"] == sel_mid)
                            & (m_scores["innings"] == 3)
                        ],
                        m_scores[
                            (m_scores["match_id"] == sel_mid)
                            & (m_scores["innings"] == 4)
                        ],
                    )
                    win_v = (
                        s3_s.iloc[0]["batting_team"]
                        if s3_s.iloc[0]["total"] > s4_s.iloc[0]["total"]
                        else s4_s.iloc[0]["batting_team"]
                    )

                    st.dataframe(
                        pd.DataFrame(
                            [
                                {
                                    "total": f"{int(i_s['total'])}_{int(i_s['wickets'])}_{i_s['ov']}",
                                    "extras": int(i_s["extras"]),
                                    "wd": int(inn_df["wides"].fillna(0).sum()),
                                    "nb": int(inn_df["noballs"].fillna(0).sum()),
                                    "venue": meta_row["venue"],
                                    "result": f"✓{win_v}_super-over",
                                }
                            ]
                        ),
                        width="stretch",
                        hide_index=True,
                    )


# Navigation router.
pg = st.navigation([
        st.Page(profile_page, title="profile", icon=":material/feature_search:"),
        st.Page(in_year_page, title="in_year", icon=":material/calendar_today:"),
        st.Page(opponent_page, title="opponent", icon=":material/menu:"),
        st.Page(match_page, title="match", icon=":material/event:"),
        st.Page(in_match_page, title="in_match", icon=":material/square:"),
        st.Page(venue_page, title="venue", icon=":material/foundation:"),
        st.Page(in_venue_page, title="in_venue", icon=":material/door_front:"),
        st.Page(duel_page, title="duel", icon=":material/compare_arrows:"),
        st.Page(decider_page, title="decider", icon=":material/close:"),
    ]
)
pg.run()
