import streamlit as st
import pandas as pd
import numpy as np
from scipy import stats
import datetime

# ─────────────────────────────────────────
# 페이지 설정
# ─────────────────────────────────────────
st.set_page_config(
    page_title="봄·가을은 짧아지고 있는가?",
    page_icon="🍂",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────
# 데이터 로드 & 전처리
# ─────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("ta_20260601093156.csv")
    df["날짜"] = df["날짜"].str.strip()
    df["날짜"] = pd.to_datetime(df["날짜"])
    df["연도"] = df["날짜"].dt.year
    df["월"] = df["날짜"].dt.month
    df["일"] = df["날짜"].dt.day
    df["DOY"] = df["날짜"].dt.dayofyear
    df["평균기온(℃)"] = pd.to_numeric(df["평균기온(℃)"], errors="coerce")
    df["최저기온(℃)"] = pd.to_numeric(df["최저기온(℃)"], errors="coerce")
    df["최고기온(℃)"] = pd.to_numeric(df["최고기온(℃)"], errors="coerce")
    return df


@st.cache_data
def compute_season_stats(df):
    """연속 5일 기준으로 계절 시작일·길이 계산"""
    results = []
    for year, group in df.groupby("연도"):
        group = group.sort_values("날짜").reset_index(drop=True)
        temps = group["평균기온(℃)"].values
        doys = group["DOY"].values
        months = group["월"].values

        if group["평균기온(℃)"].isna().sum() > 30:
            continue

        def find_first_streak(condition_fn, month_start, month_end, streak=5):
            for i in range(len(group)):
                if months[i] < month_start or months[i] > month_end:
                    continue
                if pd.isna(temps[i]):
                    continue
                if condition_fn(temps[i]):
                    window = [t for t in temps[i : i + streak] if not np.isnan(t)]
                    if len(window) == streak and all(condition_fn(t) for t in window):
                        return doys[i]
            return None

        spring_start = find_first_streak(lambda t: t >= 5, 2, 6)
        summer_start = find_first_streak(lambda t: t >= 20, 4, 8)
        autumn_start = find_first_streak(lambda t: t < 20, 7, 11)
        winter_start = find_first_streak(lambda t: t < 5, 9, 12)

        spring_len = (summer_start - spring_start) if (spring_start and summer_start) else None
        autumn_len = (winter_start - autumn_start) if (autumn_start and winter_start) else None

        results.append(
            {
                "연도": year,
                "봄시작일(DOY)": spring_start,
                "여름시작일(DOY)": summer_start,
                "가을시작일(DOY)": autumn_start,
                "겨울시작일(DOY)": winter_start,
                "봄길이(일)": spring_len,
                "가을길이(일)": autumn_len,
            }
        )
    return pd.DataFrame(results)


@st.cache_data
def compute_monthly_temp(df):
    return df.groupby(["연도", "월"])["평균기온(℃)"].mean().reset_index()


@st.cache_data
def compute_annual_temp(df):
    return df.groupby("연도")["평균기온(℃)"].mean().reset_index()


# ─────────────────────────────────────────
# 헬퍼: 선형 회귀 요약
# ─────────────────────────────────────────
def linreg_summary(x, y):
    mask = ~np.isnan(y)
    xv, yv = x[mask], y[mask]
    slope, intercept, r, p, se = stats.linregress(xv, yv)
    return slope, intercept, r, p, se, xv, yv


def p_label(p):
    if p < 0.001:
        return "p < 0.001 ***"
    elif p < 0.01:
        return f"p = {p:.4f} **"
    elif p < 0.05:
        return f"p = {p:.4f} *"
    else:
        return f"p = {p:.4f}"


# ─────────────────────────────────────────
# 로드
# ─────────────────────────────────────────
df = load_data()
season = compute_season_stats(df)
season_f = season[season["연도"] >= 1910].copy()
monthly = compute_monthly_temp(df)
annual = compute_annual_temp(df)

# ─────────────────────────────────────────
# 사이드바
# ─────────────────────────────────────────
with st.sidebar:
    st.title("🔬 분석 설정")
    year_range = st.slider(
        "분석 연도 범위",
        int(season_f["연도"].min()),
        int(season_f["연도"].max()),
        (1950, int(season_f["연도"].max())),
    )
    rolling_window = st.slider("이동 평균 창 (년)", 5, 30, 10, step=5)
    st.markdown("---")
    st.markdown(
        """
    **계절 정의 기준**
    - 🌸 봄 시작: 일평균 **≥ 5℃** 5일 연속
    - ☀️ 여름 시작: 일평균 **≥ 20℃** 5일 연속
    - 🍂 가을 시작: 일평균 **< 20℃** 5일 연속
    - ❄️ 겨울 시작: 일평균 **< 5℃** 5일 연속

    봄 길이 = 여름시작일 − 봄시작일  
    가을 길이 = 겨울시작일 − 가을시작일
    """
    )
    st.markdown("---")
    st.caption("📍 서울 기상관측소 (지점 108)")
    st.caption(f"📅 데이터: 1907 ~ 2026")
    st.caption(f"📊 총 {len(df):,}개 일별 관측값")

# ─────────────────────────────────────────
# 타이틀
# ─────────────────────────────────────────
st.title("🌸🍂 봄·가을은 정말 짧아지고 있는가?")
st.markdown(
    f"**서울 기상관측 {df['연도'].min()}~{df['연도'].max()} | 기온 연속성 기반 계절 경계 분석**"
)
st.markdown("---")

# ─────────────────────────────────────────
# 섹션 0 – 핵심 요약 지표
# ─────────────────────────────────────────
sf = season_f[(season_f["연도"] >= year_range[0]) & (season_f["연도"] <= year_range[1])]

sp_slope, sp_ic, sp_r, sp_p, _, sp_x, sp_y = linreg_summary(
    sf["연도"].values, sf["봄길이(일)"].values.astype(float)
)
au_slope, au_ic, au_r, au_p, _, au_x, au_y = linreg_summary(
    sf["연도"].values, sf["가을길이(일)"].values.astype(float)
)
ss_slope, ss_ic, ss_r, ss_p, _, ss_x, ss_y = linreg_summary(
    sf["연도"].values, sf["봄시작일(DOY)"].values.astype(float)
)
as_slope, as_ic, as_r, as_p, _, as_x, as_y = linreg_summary(
    sf["연도"].values, sf["가을시작일(DOY)"].values.astype(float)
)

total_years = year_range[1] - year_range[0]
sp_change = sp_slope * total_years
au_change = au_slope * total_years

col1, col2, col3, col4 = st.columns(4)
col1.metric(
    "봄 길이 변화 추세",
    f"{sp_slope:.2f}일/년",
    delta=f"{sp_change:.1f}일 ({year_range[0]}→{year_range[1]})",
    delta_color="inverse",
)
col2.metric(
    "가을 길이 변화 추세",
    f"{au_slope:.2f}일/년",
    delta=f"{au_change:.1f}일 ({year_range[0]}→{year_range[1]})",
    delta_color="inverse",
)
col3.metric(
    "봄 시작일 추세",
    f"{ss_slope:.2f}일/년",
    delta="빨라지는 중" if ss_slope < 0 else "늦어지는 중",
    delta_color="normal" if ss_slope < 0 else "inverse",
)
col4.metric(
    "가을 시작일 추세",
    f"{as_slope:.2f}일/년",
    delta="빨라지는 중" if as_slope < 0 else "늦어지는 중",
    delta_color="normal" if as_slope < 0 else "inverse",
)

st.markdown("---")

# ─────────────────────────────────────────
# 섹션 1 – 계절 길이 장기 추세
# ─────────────────────────────────────────
st.header("① 계절 길이 장기 추세")
st.markdown(
    "기온 연속성 기준으로 정의한 봄·가을의 길이를 연도별로 표시합니다."
)

tab1, tab2 = st.tabs(["🌸 봄 길이", "🍂 가을 길이"])

with tab1:
    sp_df = sf.dropna(subset=["봄길이(일)"]).copy()
    sp_df["이동평균"] = sp_df["봄길이(일)"].rolling(rolling_window, center=True).mean()
    sp_trend = sp_ic + sp_slope * sp_df["연도"]
    sp_chart = pd.DataFrame(
        {
            "봄 길이(일)": sp_df.set_index("연도")["봄길이(일)"],
            f"{rolling_window}년 이동평균": sp_df.set_index("연도")["이동평균"],
            "선형 추세": sp_trend.values,
        },
        index=sp_df["연도"],
    )
    st.line_chart(sp_chart, color=["#a8d8a8", "#2e8b57", "#cc0000"])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("기울기", f"{sp_slope:.3f}일/년")
    c2.metric("통계적 유의성", p_label(sp_p))
    c3.metric("결정계수 R²", f"{sp_r**2:.3f}")
    c4.metric(f"{total_years}년간 변화", f"{sp_change:.1f}일")

    early = sp_df[sp_df["연도"] <= sp_df["연도"].quantile(0.33)]["봄길이(일)"].mean()
    late = sp_df[sp_df["연도"] >= sp_df["연도"].quantile(0.67)]["봄길이(일)"].mean()
    st.info(
        f"📊 **초기 1/3 구간 평균 봄 길이: {early:.1f}일** vs "
        f"**최근 1/3 구간: {late:.1f}일** → {abs(early-late):.1f}일 {'감소' if late < early else '증가'}"
    )

with tab2:
    au_df = sf.dropna(subset=["가을길이(일)"]).copy()
    au_df["이동평균"] = au_df["가을길이(일)"].rolling(rolling_window, center=True).mean()
    au_trend = au_ic + au_slope * au_df["연도"]
    au_chart = pd.DataFrame(
        {
            "가을 길이(일)": au_df.set_index("연도")["가을길이(일)"],
            f"{rolling_window}년 이동평균": au_df.set_index("연도")["이동평균"],
            "선형 추세": au_trend.values,
        },
        index=au_df["연도"],
    )
    st.line_chart(au_chart, color=["#f4a460", "#b8590a", "#cc0000"])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("기울기", f"{au_slope:.3f}일/년")
    c2.metric("통계적 유의성", p_label(au_p))
    c3.metric("결정계수 R²", f"{au_r**2:.3f}")
    c4.metric(f"{total_years}년간 변화", f"{au_change:.1f}일")

    early2 = au_df[au_df["연도"] <= au_df["연도"].quantile(0.33)]["가을길이(일)"].mean()
    late2 = au_df[au_df["연도"] >= au_df["연도"].quantile(0.67)]["가을길이(일)"].mean()
    st.info(
        f"📊 **초기 1/3 구간 평균 가을 길이: {early2:.1f}일** vs "
        f"**최근 1/3 구간: {late2:.1f}일** → {abs(early2-late2):.1f}일 {'감소' if late2 < early2 else '증가'}"
    )

st.markdown("---")

# ─────────────────────────────────────────
# 섹션 2 – 계절 시작일 변화
# ─────────────────────────────────────────
st.header("② 계절 시작일(DOY) 변화")
st.markdown(
    "1년 중 몇 번째 날(DOY)에 각 계절이 시작되는지 분석합니다. "
    "봄 시작이 빨라지고 가을 시작이 빨라지면 여름이 길어지는 것입니다."
)

start_df = sf.dropna(subset=["봄시작일(DOY)", "여름시작일(DOY)", "가을시작일(DOY)", "겨울시작일(DOY)"]).copy()
start_chart = pd.DataFrame(
    {
        "🌸봄 시작": start_df.set_index("연도")["봄시작일(DOY)"],
        "☀️여름 시작": start_df.set_index("연도")["여름시작일(DOY)"],
        "🍂가을 시작": start_df.set_index("연도")["가을시작일(DOY)"],
        "❄️겨울 시작": start_df.set_index("연도")["겨울시작일(DOY)"],
    }
)
st.line_chart(start_chart, color=["#2e8b57", "#ff6600", "#b8590a", "#4169e1"])

col_a, col_b, col_c, col_d = st.columns(4)
for col, key, label, color_dir in [
    (col_a, "봄시작일(DOY)", "봄 시작일", True),
    (col_b, "여름시작일(DOY)", "여름 시작일", False),
    (col_c, "가을시작일(DOY)", "가을 시작일", True),
    (col_d, "겨울시작일(DOY)", "겨울 시작일", False),
]:
    _sl, _ic, _r, _p, _, _x, _y = linreg_summary(
        sf["연도"].values, sf[key].values.astype(float)
    )
    col.metric(
        label,
        f"{_sl:.2f}일/년",
        delta=p_label(_p),
        delta_color="off",
    )

st.markdown("---")

# ─────────────────────────────────────────
# 섹션 3 – 연간 평균기온 상승
# ─────────────────────────────────────────
st.header("③ 서울 연평균 기온 장기 변화")
st.markdown("계절 단축의 근본 원인인 기온 상승 추세를 확인합니다.")

ann_f = annual[(annual["연도"] >= year_range[0]) & (annual["연도"] <= year_range[1])].copy()
ann_f["이동평균"] = ann_f["평균기온(℃)"].rolling(rolling_window, center=True).mean()
at_slope, at_ic, at_r, at_p, _, at_x, at_y = linreg_summary(
    ann_f["연도"].values, ann_f["평균기온(℃)"].values
)
ann_f["선형 추세"] = at_ic + at_slope * ann_f["연도"]

ann_chart = pd.DataFrame(
    {
        "연평균기온(℃)": ann_f.set_index("연도")["평균기온(℃)"],
        f"{rolling_window}년 이동평균": ann_f.set_index("연도")["이동평균"],
        "선형 추세": ann_f.set_index("연도")["선형 추세"],
    }
)
st.line_chart(ann_chart, color=["#87ceeb", "#0000cd", "#ff0000"])

c1, c2, c3, c4 = st.columns(4)
c1.metric("기온 상승 기울기", f"{at_slope:.4f}℃/년")
c2.metric("통계적 유의성", p_label(at_p))
c3.metric("결정계수 R²", f"{at_r**2:.3f}")
c4.metric(f"{total_years}년간 기온 상승", f"+{at_slope * total_years:.2f}℃")

st.markdown("---")

# ─────────────────────────────────────────
# 섹션 4 – 월별 기온 변화 히트맵 대체: 월별 비교
# ─────────────────────────────────────────
st.header("④ 봄·가을 월별 기온 상승 비교")
st.markdown(
    "봄(3~5월)과 가을(9~11월)의 월별 평균기온이 20세기 초와 최근에 "
    "어떻게 달라졌는지 비교합니다."
)

period_a_start = st.number_input("과거 기준 시작 연도", 1910, 2000, 1910, step=10)
period_a_end = st.number_input("과거 기준 종료 연도", 1920, 2010, 1960, step=10)
period_b_start = st.number_input("최근 기준 시작 연도", 1950, 2020, 1990, step=10)
period_b_end = st.number_input("최근 기준 종료 연도", 1960, 2030, 2026, step=10)

months_interest = list(range(1, 13))
month_labels = ["1월", "2월", "3월", "4월", "5월", "6월", "7월", "8월", "9월", "10월", "11월", "12월"]

period_a = monthly[(monthly["연도"] >= period_a_start) & (monthly["연도"] <= period_a_end)]
period_b = monthly[(monthly["연도"] >= period_b_start) & (monthly["연도"] <= period_b_end)]

avg_a = period_a.groupby("월")["평균기온(℃)"].mean().reindex(months_interest)
avg_b = period_b.groupby("월")["평균기온(℃)"].mean().reindex(months_interest)

compare_df = pd.DataFrame(
    {
        f"과거 ({period_a_start}~{period_a_end})": avg_a.values,
        f"최근 ({period_b_start}~{period_b_end})": avg_b.values,
        "기온 변화(℃)": (avg_b - avg_a).values,
    },
    index=month_labels,
)

col_l, col_r = st.columns([2, 1])
with col_l:
    st.bar_chart(compare_df[[f"과거 ({period_a_start}~{period_a_end})", f"최근 ({period_b_start}~{period_b_end})"]])
with col_r:
    st.bar_chart(compare_df[["기온 변화(℃)"]])

spring_diff = (avg_b[[3, 4, 5]] - avg_a[[3, 4, 5]]).mean()
autumn_diff = (avg_b[[9, 10, 11]] - avg_a[[9, 10, 11]]).mean()
summer_diff = (avg_b[[6, 7, 8]] - avg_a[[6, 7, 8]]).mean()
winter_diff = (avg_b[[12, 1, 2]] - avg_a[[12, 1, 2]]).mean()

st.markdown(
    f"| 계절 | 기온 변화 |"
    f"\n|------|-----------|"
    f"\n| 🌸 봄 (3~5월) | **+{spring_diff:.2f}℃** |"
    f"\n| ☀️ 여름 (6~8월) | **+{summer_diff:.2f}℃** |"
    f"\n| 🍂 가을 (9~11월) | **+{autumn_diff:.2f}℃** |"
    f"\n| ❄️ 겨울 (12~2월) | **+{winter_diff:.2f}℃** |"
)

st.markdown("---")

# ─────────────────────────────────────────
# 섹션 5 – 10년 단위 계절 길이 변화
# ─────────────────────────────────────────
st.header("⑤ 10년 단위 계절 길이 비교")
st.markdown("10년 단위로 평균 봄·가을 길이가 어떻게 변화했는지 막대 차트로 확인합니다.")

season_f2 = season_f.dropna(subset=["봄길이(일)", "가을길이(일)"]).copy()
season_f2["decade"] = (season_f2["연도"] // 10) * 10
decade_avg = season_f2.groupby("decade")[["봄길이(일)", "가을길이(일)"]].mean().reset_index()
decade_avg["decade_label"] = decade_avg["decade"].astype(str) + "s"
decade_chart = pd.DataFrame(
    {
        "🌸 봄 길이(일)": decade_avg.set_index("decade_label")["봄길이(일)"],
        "🍂 가을 길이(일)": decade_avg.set_index("decade_label")["가을길이(일)"],
    }
)
st.bar_chart(decade_chart, color=["#2e8b57", "#b8590a"])

# ─────────────────────────────────────────
# 섹션 6 – 구간 비교 t-검정
# ─────────────────────────────────────────
st.markdown("---")
st.header("⑥ 통계 검정: 과거 vs 현재 계절 길이 비교")
st.markdown("독립표본 t-검정으로 두 시기 계절 길이가 통계적으로 유의하게 다른지 검정합니다.")

cutoff = st.slider("비교 기준 연도 (이전 vs 이후)", 1930, 2010, 1980, step=5)

sp_before = sf[sf["연도"] < cutoff]["봄길이(일)"].dropna()
sp_after = sf[sf["연도"] >= cutoff]["봄길이(일)"].dropna()
au_before = sf[sf["연도"] < cutoff]["가을길이(일)"].dropna()
au_after = sf[sf["연도"] >= cutoff]["가을길이(일)"].dropna()

sp_t, sp_tp = stats.ttest_ind(sp_before, sp_after, equal_var=False)
au_t, au_tp = stats.ttest_ind(au_before, au_after, equal_var=False)
sp_mw, sp_mp = stats.mannwhitneyu(sp_before, sp_after, alternative="two-sided")
au_mw, au_mp = stats.mannwhitneyu(au_before, au_after, alternative="two-sided")

col1, col2 = st.columns(2)
with col1:
    st.subheader("🌸 봄 길이")
    st.metric(f"{cutoff}년 이전 평균", f"{sp_before.mean():.1f}일")
    st.metric(f"{cutoff}년 이후 평균", f"{sp_after.mean():.1f}일",
              delta=f"{sp_after.mean()-sp_before.mean():.1f}일", delta_color="inverse")
    st.metric("t-검정 p값", f"{sp_tp:.5f} {'✅ 유의' if sp_tp < 0.05 else '❌ 비유의'}")
    st.metric("Mann-Whitney p값", f"{sp_mp:.5f} {'✅ 유의' if sp_mp < 0.05 else '❌ 비유의'}")

with col2:
    st.subheader("🍂 가을 길이")
    st.metric(f"{cutoff}년 이전 평균", f"{au_before.mean():.1f}일")
    st.metric(f"{cutoff}년 이후 평균", f"{au_after.mean():.1f}일",
              delta=f"{au_after.mean()-au_before.mean():.1f}일", delta_color="inverse")
    st.metric("t-검정 p값", f"{au_tp:.5f} {'✅ 유의' if au_tp < 0.05 else '❌ 비유의'}")
    st.metric("Mann-Whitney p값", f"{au_mp:.5f} {'✅ 유의' if au_mp < 0.05 else '❌ 비유의'}")

st.markdown("---")

# ─────────────────────────────────────────
# 섹션 7 – 연속 극한 일수 분석
# ─────────────────────────────────────────
st.header("⑦ 여름·겨울 극한 일수 변화")
st.markdown(
    "봄·가을이 짧아지는 이유 중 하나는 여름(폭염일)과 겨울(한파일)이 "
    "더 일찍 찾아오거나 늦게 끝나기 때문입니다."
)

hot_thresh = st.slider("폭염 기준 최고기온(℃)", 30, 38, 33)
cold_thresh = st.slider("한파 기준 최저기온(℃)", -15, 0, -12)

hot_days = (
    df[df["최고기온(℃)"] >= hot_thresh]
    .groupby("연도")
    .size()
    .reset_index(name="폭염일수")
)
cold_days = (
    df[df["최저기온(℃)"] <= cold_thresh]
    .groupby("연도")
    .size()
    .reset_index(name="한파일수")
)

hot_f = hot_days[(hot_days["연도"] >= year_range[0]) & (hot_days["연도"] <= year_range[1])]
cold_f = cold_days[(cold_days["연도"] >= year_range[0]) & (cold_days["연도"] <= year_range[1])]

hsl, hic, hr, hp, _, hx, hy = linreg_summary(hot_f["연도"].values, hot_f["폭염일수"].values.astype(float))
csl, cic, cr, cp, _, cx, cy = linreg_summary(cold_f["연도"].values, cold_f["한파일수"].values.astype(float))

col_h, col_c = st.columns(2)
with col_h:
    hot_chart = pd.DataFrame(
        {f"폭염일수(≥{hot_thresh}℃)": hot_f.set_index("연도")["폭염일수"]},
    )
    st.line_chart(hot_chart, color=["#ff4500"])
    st.metric("폭염 추세", f"{hsl:.2f}일/년", delta=p_label(hp), delta_color="off")

with col_c:
    cold_chart = pd.DataFrame(
        {f"한파일수(≤{cold_thresh}℃)": cold_f.set_index("연도")["한파일수"]},
    )
    st.line_chart(cold_chart, color=["#4169e1"])
    st.metric("한파 추세", f"{csl:.2f}일/년", delta=p_label(cp), delta_color="off")

st.markdown("---")

# ─────────────────────────────────────────
# 섹션 8 – 원시 데이터 탐색
# ─────────────────────────────────────────
st.header("⑧ 계절 통계 원본 데이터")
with st.expander("📋 연도별 계절 길이 데이터 보기"):
    disp = season_f.copy()
    disp["봄시작일(월.일)"] = disp["봄시작일(DOY)"].apply(
        lambda d: (datetime.date(2000, 1, 1) + datetime.timedelta(days=int(d) - 1)).strftime("%m/%d") if not pd.isna(d) else "-"
    )
    disp["여름시작일(월.일)"] = disp["여름시작일(DOY)"].apply(
        lambda d: (datetime.date(2000, 1, 1) + datetime.timedelta(days=int(d) - 1)).strftime("%m/%d") if not pd.isna(d) else "-"
    )
    disp["가을시작일(월.일)"] = disp["가을시작일(DOY)"].apply(
        lambda d: (datetime.date(2000, 1, 1) + datetime.timedelta(days=int(d) - 1)).strftime("%m/%d") if not pd.isna(d) else "-"
    )
    disp["겨울시작일(월.일)"] = disp["겨울시작일(DOY)"].apply(
        lambda d: (datetime.date(2000, 1, 1) + datetime.timedelta(days=int(d) - 1)).strftime("%m/%d") if not pd.isna(d) else "-"
    )
    st.dataframe(
        disp[["연도", "봄시작일(월.일)", "여름시작일(월.일)", "봄길이(일)",
              "가을시작일(월.일)", "겨울시작일(월.일)", "가을길이(일)"]],
        use_container_width=True,
    )

# ─────────────────────────────────────────
# 결론
# ─────────────────────────────────────────
st.markdown("---")
st.header("📌 결론")

sp_sig = sp_p < 0.05
au_sig = au_p < 0.05

verdict_sp = "✅ 통계적으로 유의미하게 짧아지고 있습니다" if sp_sig else "⚠️ 통계적으로 유의미하지 않습니다"
verdict_au = "✅ 통계적으로 유의미하게 짧아지고 있습니다" if au_sig else "⚠️ 통계적으로 유의미하지 않습니다"

st.success(
    f"""
**봄 ({year_range[0]}~{year_range[1]}):** 매년 {abs(sp_slope):.2f}일씩 {"단축" if sp_slope < 0 else "증가"} — {verdict_sp}  ({p_label(sp_p)}, R²={sp_r**2:.3f})

**가을 ({year_range[0]}~{year_range[1]}):** 매년 {abs(au_slope):.2f}일씩 {"단축" if au_slope < 0 else "증가"} — {verdict_au}  ({p_label(au_p)}, R²={au_r**2:.3f})

**연평균기온:** {total_years}년간 **+{at_slope * total_years:.2f}℃** 상승 ({p_label(at_p)})  
→ 기온 상승으로 봄은 더 일찍 여름으로 진입하고, 가을은 더 일찍 겨울로 진입하여  
　결과적으로 중간 계절인 봄·가을이 양쪽에서 압축되고 있습니다.
"""
)

st.caption("분석 기준: 기온 연속성 정의 (연속 5일), 선형 회귀 / Welch t-검정 / Mann-Whitney U 검정 활용")
