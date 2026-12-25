"""退職金 一括投資 vs 分割投資：本書の数値をすべて一次データから再計算する

使い方: python3 analyze.py > my_results.txt（先に get_data.py を動かす）
        python3 analyze.py --latest で、手元のデータの終わりまで使う
本に使った結果は results/results.txt。MSCI の指数が data/ に無ければ、7 と 16 を飛ばす。
"""
import numpy as np
import pandas as pd

from common import (french_monthly, us_bonds, shiller, msci, nikkei,
                    lump_vs_dca, nisa_three_ways, cagr, max_dd, DATA, HERE, MSCI_CSV)

P = pd.Period


def hdr(t):
    print(f"\n{'=' * 70}\n{t}\n{'=' * 70}")


def pct(x, d=1):
    return f"{x * 100:.{d}f}%"


def summarize(df, label=""):
    rel = df.dca / df.lump - 1  # 分割が一括を何%上回ったか（負＝一括の勝ち）
    win = (df.lump > df.dca).mean()
    q = rel.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    print(f"{label} n={len(df)} 一括勝率 {pct(win)} | 分割の一括比: 平均 {pct(rel.mean(), 2)} "
          f"中央値 {pct(q[0.5], 2)} | 5% {pct(q[0.05])} 25% {pct(q[0.25])} 75% {pct(q[0.75])} 95% {pct(q[0.95])} "
          f"| 分割の最大勝ち {pct(rel.max())} 最大負け {pct(rel.min())}")
    return rel


f = french_monthly()
bonds = us_bonds()
HAS_MSCI = (DATA / MSCI_CSV).exists()
sh = shiller()
months = f.index

# =====================================================================
hdr("0. データ範囲")
print("CRSP 米国株（Ken French, Mkt+RF）:", f.index[0], "〜", f.index[-1], len(f), "か月")
print("米国10年国債（Shiller〜2023/12 + FRED GS10 延長）:", bonds.index[0], "〜", bonds.index[-1])
lv = (1 + f.stock).cumprod()
print(f"米国株 CAGR {pct(cagr(lv.iloc[-1], len(f)), 2)}  T-bill CAGR {pct(cagr((1 + f.cash).prod(), len(f)), 2)}")
print(f"月次 平均 {pct(f.stock.mean(), 3)} 標準偏差 {pct(f.stock.std(), 2)} 年率σ {pct(f.stock.std() * 12 ** .5, 1)}")
print(f"株が上がった月の割合 {pct((f.stock > 0).mean())}  株が現金に勝った月 {pct((f.stock > f.cash).mean())}")
yr = (1 + f.stock).groupby(f.index.year).prod() - 1
yr = yr[(yr.index >= 1927) & (yr.index <= 2025)]
cy = (1 + f.cash).groupby(f.index.year).prod() - 1
cy = cy[yr.index]
print(f"暦年 1927〜2025: 株がプラスの年 {pct((yr > 0).mean())}（{(yr > 0).sum()}/{len(yr)}）、株＞T-bill {pct((yr > cy).mean())}")

# =====================================================================
hdr("1. 米国株100%：一括 vs N か月分割（評価は開始から10年後、Vanguard 2012 と同じ枠組み）")
H = 120
base = {}
for N in (3, 6, 12, 24, 36, 60):
    df = lump_vs_dca(f.stock, f.cash, N, H)
    base[N] = df
    summarize(df, f"N={N:2d}")
# 評価時点を「分割完了時点」にした場合
print("\n評価＝分割完了時点（N か月後）")
for N in (6, 12, 24, 36, 60):
    df = lump_vs_dca(f.stock, f.cash, N, N)
    summarize(df, f"N={N:2d}")

df12 = base[12].copy()
df12["start"] = months[df12.s]
df12["rel"] = df12.dca / df12.lump - 1

# 期待値の近似式: 損失 ≈ (μ−r) × 平均待ち月数
mu_ex = (f.stock - f.cash).mean() * 12
print(f"\n株の超過リターン（算術・年率） {pct(mu_ex, 2)}")
for N in (6, 12, 24, 36, 60):
    wait = (N - 1) / 2 / 12
    d_ = base[N] if N in base else lump_vs_dca(f.stock, f.cash, N, 120)
    print(f"N={N}: 平均待ち {wait * 12:.1f} か月 → 近似の期待コスト {pct(mu_ex * wait, 2)} | 実測: 平均どうしの比 {pct(d_.dca.mean() / d_.lump.mean() - 1, 2)}、比の平均 {pct((d_.dca / d_.lump).mean() - 1, 2)}")

# =====================================================================
hdr("2. 一括が勝ちすぎた・負けすぎた開始月（N=12, 10年後評価）")
d = df12.sort_values("rel")
print("一括が最も勝った（分割が負けた）開始月:")
for _, r_ in d.head(6).iterrows():
    print(f"  {r_.start}: 一括 {r_.lump:.2f}倍  分割 {r_.dca:.2f}倍  分割の差 {pct(r_.rel)}")
print("分割が最も勝った開始月:")
for _, r_ in d.tail(8).iloc[::-1].iterrows():
    print(f"  {r_.start}: 一括 {r_.lump:.2f}倍  分割 {r_.dca:.2f}倍  分割の差 {pct(r_.rel)}")
# 年代別
df12["dec"] = (df12.start.dt.year // 10) * 10
print("\n年代別 一括勝率（N=12, 10年後）")
for dec, g in df12.groupby("dec"):
    print(f"  {dec}年代開始 n={len(g)} 一括勝率 {pct((g.lump > g.dca).mean())} 分割の差 平均 {pct(g.rel.mean(), 2)}")

for s in ("1929-09", "1929-10", "1987-09", "1999-12", "2000-03", "2007-10", "2008-09", "2019-12", "2020-02", "2021-12"):
    if P(s, "M") in set(df12.start):
        r_ = df12[df12.start == P(s, "M")].iloc[0]
        print(f"  {s}: 一括 {r_.lump:.2f}倍 分割12 {r_.dca:.2f}倍 差 {pct(r_.rel)}")

# =====================================================================
hdr("3. 「最初の1年」の後悔：一括後12か月の結果（N=12、分割完了時点で比較）")
d1 = lump_vs_dca(f.stock, f.cash, 12, 12)
d1["start"] = months[d1.s]
rel1 = d1.dca / d1.lump - 1
print(f"一括が1年後に元本割れ {pct((d1.lump < 1).mean())}、−10%以下 {pct((d1.lump < 0.9).mean())}、−20%以下 {pct((d1.lump < 0.8).mean())}")
print(f"12か月分割が1年後に元本割れ {pct((d1.dca < 1).mean())}、−10%以下 {pct((d1.dca < 0.9).mean())}、−20%以下 {pct((d1.dca < 0.8).mean())}")
print(f"一括が分割に10%以上負けた（後悔大） {pct((rel1 > 0.10).mean())}、分割が一括に10%以上負けた {pct((rel1 < -0.10).mean())}")
print(f"1年後 一括 中央値 {d1.lump.median():.3f} 5%点 {d1.lump.quantile(.05):.3f} 最悪 {d1.lump.min():.3f} ({d1.start[d1.lump.idxmin()]})")
print(f"1年後 分割 中央値 {d1.dca.median():.3f} 5%点 {d1.dca.quantile(.05):.3f} 最悪 {d1.dca.min():.3f} ({d1.start[d1.dca.idxmin()]})")

# 2,000万円での金額表示
print("\n2,000万円を1年後に見たとき（万円）")
for lab, x in (("一括", d1.lump), ("12か月分割", d1.dca)):
    print(f"  {lab}: 中央値 {x.median() * 2000:.0f} / 下位5% {x.quantile(.05) * 2000:.0f} / 最悪 {x.min() * 2000:.0f}")

# =====================================================================
hdr("4. 条件付き：高値圏・割高（CAPE）・暴落後に始めたら？（N=12, 10年後）")
# 史上最高値（月末ベース）からの位置
peak = lv.cummax()
dd = lv / peak - 1
# 開始月 s の「直前月末」時点の状態で分類
state_dd = dd.shift(1).reindex(months)
df12["dd0"] = state_dd.values[df12.s]
df12["ath"] = df12.dd0 >= -0.0001
print(f"直前月末が史上最高値: n={df12.ath.sum()} 一括勝率 {pct((df12[df12.ath].lump > df12[df12.ath].dca).mean())} 平均差 {pct(df12[df12.ath].rel.mean(), 2)}")
print(f"それ以外: n={(~df12.ath).sum()} 一括勝率 {pct((df12[~df12.ath].lump > df12[~df12.ath].dca).mean())}")
for lo, hi, lab in ((-0.0001, 1, "最高値"), (-0.10, -0.0001, "高値から0〜10%下"), (-0.20, -0.10, "10〜20%下"),
                    (-0.40, -0.20, "20〜40%下"), (-1, -0.40, "40%超下")):
    g = df12[(df12.dd0 > lo) & (df12.dd0 <= hi)] if lab != "最高値" else df12[df12.dd0 > lo]
    print(f"  {lab:10s} n={len(g):4d} 一括勝率 {pct((g.lump > g.dca).mean())} 分割の差 平均 {pct(g.rel.mean(), 2)} 10年後一括 中央値 {g.lump.median():.2f}倍")

# 最高値で一括した後の10年
gath = df12[df12.ath]
print(f"最高値で一括 → 10年後 中央値 {gath.lump.median():.2f}倍、元本割れ {pct((gath.lump < 1).mean())}")
print(f"全体で一括 → 10年後 中央値 {df12.lump.median():.2f}倍、元本割れ {pct((df12.lump < 1).mean())}")

# CAPE
cape = sh.CAPE.dropna()
df12["cape"] = cape.shift(1).reindex(months).values[df12.s]
dc = df12.dropna(subset=["cape"]).copy()
dc["q"] = pd.qcut(dc.cape, 5, labels=["Q1(割安)", "Q2", "Q3", "Q4", "Q5(割高)"])
print("\nCAPE五分位（開始直前月、Shiller、2023/12まで）")
for q, g in dc.groupby("q", observed=True):
    print(f"  {q} CAPE {g.cape.min():.1f}〜{g.cape.max():.1f} n={len(g)} 一括勝率 {pct((g.lump > g.dca).mean())} "
          f"分割の差 平均 {pct(g.rel.mean(), 2)} 一括10年 中央値 {g.lump.median():.2f}倍")
print(f"CAPE>30 の開始月 n={(dc.cape > 30).sum()} 一括勝率 {pct((dc[dc.cape > 30].lump > dc[dc.cape > 30].dca).mean())} 平均差 {pct(dc[dc.cape > 30].rel.mean(), 2)}")
_h = dc[dc.cape > 30]
print(f"CAPE>30 の一括 10年後 中央値 {_h.lump.median():.2f}倍 元本割れ {pct((_h.lump < 1).mean())} ／ 12か月分割 中央値 {_h.dca.median():.2f}倍 元本割れ {pct((_h.dca < 1).mean())}")
print(f"直近 CAPE（Shiller 最終値） {cape.iloc[-1]:.1f} ({cape.index[-1]})")

# =====================================================================
hdr("5. 分割期間を長くすると？ 期待値とばらつき（10年後, 全開始月共通の母集団で比較）")
H = 120
common_n = min(len(base[N]) for N in base)
for N in (1, 3, 6, 12, 24, 36, 60):
    df = base[N].iloc[:common_n] if N > 1 else base[12].iloc[:common_n].assign(dca=base[12].lump)
    x = df.dca
    print(f"N={N:2d}: 10年後 平均 {x.mean():.3f} 中央値 {x.median():.3f} 下位5% {x.quantile(.05):.3f} 下位1% {x.quantile(.01):.3f} 最悪 {x.min():.3f} 元本割れ {pct((x < 1).mean())}")

# =====================================================================
hdr("6. 同じリスクなら？ 『12か月分割で株100%』vs『一括で株60%・債券40%』ほか（10年後）")
# 開始月共通化: 債券データは 1871〜、株は 1926/07〜
idx = f.index.intersection(bonds.index)
rs = f.stock.reindex(idx).values
rb = bonds.reindex(idx).values
rc = f.cash.reindex(idx).values


def mix_path(w):
    """毎月リバランスする株 w ・債券 1−w の月次リターン"""
    return w * rs + (1 - w) * rb


rows = []
for name, r, N in (("一括 株100%", rs, 1), ("12か月分割 株100%", rs, 12), ("36か月分割 株100%", rs, 36),
                   ("60か月分割 株100%", rs, 60),
                   ("一括 株80/債20", mix_path(.8), 1), ("一括 株60/債40", mix_path(.6), 1),
                   ("一括 株40/債60", mix_path(.4), 1)):
    df = lump_vs_dca(r, rc, max(N, 1), 120)
    x = df.dca if N > 1 else df.lump
    rows.append((name, x))
L = min(len(x) for _, x in rows)
for name, x in rows:
    x = x.iloc[:L]
    print(f"{name:18s} 10年後 平均 {x.mean():.3f} 中央値 {x.median():.3f} 下位5% {x.quantile(.05):.3f} 下位1% {x.quantile(.01):.3f} 最悪 {x.min():.3f} 元本割れ {pct((x < 1).mean())}")

# 最初の1年の最大下落（DCA中の含み損）も比較
print("\n開始後12か月の最大下落（資産全体ベース、中央値・下位5%）")
for name, w, N in (("一括 株100%", 1.0, 1), ("12か月分割 株100%", 1.0, 12), ("一括 株60/債40", .6, 1), ("一括 株40/債60", .4, 1)):
    mdds = []
    r = mix_path(w)
    for s in range(len(idx) - 12):
        val, inv, cash_ = [], 0.0, 1.0
        units = 0.0
        for k in range(12):
            if k < N:
                buy = cash_ / (N - k)
                cash_ -= buy
                units += buy
            units *= 1 + r[s + k]
            cash_ *= 1 + rc[s + k]
            val.append(units + cash_)
        mdds.append(max_dd([1.0] + val))
    mdds = np.array(mdds)
    print(f"  {name:18s} 中央値 {pct(np.median(mdds))} 下位5% {pct(np.quantile(mdds, .05))} 最悪 {pct(mdds.min())}")

# =====================================================================
hdr("7. 日本の投資家：オルカン（MSCI ACWI 円建て・配当込み）一括 vs 分割")
if not HAS_MSCI:
    print("MSCI の指数が data/ に無いので飛ばします（data/README.md）")
else:
    m = msci()
    acwi = m.msci_acwi_jpy_net
    ra = acwi.pct_change().dropna()
    print("期間:", ra.index[0], "〜", ra.index[-1], f"CAGR {pct(cagr(acwi.iloc[-1] / acwi.iloc[0], len(ra)), 2)}")
    for cash_rate, lab in ((0.0, "現金0%"), (0.005, "現金0.5%")):
        cr = np.full(len(ra), (1 + cash_rate) ** (1 / 12) - 1)
        for N in (12, 24, 60):
            for H in (N, 120):
                df = lump_vs_dca(ra.values, cr, N, H)
                summarize(df, f"[{lab}] N={N:2d} H={H:3d}")
    # 最新まで持った場合（開始月ごと、2026/08評価）
    print("\n開始月ごと 2026/08 まで保有した場合（現金0%）: 代表例")
    cr0 = np.zeros(len(ra))
    for s_ in ("2001-01", "2003-03", "2007-10", "2008-09", "2009-03", "2012-11", "2015-06", "2019-12", "2020-02", "2021-12", "2024-07"):
        s = ra.index.get_loc(P(s_, "M"))
        H = len(ra) - s
        out = {}
        for N in (12, 60):
            if N <= H:
                df = lump_vs_dca(ra.values, cr0, N, H, starts=[s])
                out[N] = df.iloc[0]
        o12, o60 = out.get(12), out.get(60)
        if o12 is not None:
            print(f"  {s_}開始 一括 {o12.lump:.2f}倍 / 12か月分割 {o12.dca:.2f}倍" + (f" / 60か月分割 {o60.dca:.2f}倍" if o60 is not None else ""))
    # 円建て月次の最大下落
    print(f"ACWI円建て 最大下落（月末） {pct(max_dd(acwi.values))}")
    pk = acwi.cummax()
    trough = (acwi / pk).idxmin()
    print("  底", trough, "直前高値", acwi[:trough].idxmax())
    for a, b in (("2007-10", "2009-02"), ("2020-01", "2020-03"), ("2024-06", "2024-08"), ("2025-01", "2025-04")):
        seg = acwi[P(a, "M"):P(b, "M")]
        print(f"  {a}〜{b} ピーク比 {pct(seg.min() / seg.max() - 1)}")

# =====================================================================
hdr("8. 日本の悪夢：日経平均（価格指数）1989年末に一括 vs 分割")
nk = nikkei()
print("期間:", nk.index[0], "〜", nk.index[-1])
rn = nk.pct_change().dropna()
print(f"1989/12 末 {nk[P('1989-12','M')]:.0f}円、最高値更新（月末）", nk[nk > nk[P('1989-12', 'M')]].index[0])
crn = np.zeros(len(rn))
s = rn.index.get_loc(P("1990-01", "M"))
for H in (60, 120, 240, len(rn) - s):
    out = []
    for N in (1, 12, 36, 60, 120):
        if N > H:
            out.append(float("nan"))
            continue
        df = lump_vs_dca(rn.values, crn, max(N, 1), H, starts=[s])
        out.append(df.iloc[0].lump if N == 1 else df.iloc[0].dca)
    print(f"1990/01開始 {H:3d}か月後: 一括 {out[0]:.2f} / 12か月 {out[1]:.2f} / 36か月 {out[2]:.2f} / 60か月 {out[3]:.2f} / 120か月 {out[4]:.2f}")
# 配当込みの補正の目安（配当利回りを年1%〜2%と置いた場合）
for dy in (0.01, 0.015):
    rnd = rn.values + dy / 12
    df = lump_vs_dca(rnd, crn, 1, len(rn) - s, starts=[s])
    df60 = lump_vs_dca(rnd, crn, 60, len(rn) - s, starts=[s])
    print(f"  配当利回り{dy:.1%}を加算: 一括 {df.iloc[0].lump:.2f}倍 / 60か月分割 {df60.iloc[0].dca:.2f}倍 （2026/09まで）")
# 日経：全開始月の 10年後
for N in (12, 60):
    df = lump_vs_dca(rn.values + 0.0, crn, N, 120)
    summarize(df, f"日経（価格） N={N} H=120")
# 日経の最悪10年
df = lump_vs_dca(rn.values, crn, 12, 120)
df["start"] = rn.index[df.s]
w = df.sort_values("lump").head(3)
for _, r_ in w.iterrows():
    print(f"  日経 最悪10年 {r_.start}: 一括 {r_.lump:.2f}倍 分割12 {r_.dca:.2f}倍")

# =====================================================================
hdr("9. 1929年9月：大恐慌の頂点で一括 vs 分割（米国株・配当込み）")
s = months.get_loc(P("1929-09", "M"))
for H in (12, 36, 60, 120, 180):
    vals = []
    for N in (1, 12, 36, 60):
        df = lump_vs_dca(f.stock.values, f.cash.values, max(N, 1), H, starts=[s])
        vals.append(df.iloc[0].lump if N == 1 else df.iloc[0].dca)
    print(f"1929/09開始 {H:3d}か月後: 一括 {vals[0]:.2f} / 12か月 {vals[1]:.2f} / 36か月 {vals[2]:.2f} / 60か月 {vals[3]:.2f}")
seg = lv[P("1929-08", "M"):P("1945-12", "M")]
print(f"  1929/08 ピーク→底 {pct(seg.min() / seg.iloc[0] - 1)} ({seg.idxmin()}), 回復 {seg[seg >= seg.iloc[0]].index[1] if (seg >= seg.iloc[0]).sum() > 1 else '–'}")

for s_ in ("2000-03", "2007-10"):
    s = months.get_loc(P(s_, "M"))
    for H in (36, 60, 120):
        vals = []
        for N in (1, 12, 36, 60):
            df = lump_vs_dca(f.stock.values, f.cash.values, max(N, 1), H, starts=[s])
            vals.append(df.iloc[0].lump if N == 1 else df.iloc[0].dca)
        print(f"{s_}開始 {H:3d}か月後: 一括 {vals[0]:.2f} / 12か月 {vals[1]:.2f} / 36か月 {vals[2]:.2f} / 60か月 {vals[3]:.2f}")

# =====================================================================
hdr("10. 取り崩しながらの一括 vs 分割（退職後：資産2,000万円、株60/債40、30年）")
# 年初に1年分を引き出す（年額はインフレ連動）。未投資の現金は T-bill。分割中も引き出しは現金から優先
cpi = sh.CPI.dropna()
# CPI を 2023/12 以降は延長できないので、取り崩しの検証は開始 1926/07〜1993/12（30年後が2023/12以前）
cpi_m = cpi.reindex(idx)
infl = cpi_m.pct_change().fillna(0).values


def retire_sim(s, w_eq, N, wr, years=30):
    """s: 開始インデックス, w_eq: 株比率, N: 分割月数（1=一括）, wr: 初年度引き出し率"""
    invested, cash_ = 0.0, 1.0
    spend = wr
    buy_each = None
    for k in range(years * 12):
        t = s + k
        if t >= len(idx):
            return None
        if k % 12 == 0:
            # 年初に1年分を引き出す（現金→不足分は投資資産から）
            need = spend
            take = min(cash_, need)
            cash_ -= take
            need -= take
            invested -= need
            if invested + cash_ <= 0:
                return 0.0, k / 12
        if k < N:
            if buy_each is None:
                buy_each = cash_ / N
            b = min(buy_each, cash_)
            cash_ -= b
            invested += b
        invested *= 1 + w_eq * rs[t] + (1 - w_eq) * rb[t]
        cash_ *= 1 + rc[t]
        if k % 12 == 11:
            spend *= np.prod(1 + infl[t - 11:t + 1])
    real = (invested + cash_) / np.prod(1 + infl[s:s + years * 12])
    return real, None


last = idx.get_loc(P("1993-12", "M"))
for wr in (0.04, 0.05):
    for w_eq in (0.6, 1.0, 0.4):
        for N in (1, 12, 60):
            res = [retire_sim(s, w_eq, N, wr) for s in range(0, last + 1)]
            res = [r_ for r_ in res if r_ is not None]
            real = np.array([r_[0] for r_ in res])
            fail = np.mean([r_[1] is not None for r_ in res])
            print(f"引出{wr:.0%} 株{w_eq:.0%} N={N:2d}: 30年成功率 {pct(1 - fail)} 実質残高 中央値 {np.median(real):.2f} 下位10% {np.quantile(real, .1):.2f}")
# 現金のみ（T-bill）で取り崩し
for wr in (0.04, 0.05):
    res = [retire_sim(s, 0.0, 1, wr) for s in range(0, last + 1)]
    real = np.array([r_[0] for r_ in res if r_ is not None])
    fail = np.mean([r_[1] is not None for r_ in res if r_ is not None])
    print(f"引出{wr:.0%} 債券100%（参考） 成功率 {pct(1 - fail)}")


def cash_only(s, wr, years=30):
    w, spend = 1.0, wr
    for k in range(years * 12):
        t = s + k
        if k % 12 == 0:
            w -= spend
            if w <= 0:
                return 0.0, k / 12
        w *= 1 + rc[t]
        if k % 12 == 11:
            spend *= np.prod(1 + infl[t - 11:t + 1])
    return w / np.prod(1 + infl[s:s + years * 12]), None


for wr in (0.04, 0.05):
    res = [cash_only(s, wr) for s in range(0, last + 1)]
    fail = np.mean([r_[1] is not None for r_ in res])
    yrs = [r_[1] for r_ in res if r_[1] is not None]
    print(f"引出{wr:.0%} 現金（T-bill）のみ 成功率 {pct(1 - fail)} 尽きた年 中央値 {np.median(yrs) if yrs else '–'}")

# =====================================================================
hdr("11. 新NISAの枠と退職金2,000万円（年360万円、生涯1,800万円）")
# 案A: 特定口座で一括 → 20年後に全売却（譲渡益課税20.315%）
# 案B: 毎年360万円ずつNISAへ（5年で1,800万円）、残りは現金（初年度から200万円は特定口座で一括）
# 案C: 初年度に全額を特定口座で一括 → 毎年360万円相当を売ってNISAで買い直す（売却益に課税）
# いずれも米国株100%・円ドルは考えない単純化。運用益の差を見るための思考実験
tax = 0.20315
Hm = 240
res = {"A": [], "B": [], "C": []}
for s in range(0, len(f) - Hm):
    for k_, v_ in zip("ABC", nisa_three_ways(f.stock.values[s:s + Hm], f.cash.values[s:s + Hm], tax)):
        res[k_].append(v_)
for k_, lab in (("A", "A 特定口座で一括・20年放置"), ("B", "B NISA枠に合わせて5年分割（待機資金は現金、利息は税引後で毎年株へ）"), ("C", "C 特定口座で一括→毎年NISAへ移し替え")):
    x = np.array(res[k_])
    print(f"{lab}: 20年後 税引後 中央値 {np.median(x):.0f}万円 平均 {x.mean():.0f} 下位10% {np.quantile(x, .1):.0f}")
A, B, C = (np.array(res[k]) for k in "ABC")
print(f"C が A に勝つ割合 {pct((C > A).mean())}、C が B に勝つ割合 {pct((C > B).mean())}、B が A に勝つ割合 {pct((B > A).mean())}")

# =====================================================================
hdr("12. 銀行の「退職金セットプラン」の損得（計算例）")
# 退職金1,000万円 → 500万円を3か月定期（特別金利 年5%）＋500万円を投信（購入時手数料3.3%、信託報酬年1.65%）
# 比較: 500万円を普通預金（0.4%）＋500万円をネット証券の低コスト投信（購入時0、年0.1%）
P0 = 500
interest = P0 * 0.05 * 3 / 12 * (1 - tax)
fee_buy = P0 * 0.033
print(f"特別金利 年5%・3か月 → 税引後利息 {interest:.1f}万円 / 投信の購入時手数料 3.3% → {fee_buy:.1f}万円")
for yrs in (1, 5, 10, 20):
    g = 1.05  # 投信の手数料控除前リターン 年5%（例）
    high = (P0 - fee_buy) * (g * (1 - 0.0165)) ** yrs
    low = P0 * (g * (1 - 0.001)) ** yrs
    print(f"  {yrs:2d}年後（年5%想定）: セット投信 {high:.0f}万円 vs 低コスト投信 {low:.0f}万円 差 {low - high:.0f}万円")
for interest_rate in (0.03, 0.05, 0.07):
    it = P0 * interest_rate * 3 / 12 * (1 - tax)
    print(f"  特別金利 年{interest_rate:.0%}（3か月）の税引後利息 {it:.1f}万円")

# =====================================================================
hdr("13. 退職所得控除と退職所得（2026年時点の制度、計算例）")


def taishoku_koujo(years):
    return max(800000, 400000 * years) if years <= 20 else 8_000_000 + 700_000 * (years - 20)


def income_tax(x):
    # 所得税の速算表（課税退職所得金額 x 円）
    table = [(1_950_000, .05, 0), (3_300_000, .10, 97_500), (6_950_000, .20, 427_500),
             (9_000_000, .23, 636_000), (18_000_000, .33, 1_536_000), (40_000_000, .40, 2_796_000),
             (float("inf"), .45, 4_796_000)]
    for lim, rate, ded in table:
        if x <= lim:
            return x * rate - ded
    raise ValueError(x)


for amt, yrs in ((20_000_000, 38), (20_000_000, 30), (25_000_000, 38), (30_000_000, 38), (15_000_000, 22)):
    k = taishoku_koujo(yrs)
    taxable = max(amt - k, 0) / 2
    taxable = int(taxable // 1000 * 1000)
    it = income_tax(taxable) * 1.021
    jt = taxable * 0.10
    print(f"退職金 {amt / 1e4:.0f}万円・勤続{yrs}年: 控除 {k / 1e4:.0f}万円 課税退職所得 {taxable / 1e4:.1f}万円 所得税(復興税込) {it / 1e4:.1f}万円 住民税 {jt / 1e4:.1f}万円 手取り {(amt - it - jt) / 1e4:.0f}万円")

# =====================================================================
hdr("14. 『半分いま・半分分割』など折衷案（米国株, 10年後, N=12）")
for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
    df = base[12]
    x = frac * df.lump + (1 - frac) * df.dca
    rel = x / df.lump - 1
    print(f"即時{frac:.0%}+残り12か月分割: 一括比 平均 {pct(rel.mean(), 2)} 最悪 {pct(rel.min())} 最良 {pct(rel.max())} | 10年後 下位5% {x.quantile(.05):.3f}")

# 「下がったら買い増す」ルール（価値平均法の簡易版）: 毎月、前月末比 −5% 以下の月は2倍買う…等は本書では扱わず

# =====================================================================
hdr("15. 開始月ごとの結果の書き出し（N=12, 10年後）")
out = df12[["start", "lump", "dca", "rel"]].copy()
out["start"] = out.start.astype(str)
(HERE / "results").mkdir(exist_ok=True)
out.to_csv(HERE / "results" / "start_months.csv", index=False)
print("results/start_months.csv 書き出し", len(out))

# =====================================================================
hdr("16. オルカン円建て：史上最高値で始めた場合（N=12, 12か月後・10年後, 現金0%）")
if not HAS_MSCI:
    print("MSCI の指数が data/ に無いので飛ばします（data/README.md）")
else:
    acwi_pk = acwi.cummax()
    at_high = (acwi >= acwi_pk * 0.9999).shift(1).reindex(ra.index).fillna(False).values
    for H in (12, 120):
        df = lump_vs_dca(ra.values, np.zeros(len(ra)), 12, H)
        m_ = at_high[df.s.values].astype(bool)
        g, o = df[m_], df[~m_]
        print(f"H={H}: 最高値開始 n={len(g)} 一括勝率 {pct((g.lump > g.dca).mean())} 一括 中央値 {g.lump.median():.2f} 元本割れ {pct((g.lump < 1).mean())} | "
              f"それ以外 n={len(o)} 一括勝率 {pct((o.lump > o.dca).mean())} 一括 中央値 {o.lump.median():.2f} 元本割れ {pct((o.lump < 1).mean())}")
    print(f"2026/08 末は ACWI円建て・米国株ともに月末ベースの史上最高値（ACWI {acwi.iloc[-1]:.1f}、米国株 高値比 {lv.iloc[-1] / lv.max():.3f}）")

# =====================================================================
hdr("17. 現金で待つコスト（日本、2026年）")
for dep, infl_ in ((0.005, 0.027), (0.005, 0.02)):  # 普通預金 0.5% は 2026-11-02 から
    real = (1 + dep * (1 - tax)) / (1 + infl_) - 1
    print(f"預金 {dep:.1%}（税引後 {dep * (1 - tax):.3%}）・物価 {infl_:.1%} → 実質 {pct(real, 2)}/年、2,000万円の購買力 1年 {2000 * real:.0f}万円、5年 {2000 * ((1 + real) ** 5 - 1):.0f}万円")

# =====================================================================
hdr("18. 10年間全体の最大下落（資産全体ベース）：分割は『先送り』か")


def path_vals(r, c, N, s, H):
    units, cash_, vals = 0.0, 1.0, [1.0]
    for k in range(H):
        if k < N:
            buy = cash_ / (N - k)
            cash_ -= buy
            units += buy
        units *= 1 + r[s + k]
        cash_ *= 1 + c[s + k]
        vals.append(units + cash_)
    return np.array(vals)


for name, w, N in (("一括 株100%", 1.0, 1), ("12か月分割 株100%", 1.0, 12), ("36か月分割 株100%", 1.0, 36),
                   ("60か月分割 株100%", 1.0, 60), ("一括 株80/債20", .8, 1), ("一括 株60/債40", .6, 1)):
    r = mix_path(w)
    first, later, full = [], [], []
    for s in range(len(idx) - 120):
        v = path_vals(r, rc, N, s, 120)
        full.append(max_dd(v))
        first.append(max_dd(v[:13]))
        later.append(max_dd(v[12:]))
    full, first, later = map(np.array, (full, first, later))
    print(f"{name:18s} 最初の1年 下位5% {pct(np.quantile(first, .05))} | 2〜10年目 中央値 {pct(np.median(later))} 下位5% {pct(np.quantile(later, .05))} | "
          f"10年全体 中央値 {pct(np.median(full))} 下位5% {pct(np.quantile(full, .05))} 最悪 {pct(full.min())}")

# =====================================================================
hdr("19. 目標が『株60・債40』のときの一括 vs 分割（10年後。待機資金は短期国債）")
for name, w in (("株100%", 1.0), ("株80/債20", .8), ("株60/債40", .6), ("株40/債60", .4)):
    r = mix_path(w)
    for N in (12, 60):
        df = lump_vs_dca(r, rc, N, 120)
        rel = df.dca / df.lump - 1
        print(f"{name:10s} N={N:2d} n={len(df)} 一括勝率 {pct((df.lump > df.dca).mean())} "
              f"平均の比 {pct(df.dca.mean() / df.lump.mean() - 1, 2)} 差の平均 {pct(rel.mean(), 2)} 差の中央値 {pct(rel.median(), 2)}")

# =====================================================================
hdr("20. 取り崩しの『箱』のルールを検証（30年、810通り）")
# 箱: 最初に引き出しの3年分を短期国債（現金）に置き、残りを株60/債40（毎月リバランス）で一括。
# 毎年初に現金から1年分を引き出し、そのあと現金を3年分まで補充する。ただし株価指数が前年初より
# 20%以上下がった年は補充を休む（現金が尽きたら投資資産から引き出す）。
# 比べる相手: ①同じ初めの配分（資産全体の株・債・現金の比率）のまま毎月リバランス ②株60/債40のまま


def bucket_sim(s, wr, years=30, buf=3, skip=-0.20, w_eq=0.6, share=None):
    """share にリストを渡すと、毎年初の補充のあとの「資産に占める現金の割合」を入れる"""
    spend = wr
    cash_ = min(buf * wr, 1.0)
    inv = 1.0 - cash_
    eq_idx = 1.0
    eq_prev = 1.0
    for k in range(years * 12):
        t = s + k
        if t >= len(idx):
            return None
        if k % 12 == 0:
            need = spend
            take = min(cash_, need)
            cash_ -= take
            need -= take
            inv -= need
            if inv + cash_ <= 0 or inv < 0:
                return 0.0, k / 12
            fell = k > 0 and eq_idx / eq_prev - 1 <= skip
            eq_prev = eq_idx
            if not fell:
                top = max(buf * spend - cash_, 0.0)
                top = min(top, inv)
                inv -= top
                cash_ += top
            if share is not None:
                share.append(cash_ / (cash_ + inv))
        inv *= 1 + w_eq * rs[t] + (1 - w_eq) * rb[t]
        cash_ *= 1 + rc[t]
        eq_idx *= 1 + rs[t]
        if k % 12 == 11:
            spend *= np.prod(1 + infl[t - 11:t + 1])
    return (inv + cash_) / np.prod(1 + infl[s:s + years * 12]), None


def static3_sim(s, wr, we, wb, wc, years=30):
    w, spend = 1.0, wr
    for k in range(years * 12):
        t = s + k
        if t >= len(idx):
            return None
        if k % 12 == 0:
            w -= spend
            if w <= 0:
                return 0.0, k / 12
        w *= 1 + we * rs[t] + wb * rb[t] + wc * rc[t]
        if k % 12 == 11:
            spend *= np.prod(1 + infl[t - 11:t + 1])
    return w / np.prod(1 + infl[s:s + years * 12]), None


def share3_sim(s, wr, c0, years=30, w_eq=0.6):
    """現金を金額でなく割合（はじめと同じ c0）に、年1回だけ戻す"""
    w, spend = 1.0, wr
    for k in range(years * 12):
        t = s + k
        if k % 12 == 0:
            w = w - spend if k == 0 else inv + cash_ - spend
            if w <= 0:
                return 0.0, k / 12
            cash_ = c0 * w
            inv = w - cash_
        inv *= 1 + w_eq * rs[t] + (1 - w_eq) * rb[t]
        cash_ *= 1 + rc[t]
        if k % 12 == 11:
            spend *= np.prod(1 + infl[t - 11:t + 1])
    return (inv + cash_) / np.prod(1 + infl[s:s + years * 12]), None


def report(name, res):
    res = [r_ for r_ in res if r_ is not None]
    real = np.array([r_[0] for r_ in res])
    fail = np.mean([r_[1] is not None for r_ in res])
    print(f"  {name:28s} n={len(res)} 成功率 {pct(1 - fail)} 実質残高 中央値 {np.median(real):.2f} 下位10% {np.quantile(real, .1):.2f}")


for wr in (0.04, 0.05):
    c0 = 3 * wr
    print(f"引き出し{wr:.0%}（現金の箱＝{c0:.0%}、資産全体の株 {0.6 * (1 - c0):.1%}）")
    report("箱（下落年は補充を休む）", [bucket_sim(s, wr) for s in range(last + 1)])
    report("箱（毎年必ず補充）", [bucket_sim(s, wr, skip=-9.0) for s in range(last + 1)])
    report("同じ初めの配分で定期リバランス", [static3_sim(s, wr, 0.6 * (1 - c0), 0.4 * (1 - c0), c0) for s in range(last + 1)])
    report("株60/債40で定期リバランス", [static3_sim(s, wr, 0.6, 0.4, 0.0) for s in range(last + 1)])
    report("現金を同じ割合に年1回だけ戻す", [share3_sim(s, wr, c0) for s in range(last + 1)])
    # 箱が負けるわけ：同じ配分なら30年もったのに、箱では尽きた開始月の、現金の割合の動き
    only = []
    for s in range(last + 1):
        sh = []
        if bucket_sim(s, wr, share=sh)[1] is not None and static3_sim(s, wr, 0.6 * (1 - c0), 0.4 * (1 - c0), c0)[1] is None:
            only.append(sh)
    print(f"  箱だけが尽きた {len(only)} 通り。資産に占める現金の割合の真ん中:",
          " ".join(f"{y}年後 {pct(np.median([x[y] for x in only if len(x) > y]))}" for y in (5, 10, 15, 20)))

# =====================================================================
hdr("21. 勝ち幅の物差しをそろえる：負けた側より何%多いか（N=12, 10年後）")
_d = base[12]
_w = _d.lump > _d.dca
_gl, _gd = (_d.lump / _d.dca - 1)[_w], (_d.dca / _d.lump - 1)[~_w]
for lab, g in (("一括の勝ち", _gl), ("分割の勝ち", _gd)):
    print(f"  {lab}: {len(g)}回 真ん中 {pct(g.median())} 平均 {pct(g.mean())} 20%以上 {(g >= .2).sum()}回 30%以上 {(g >= .3).sum()}回 最大 {pct(g.max())}")
print("  分割が30%以上で勝った開始年:", sorted({months[s].year for s in _d.s[~_w][_gd >= .3]}))
print("  年代別の物差し①（10年後の平均資産の比）:", " / ".join(f"{k}年代 {pct(g.dca.mean() / g.lump.mean() - 1)}" for k, g in df12.groupby("dec")))
_r1 = d1.lump / d1.dca
print(f"  1年後: 分割が一括を10%以上上回った {pct((1 / _r1 - 1 > .1).mean())}、一括が分割を10%以上上回った {pct((_r1 - 1 > .1).mean())}")
