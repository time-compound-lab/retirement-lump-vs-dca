"""データ読み込みと一括／分割投資のシミュレーション（共通部品）

月次の約束事:
  - r[t] は「月 t の1か月間」のリターン（月初→月末）
  - 開始月 s に一括投資 → 月 s の月初に全額投入
  - N か月分割 → 月 s, s+1, ..., s+N-1 の月初に 1/N ずつ投入。未投入の現金は毎月 cash[t] で運用
  - 評価は開始から H か月後（月 s+H-1 の月末）

データは data/ に置く（配っていない。get_data.py で公開元から取る）。
何も付けなければ本と同じ期間（米国株は2026年8月、日経平均は2026年9月まで）で計算し、
--latest を付けて動かすと、手元のデータの終わりまで使う。
"""
import pathlib
import sys

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).parent
DATA = HERE / "data"
MSCI_CSV = "msci_monthly_levels_2000_2026.csv"
LATEST = "--latest" in sys.argv
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")  # Windows でファイルに書き出しても文字化けさせない


def need(name):
    """data/ のファイルの場所。無ければ、取り方を言って終わる"""
    p = DATA / name
    if not p.exists() and name == MSCI_CSV:
        sys.exit(f"data/{name} がありません。MSCI の指数は配っていません（data/README.md に説明）。")
    if not p.exists():
        sys.exit(f"data/{name} がありません。先に get_data.py を動かしてください（data/README.md に説明）。")
    return p


def until(x, end):
    """本と同じ月までに切る（--latest なら切らない）"""
    return x if LATEST else x[x.index <= pd.Period(end, "M")]


def french_monthly():
    """CRSP 米国株式市場（時価総額加重・配当込み）と1か月T-billの月次リターン（小数）"""
    lines = need("F-F_Research_Data_Factors.csv").read_text(encoding="utf-8", errors="ignore").splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith(",Mkt-RF"))
    rows = []
    for l in lines[start + 1:]:
        if not l.strip():
            break
        p = [x.strip() for x in l.split(",")]
        rows.append((p[0], float(p[1]), float(p[4])))
    df = pd.DataFrame(rows, columns=["ym", "mktrf", "rf"])
    df.index = pd.PeriodIndex(pd.to_datetime(df.ym, format="%Y%m"), freq="M")
    out = pd.DataFrame({"stock": (df.mktrf + df.rf) / 100, "cash": df.rf / 100})
    return until(out, "2026-08")


def shiller():
    """Shiller ie_data: CAPE、CPI、10年国債の月次トータルリターン（2023/12まで）"""
    x = pd.read_excel(need("ie_data.xls"), sheet_name="Data", header=None)
    x = x.iloc[8:, [0, 1, 4, 6, 12, 17]]
    x.columns = ["date", "P", "CPI", "GS10", "CAPE", "bondgross"]
    x = x[pd.to_numeric(x.date, errors="coerce").notna()].copy()
    x["date"] = x.date.astype(float)
    yr = x.date.astype(int)
    mo = ((x.date - yr) * 100).round().astype(int)
    x.index = pd.PeriodIndex([pd.Period(f"{y}-{m:02d}", "M") for y, m in zip(yr, mo)])
    for c in ["P", "CPI", "GS10", "CAPE", "bondgross"]:
        x[c] = pd.to_numeric(x[c], errors="coerce")
    return x


def bond_from_yield(y_prev, y_now):
    """Shiller と同じ考え方: 前月の利回りをクーポンとする10年債を、今月の利回りで評価した1か月リターン"""
    c = y_prev / 100
    y = y_now / 100
    n = 120 - 1  # 残り月数
    i = y / 12
    price = (c / 12) * (1 - (1 + i) ** -n) / i + (1 + i) ** -n
    return price + c / 12 - 1


def us_bonds():
    """米国10年国債の月次トータルリターン。2023/12 まで Shiller、以降は FRED GS10 から同じ方法で延長"""
    sh = shiller()
    b = (sh.bondgross - 1).dropna()
    b = b[b.index <= pd.Period("2023-12", "M")]
    g = pd.read_csv(need("GS10.csv"))
    g.index = pd.PeriodIndex(pd.to_datetime(g.observation_date), freq="M")
    g = g.GS10.astype(float)
    ext = {}
    for p in g.index:
        if p > pd.Period("2023-12", "M"):
            ext[p] = bond_from_yield(g[p - 1], g[p])
    ext = pd.Series(ext)
    # Shiller の bondgross は「月 t の利回り→月 t+1 の利回り」のリターンを月 t に置いている
    # → 本書の約束（月 t の1か月間）に合わせて1か月後ろへずらす
    b = b.shift(1, freq="M")
    out = pd.concat([b, ext[ext.index > b.index[-1]]])
    return out.sort_index()


def msci():
    """MSCI ACWI 円建て（ネット配当込み）の月末値。date（20001229 の形）と msci_acwi_jpy_net の列を使う"""
    df = pd.read_csv(need(MSCI_CSV))
    df.index = pd.PeriodIndex(pd.to_datetime(df.date.astype(str)), freq="M")
    return until(df.drop(columns="date"), "2026-08")


def nikkei():
    """日経平均の月末値（配当を含まない）。1列目が日付、2列目が値の CSV。日ごとの値なら、月の最後の日を使う"""
    d = pd.read_csv(need("nikkei225.csv"))
    s = pd.Series(pd.to_numeric(d.iloc[:, 1], errors="coerce").values,
                  index=pd.PeriodIndex(pd.to_datetime(d.iloc[:, 0]), freq="M")).dropna()
    s = s[~s.index.duplicated(keep="last")]
    return until(s[s.index >= pd.Period("1985-01", "M")], "2026-09")


# ---------------------------------------------------------------- シミュレーション
def lump_vs_dca(r, cash, N, H, starts=None):
    """全開始月について (一括の最終値, N か月分割の最終値) を返す（元本1）"""
    r = np.asarray(r, float)
    c = np.asarray(cash, float)
    T = len(r)
    res = []
    idx = range(T - H + 1) if starts is None else starts
    for s in idx:
        if s + H > T:
            continue
        g = np.cumprod(1 + r[s:s + H])  # 開始月初→各月末の倍率
        lump = g[-1]
        # 分割: k か月目（0始まり）の月初に 1/N を投入。投入前は現金で運用
        dca = 0.0
        cash_g = np.concatenate([[1.0], np.cumprod(1 + c[s:s + max(N, H)])])
        for k in range(N):
            if k >= H:  # 評価時点までに投入されなかった分は現金のまま
                dca += (1 / N) * cash_g[H]
                continue
            amt = (1 / N) * cash_g[k]  # 現金で k か月運用された 1/N
            grow = g[-1] / (g[k - 1] if k > 0 else 1.0)
            dca += amt * grow
        res.append((s, lump, dca))
    return pd.DataFrame(res, columns=["s", "lump", "dca"])


def nisa_three_ways(r, c, tax=0.20315):
    """退職金2,000万円の三つの入れ方（第8章）の、税引後の最終額（万円）を (A, B, C) で返す。

    A: 特定口座で一括。B: 毎年初に360万円をNISAへ（5年）、200万円は最初に特定口座。
    C: 一括し、2〜5年目の年初に特定口座を売って手取り360万円をNISAで買い直す。
    B の待機資金の利息は、税金を引いて毎年初に特定口座で株に回す
    （利息を短期国債に置いたまま寝かせると、B が不当に弱くなる）。
    """
    H = len(r)
    a = 2000 * np.prod(1 + np.asarray(r))
    A = a - max(a - 2000, 0) * tax
    nisa, toku, cost, wait = 0.0, 200.0, 200.0, 1800.0
    for k in range(H):
        if k % 12 == 0 and k // 12 < 5:
            y = k // 12
            plan = 1800.0 - 360 * y            # 利息を除いた待機資金
            interest = (wait - plan) * (1 - tax)
            toku += interest
            cost += interest
            nisa += 360
            wait = plan - 360
        nisa *= 1 + r[k]
        toku *= 1 + r[k]
        wait *= 1 + c[k]
    B = nisa + toku - max(toku - cost, 0) * tax + wait
    toku, cost, nisa = 1640.0, 1640.0, 360.0
    for k in range(H):
        if k % 12 == 0 and 1 <= k // 12 < 5 and toku > 0:
            # 360万円の手取りが必要 → 売却額 x: x − (x × 含み益率) × tax = 360
            x = 360 / (1 - max(1 - cost / toku, 0) * tax)
            got = 360.0
            if x > toku:  # 特定口座の残りが足りない（大暴落時）
                x = toku
                got = x - max(x - cost, 0) * tax
            cost -= cost * (x / toku)
            toku -= x
            nisa += got
        nisa *= 1 + r[k]
        toku *= 1 + r[k]
    C = nisa + toku - max(toku - cost, 0) * tax
    return A, B, C


def cagr(level, months):
    return level ** (12 / months) - 1


def max_dd(path):
    path = np.asarray(path)
    peak = np.maximum.accumulate(path)
    return (path / peak - 1).min()
