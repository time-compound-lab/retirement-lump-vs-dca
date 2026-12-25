"""円の安全資産での検証（第5章・第6章6.5節）。

オルカン（MSCI ACWI 円建て・配当込み）と、円の安全資産（利回り一定：0%・0.5%・2%）で、
「一括（株100%）」「12か月・60か月分割（株100%が目標、待機資金は安全資産）」
「一括 株60・安全40」「一括 株50・安全50」（毎月リバランス）を、10年後の資産で比べる。
2% は 2026年11月募集の個人向け国債（変動10年 1.85%・固定5年 2.17%）に近い水準。
過去25年の円の金利は大半がほぼ0%だったので、2% は「これからの金利がこの水準なら」の仮定。
使い方: python3 analyze_yen.py（MSCI の指数が data/ に要る。data/README.md。結果は results/results_yen.txt）
"""
import numpy as np
from common import lump_vs_dca, msci

m = msci()
acwi = m.msci_acwi_jpy_net
ra = acwi.pct_change().dropna().values
H = 120
print(f"期間: {acwi.index[0]}〜{acwi.index[-1]}（10年後評価・開始月 {len(ra) - H + 1} 通り）")
for rate in (0.0, 0.005, 0.02):
    c = np.full(len(ra), (1 + rate) ** (1 / 12) - 1)
    rows = []
    base = lump_vs_dca(ra, c, 1, H)
    rows.append(("一括 株100%", base.lump.values))
    for N in (12, 60):
        d = lump_vs_dca(ra, c, N, H)
        rows.append((f"{N}か月分割", d.dca.values))
    for w in (0.8, 0.6, 0.5):
        d = lump_vs_dca(w * ra + (1 - w) * c, c, 1, H)
        rows.append((f"一括 株{int(w*100)}・安全{int(100-w*100)}", d.lump.values))
    print(f"\n[安全資産の利回り 年{rate:.1%}]  平均 / 中央値 / 下位5% / 最悪 / 元本割れ / 一括株100%に勝った割合")
    for name, x in rows:
        win = (x > base.lump.values).mean()
        print(f"  {name:14s} {x.mean():.2f} / {np.median(x):.2f} / {np.quantile(x, .05):.2f} / {x.min():.2f} / {(x < 1).mean():.1%} / {win:.1%}")


def path(r, c, N, s, H):
    """開始月 s から H か月の資産推移（元本1）。N=1 は一括。待機資金は c で運用"""
    units, cash, vals = 0.0, 1.0, [1.0]
    for k in range(H):
        if k < N:
            buy = cash / (N - k)
            cash -= buy
            units += buy
        units *= 1 + r[s + k]
        cash *= 1 + c[s + k]
        vals.append(units + cash)
    return np.array(vals)


def mdd(v):
    v = np.asarray(v)
    return (v / np.maximum.accumulate(v) - 1).min()


print("\n[資産全体の最大下落：最初の1年（下位5%）／2〜10年目（中央値・下位5%）。安全資産 年2%]")
c2 = np.full(len(ra), (1.02) ** (1 / 12) - 1)
for name, r_, N in (("一括 株100%", ra, 1), ("12か月分割", ra, 12), ("60か月分割", ra, 60),
                    ("一括 株60・安全40", 0.6 * ra + 0.4 * c2, 1), ("一括 株50・安全50", 0.5 * ra + 0.5 * c2, 1)):
    first, later = [], []
    for s in range(len(ra) - H + 1):
        p = path(r_, c2, N, s, H)
        first.append(mdd(p[:13]))
        later.append(mdd(p[12:]))
    first, later = np.array(first), np.array(later)
    print(f"  {name:14s} 最初の1年 {np.quantile(first, .05):.1%} ／ 2〜10年目 中央値 {np.median(later):.1%} 下位5% {np.quantile(later, .05):.1%}")

# 税引後（2%×(1−20.315%)≈1.5%）と、個人向け国債の換金の制約に合わせたリバランス
print("\n[安全資産 年1.5%（2%の税引後の目安）：リバランスの頻度を変える。10年後 平均 / 最悪 / 元本割れ]")
rate = 0.015
cm = (1 + rate) ** (1 / 12) - 1


def mix_value(w, s, every):
    eq, sf = w, 1 - w
    for k in range(H):
        eq *= 1 + ra[s + k]
        sf *= 1 + cm
        if every and (k + 1) % every == 0:
            tot = eq + sf
            eq, sf = w * tot, (1 - w) * tot
    return eq + sf


for w in (0.6, 0.5):
    for label, every in (("毎月", 1), ("年1回", 12), ("しない", 0)):
        x = np.array([mix_value(w, s, every) for s in range(len(ra) - H + 1)])
        print(f"  株{int(w*100)}・安全{int(100-w*100)} リバランス{label:4s} {x.mean():.2f} / {x.min():.3f} / {(x < 1).mean():.1%}")
