"""自分の金額と分割の月数で、一括と分割を100年の米国株に当てはめる（第3章・第6章と同じ計算）。

使い方: python3 my_case.py 金額（万円） 分割の月数
例:     python3 my_case.py 1300 12
金額は、生活の備えなどを除いた、運用に回すお金。先に get_data.py を動かす。
過去の米国株（ドル建て、税金・手数料・為替は考えない）での結果で、予想ではない。
"""
import sys

from common import french_monthly, lump_vs_dca, us_bonds

args = [a for a in sys.argv[1:] if not a.startswith("--")]
try:
    money, n = float(args[0]), int(args[1])
except (IndexError, ValueError):
    sys.exit("使い方: python3 my_case.py 金額（万円） 分割の月数　例: python3 my_case.py 1300 12")
if money <= 0 or not 2 <= n <= 120:
    sys.exit("金額は0より大きい数、分割の月数は2〜120で入れてください。")

f = french_monthly()
bonds = us_bonds()
idx = f.index.intersection(bonds.index)
f, bonds = f.loc[idx], bonds.loc[idx]
d = lump_vs_dca(f.stock, f.cash, n, 120)
mix = lump_vs_dca(0.6 * f.stock + 0.4 * bonds, f.cash, 2, 120).lump
start = idx[d.s]

print(f"{money:,.0f}万円を、{start[0]}〜{start[-1]} の {len(d):,} 通りの月に始めた場合の、10年後")
print(f"一括が{n}か月分割に勝った割合: {(d.lump > d.dca).mean():.1%}")
print(f"10年後の平均の差（一括と比べた分割）: {d.dca.mean() / d.lump.mean() - 1:+.1%}")
for name, x in (("一括（株100%）", d.lump), (f"{n}か月分割（株100%）", d.dca), ("一括（株60%・債券40%）", mix)):
    print(f"\n{name}\n  平均 {x.mean() * money:,.0f}万円 / 中央値 {x.median() * money:,.0f}万円 / 下位5% {x.quantile(.05) * money:,.0f}万円"
          f"\n  最悪 {x.min() * money:,.0f}万円（{start[x.idxmin()]} 開始） / 元本割れ {(x < 1).mean():.1%}")
