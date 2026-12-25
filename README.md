# 『退職金 一括投資 vs 分割投資 徹底比較』の計算プログラム

100年のデータで決着をつける「2,000万円」の入れ方

Time & Compound Lab の本『退職金 一括投資 vs 分割投資 徹底比較』（Time & Compound Lab 投資リサーチ班）の計算に使ったプログラムと、その結果です。過去のデータでの計算で、将来の予想でも、特定の金融商品の勧めでもありません。

## 手に入れ方

- 緑の「Code」ボタン →「Download ZIP」で、まとめて手に入ります。
- git を使うなら：`git clone https://github.com/time-compound-lab/retirement-lump-vs-dca.git`

## 動かし方

必要なもの：Python 3.9 以上と numpy・pandas・xlrd（3.9 と 3.12 で全部動かして確かめました）。はじめに get_data.py が、公開元からデータを取ります

例：

```
python3 -m pip install numpy pandas xlrd
python3 get_data.py
python3 my_case.py 1300 12
```

## フォルダ

`my_case.py` に、運用に回す金額（万円）と分割の月数を渡すと、100年の米国株に当てはめた10年後が出ます（第3章・第6章と同じ計算）。`analyze.py` は本の数字の計算（第1〜10章）、`analyze_yen.py` は円の預金や国債で守った場合（第5章・第6章6.5節）、`common.py` は、どれもが使う計算の中心です。`results/` は本に使った結果で、`start_months.csv` は1,083通りの開始月ごとの、一括（lump）と12か月分割（dca）の10年後の倍率です。データは配っていません。`get_data.py` が公開元から `data/` に取ります。MSCI の指数だけは権利があるため取れず、オルカンの計算は飛ばします（`data/README.md`）。

## 使ってよい範囲

MIT ライセンスです。自由に写し、直し、使ってください。
