"""計算に使うデータを、公開元から data/ に取ってくる。

使い方: python3 get_data.py
取るもの: 米国株と短期国債（Kenneth R. French）、CAPE・物価・10年国債（Robert J. Shiller）、
          米国10年国債の利回りと日経平均（FRED）。
MSCI の指数は、会社に権利があるので取りに行かない（data/README.md）。
"""
import io
import pathlib
import re
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

DATA = pathlib.Path(__file__).parent / "data"
FRENCH = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_CSV.zip"
SHILLER = "https://shillerdata.com/"
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id="


def get(url):
    with urllib.request.urlopen(url, timeout=30) as r:
        return r.read()


def french():
    z = zipfile.ZipFile(io.BytesIO(get(FRENCH)))
    return z.read(z.namelist()[0])


def shiller():
    # ファイルの場所は更新のたびに変わるので、ページの中のリンクから探す
    page = get(SHILLER).decode("utf-8", "ignore")
    m = re.search(r"(?:https?:)?//[^\"'\\\s<>]*/ie_data\.xls[^\"'\\\s<>]*", page)
    if not m:
        raise ValueError("ページの中に ie_data.xls のリンクが見つかりません")
    return get(re.sub(r"^(?:https?:)?//", "https://", m.group(0)))


JOBS = (
    ("F-F_Research_Data_Factors.csv", french, FRENCH),
    ("ie_data.xls", shiller, SHILLER),
    ("GS10.csv", lambda: get(FRED + "GS10"), FRED + "GS10"),
    ("nikkei225.csv", lambda: get(FRED + "NIKKEI225"), FRED + "NIKKEI225"),
)


def fetch(item):
    name, job, url = item
    try:
        body = job()
        (DATA / name).write_bytes(body)
        return True, f"取れました: data/{name}（{len(body):,} バイト）"
    except Exception as e:  # つながらない・場所が変わった
        return False, (f"取れません: {name}（{e}）\n  ブラウザーで {url} を開いて落とし、data/{name} の名前で置いてください。"
                       "（zip なら、開いた中の CSV を置く）")


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    with ThreadPoolExecutor() as ex:
        results = list(ex.map(fetch, JOBS))
    for _, message in results:
        print(message)
    sys.exit(0 if all(ok for ok, _ in results) else 1)
