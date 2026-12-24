"""Download annual listings and source workbooks to the local cache."""
import re, subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
cache=Path('raw')
cache.mkdir(exist_ok=True)
def download(url,path):
    if path.suffix!='.html' and path.exists() and path.stat().st_size>5000: return
    p=path.with_suffix('.tmp')
    subprocess.run(['curl','--http1.1','-fsSL','--max-time','32','--retry','1',url,'-o',str(p)],check=True)
    if p.stat().st_size<5000: raise ValueError(url)
    p.replace(path)
def year(y):
    p=cache/f'{y}.html'
    download(f'https://stat.gov.kz/ru/industries/economy/prices/spreadsheets/?name=19060&year={y}',p)
    ids=sorted(set(re.findall(r'/api/iblock/element/(\d+)/file/ru/',p.read_text())))
    print(y,len(ids),flush=True)
    return ids
def workbook(i):
    try: download(f'https://stat.gov.kz/api/iblock/element/{i}/file/ru/',cache/i)
    except Exception as ex: print('Skipped',i,ex)
if __name__=='__main__':
    with ThreadPoolExecutor(5) as pool:
        ids=sum(pool.map(year,[2026,2025,2024,2023]),[])
        list(pool.map(workbook,dict.fromkeys(ids)))
