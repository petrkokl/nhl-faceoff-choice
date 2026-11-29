"""Fetch public season extracts and NHL bios; verify release hashes when provided."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib,json,subprocess,sys,shutil
ROOT=Path(__file__).resolve().parent
CACHE=Path('/tmp/nhl-faceoff-pilot')
YEARS=tuple(range(2014,2024))
def dl(url,path):
    tmp=path.with_suffix('.tmp')
    subprocess.run(['curl','-fsSL','--retry','3','--max-time','180',url,'-o',str(tmp)],check=True)
    tmp.replace(path)
def run():
    CACHE.mkdir(exist_ok=True)
    p=CACHE/'release.json'
    if not p.exists():dl('https://api.github.com/repos/sportsdataverse/sportsdataverse-data/releases/tags/nhl_pbp_lite',p)
    assets={a['name']:a for a in json.loads(p.read_text())['assets']}
    snapshot=ROOT/'sources.json'
    pinned={r['name']:r['sha256'] for r in json.loads(snapshot.read_text())} if snapshot.exists() else {}
    def season(y):
        name=f'play_by_play_lite_{y}.parquet';a=assets[name];out=CACHE/f'pbp-{y}.parquet'
        old=Path(f'/tmp/findpaper-icefaceoffs-{y}.parquet')
        if not out.exists() and old.exists():shutil.copyfile(old,out)
        if not out.exists() or out.stat().st_size!=a['size']:dl(a['browser_download_url'],out)
        h=hashlib.sha256(out.read_bytes()).hexdigest()
        assert out.stat().st_size==a['size'] and (not a.get('digest') or a['digest']=='sha256:'+h)
        if name in pinned and h!=pinned[name]:raise ValueError(f'Release differs from analyzed snapshot: {name}')
        print('ready',y,flush=True)
        return dict(year=y,name=name,sha256=h,url=a['browser_download_url'])
    with ThreadPoolExecutor(5) as pool: result=list(pool.map(season,YEARS))
    (ROOT/'sources.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':run()
