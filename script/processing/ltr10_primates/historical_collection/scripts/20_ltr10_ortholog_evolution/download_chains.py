"""Download assembly-matched reciprocal UCSC chains; no assembly conversion guesses."""
from pathlib import Path
import urllib.request, json, hashlib, gzip, time
from concurrent.futures import ThreadPoolExecutor
OUT=Path(__file__).resolve().parent
DBS=['panTro6','panPan2','gorGor4','ponAbe3','nomLeu3','rheMac10','macFas5','chlSab2']
def fetch(pair):
    source,target=pair
    name=source+'To'+target[0].upper()+target[1:]+'.over.chain.gz'
    p=OUT/'data'/name
    url=f'https://hgdownload.soe.ucsc.edu/goldenPath/{source}/liftOver/{name}'
    for trial in range(3):
        try:
            if not p.exists():
                with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'LTR10-orthology/1.0'}),timeout=90) as r:data=r.read()
                assert gzip.decompress(data).startswith(b'chain ')
                p.write_bytes(data)
            data=p.read_bytes()
            result=dict(source=source,target=target,url=url,path=str(p),bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),status='downloaded')
            print(source,target,len(data),flush=True);return result
        except Exception as e:
            if trial==2:return dict(source=source,target=target,url=url,status='unavailable',error=str(e))
            time.sleep(1+trial)
def main():
    pairs=[pair for db in DBS for pair in [('hg38',db),(db,'hg38')]]
    with ThreadPoolExecutor(max_workers=4) as pool:results=list(pool.map(fetch,pairs))
    (OUT/'data/chain_manifest.json').write_text(json.dumps(results,indent=2)+'\n')
    print('AVAILABLE',sum(x['status']=='downloaded' for x in results),'of',len(results),flush=True)
if __name__=='__main__':main()
