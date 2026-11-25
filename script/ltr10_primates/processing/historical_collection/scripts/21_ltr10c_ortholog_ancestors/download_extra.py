"""Download public, assembly-matched baboon/marmoset inputs for LTR10C orthology."""
from pathlib import Path
import sys,json,re,urllib.request,hashlib,gzip
from concurrent.futures import ThreadPoolExecutor
sys.dont_write_bytecode=True
OUT=Path(__file__).resolve().parent;ROOT=OUT.parent
sys.path.insert(0,str(ROOT/'13_ltr10_all_primates'))
import download_data as dd
dd.OUT=OUT
BASE='https://hgdownload.soe.ucsc.edu/goldenPath'
def get(url):
    with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'LTR10C-orthology-analysis/1.0'}),timeout=90) as r:return r.read()
def select():
    dest=OUT/'data/extra_assemblies.json'
    if dest.exists():return json.loads(dest.read_text())
    available=get(BASE+'/hg38/liftOver/').decode();selected=[];attempts=[]
    for species,prefix in [('papio_anubis','PapAnu'),('callithrix_jacchus','CalJac')]:
        matches=sorted(set(re.findall('hg38To('+prefix+r'[0-9]+)\.over.chain.gz',available)),key=lambda x:int(re.search(r'\d+',x).group()),reverse=True)
        for cap in matches:
            db=cap[0].lower()+cap[1:]
            urls=[BASE+f'/{db}/liftOver/{db}ToHg38.over.chain.gz',BASE+f'/{db}/database/rmsk.txt.gz',BASE+f'/{db}/bigZips/{db}.2bit']
            try:
                for url in urls:
                    with urllib.request.urlopen(urllib.request.Request(url,method='HEAD'),timeout=30) as r:assert r.status==200
                selected.append(dict(species=species,assembly=db));attempts.append(dict(assembly=db,status='selected'));break
            except Exception as e:attempts.append(dict(assembly=db,status='unavailable',error=str(e)))
        else:raise RuntimeError('No mutually supported assembly for '+species)
    catalog=json.loads(get('https://api.genome.ucsc.edu/list/ucscGenomes'))['ucscGenomes']
    for row in selected:row['ucsc_metadata']=catalog[row['assembly']]
    dest.write_text(json.dumps(selected,indent=2)+'\n');(OUT/'data/assembly_selection_audit.json').write_text(json.dumps(attempts,indent=2)+'\n');return selected
def download(row):
    db=row['assembly'];manifest=[]
    for source,target in [('hg38',db),(db,'hg38')]:
        name=source+'To'+target[0].upper()+target[1:]+'.over.chain.gz';url=BASE+f'/{source}/liftOver/{name}';p=OUT/'data'/name
        if not p.exists():
            data=get(url);assert gzip.decompress(data).startswith(b'chain ');p.write_bytes(data)
        manifest.append(dict(source=source,target=target,url=url,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),bytes=p.stat().st_size))
        print('CHAIN',source,target,flush=True)
    (OUT/'data'/f'{db}.chain_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    dd.annotation(row['species'],db)
    return db
if __name__=='__main__':
    rows=select();print('SELECTED',[(r['species'],r['assembly']) for r in rows],flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:print('COMPLETED',list(pool.map(download,rows)),flush=True)
