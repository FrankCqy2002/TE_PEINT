#!/usr/bin/env python3
"""Cache public Ensembl comparative alignments for the LTR10C/TEAD pilot."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import urllib.request
import urllib.error

import pandas as pd

OUT = Path(__file__).resolve().parents[1]
SERVER = 'https://rest.ensembl.org'

def get(endpoint, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return json.loads(path.read_text())
    url = SERVER + endpoint
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={'Accept':'application/json', 'User-Agent':'LTR-TEAD-comparative-pilot/1.0'})
            with urllib.request.urlopen(req, timeout=60) as r:
                raw = r.read()
                headers = dict(r.headers.items())
            result = json.loads(raw)
            path.write_bytes(raw)
            path.with_suffix('.metadata.json').write_text(json.dumps(dict(url=url,
                retrieved_utc=datetime.now(timezone.utc).isoformat(), sha256=hashlib.sha256(raw).hexdigest(),
                bytes=len(raw), response_headers=headers),indent=2)+'\n')
            return result
        except Exception as e:
            if isinstance(e,urllib.error.HTTPError):
                body=e.read().decode(errors='replace')
                path.with_suffix('.error.json').write_text(json.dumps(dict(url=url,attempt=attempt+1,error=str(e),body=body),indent=2)+'\n')
            if attempt == 3: raise
            time.sleep(min(12,2**attempt))

def fetch(row):
    region = f'{row.chrom.removeprefix("chr")}:{int(row.start)-150+1}-{int(row.end)+150}:1'
    endpoint = f'/alignment/region/homo_sapiens/{region}?species_set_group=primates;method=EPO;aligned=1;content-type=application/json'
    result = get(endpoint,OUT/'data/raw/alignments'/f'{row.locus_id}.json')
    return row.locus_id, len(result)

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['probe','fetch','metadata']);p.add_argument('--workers',type=int,default=3)
    args=p.parse_args()
    if args.stage=='metadata':
        species=get('/info/compara/species_sets/EPO?content-type=application/json',OUT/'data/raw/epo_species_sets.json')
        names=next(x['species_set'] for x in species if x.get('species_set_group')=='primates')
        for name in names:
            data=get(f'/info/assembly/{name}?content-type=application/json',OUT/'data/raw/assemblies'/f'{name}.json')
            print(name,data.get('assembly_name'),flush=True)
        return
    if args.stage=='probe':
        get('/info/data?content-type=application/json',OUT/'data/raw/ensembl_release.json')
        get('/info/compara/species_sets/EPO?content-type=application/json',OUT/'data/raw/epo_species_sets.json')
        result=get('/alignment/region/homo_sapiens/1:4826612-4827499:1?species_set_group=primates;method=EPO;aligned=1;content-type=application/json',OUT/'data/raw/probe.json')
        print('blocks',len(result))
        for block in result:
            print('block keys',list(block))
            for a in block.get('alignments',[]):
                print({k:v for k,v in a.items() if k!='seq'},'length',len(a.get('seq','')))
            if 'tree' in block:print('tree',block['tree'])
        return
    rows=list(pd.read_csv(OUT/'tables/pilot_loci.tsv',sep='\t').itertuples())
    errors=[]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending={pool.submit(fetch,r):r.locus_id for r in rows}
        for i,f in enumerate(as_completed(pending),1):
            try: locus,n=f.result();print(f'{i}/{len(rows)} {locus}: {n} alignment blocks',flush=True)
            except Exception as e:errors.append(dict(locus_id=pending[f],error=str(e)));print('ERROR',errors[-1],flush=True)
    (OUT/'data/raw/download_errors.json').write_text(json.dumps(errors,indent=2)+'\n')
    if errors:raise RuntimeError(f'{len(errors)} downloads failed')

if __name__=='__main__':main()
