"""Collect every available named LTR10C interval; extend baboon independently."""
from pathlib import Path
import sys,json,gzip,hashlib
import pandas as pd
sys.dont_write_bytecode=True
OUT=Path(__file__).resolve().parent;ROOT=OUT.parent
sys.path.insert(0,str(ROOT/'13_ltr10_all_primates'))
import download_data as dd
dd.OUT=OUT

def main():
    allrows=[];seqs={};audit=[];inputs={}
    for source in ['13_ltr10_all_primates','21_ltr10c_ortholog_ancestors']:
        for p in sorted((ROOT/source/'data').glob('*.LTR10.rmsk.tsv')):
            db=p.name.split('.')[0]
            a=pd.read_csv(p,sep='\t')
            a=a[a.repName.eq('LTR10C') & ~a.alternative_haplotype & ~a.duplicate_annotation].copy()
            sp=a.species.iloc[0] if len(a) else {'calJac4':'callithrix_jacchus','micMur2':'microcebus_murinus'}.get(db,db)
            sf=p.with_name(f'{db}.sequences.json');cache=json.loads(sf.read_text())
            missing=a[~a.interval_id.isin(cache)].copy()
            if len(missing):
                print('FETCH',db,len(missing),flush=True)
                missing.to_csv(OUT/'tables'/f'{db}.additional_sequence_requests.tsv',sep='\t',index=False)
                dd.fetch_sequences(sp,db,missing)
                extra=json.loads((OUT/'data'/f'{db}.sequences.json').read_text())
                cache.update(extra)
            assert a.interval_id.isin(cache).all()
            for r in a.itertuples():
                s=cache[r.interval_id].upper();assert len(s)==r.genoEnd-r.genoStart
                assert r.interval_id not in seqs
                seqs[r.interval_id]=s
            allrows.append(a)
            audit.append(dict(assembly=db,species=sp,annotated_copies=len(a),newly_fetched=len(missing)))
            for f in [p,sf]:inputs[str(f)]=hashlib.sha256(f.read_bytes()).hexdigest()
    meta=pd.concat(allrows,ignore_index=True).sort_values(['assembly','genoName','genoStart']).reset_index(drop=True)
    meta['copy_id']=meta.interval_id;meta['length']=meta.genoEnd-meta.genoStart
    meta.to_csv(OUT/'tables/copy_inventory.tsv',sep='\t',index=False)
    pd.DataFrame(audit).to_csv(OUT/'tables/collection_audit.tsv',sep='\t',index=False)
    with gzip.open(OUT/'data/all_LTR10C_genomic_plus.fa.gz','wt') as h:
        for cid in meta.copy_id:h.write(f'>{cid}\n{seqs[cid]}\n')
    (OUT/'data/sequences.json').write_text(json.dumps(seqs)+'\n')
    (OUT/'collection_inputs.json').write_text(json.dumps(inputs,indent=2)+'\n')
    print('COLLECTED',len(meta),meta.assembly.nunique(),flush=True)
if __name__=='__main__':main()
