"""Audit existing inventories, scan extant sequences, and align the shared cohort."""
from pathlib import Path
import sys, os, json, gzip, shutil, subprocess, hashlib
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent.parent; OUT=Path(__file__).resolve().parent
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
sys.path.insert(0,str(ROOT/'13_ltr10_all_primates'))
from build_matrix import load_models, scanner, hits, rc, P53
sys.path.insert(0,str(ROOT/'20_ltr10_ortholog_evolution'))
from orthology import Chains, reciprocal
import numpy as np
import pandas as pd
from Bio import SeqIO
from concurrent.futures import ThreadPoolExecutor, as_completed
TEAD='TEAD1.H14CORE.2.S.C'
DBS=['hg38','panTro6','panPan2','gorGor4','ponAbe3','nomLeu3','rheMac10','macFas5','papAnu4','chlSab2','calJac4']
for d in ['tables','data','alignments','figures','logs']:(OUT/d).mkdir(exist_ok=True)

def main():
    ann=pd.read_csv(ROOT/'13_ltr10_all_primates/tables/all_LTR10_annotation_intervals.tsv',sep='\t')
    ann=ann[ann.sequence_retrieved&~ann.alternative_haplotype&~ann.duplicate_annotation].copy()
    ann['length']=ann.genoEnd-ann.genoStart
    maps=pd.read_csv(ROOT/'20_ltr10_ortholog_evolution/tables/mappings_panTro6.tsv.gz',sep='\t')
    links=pd.read_csv(ROOT/'20_ltr10_ortholog_evolution/tables/reciprocal_ortholog_links.tsv',sep='\t')
    chimp_links=links[links.assembly=='panTro6']
    accepted=set(chimp_links.human_copy_id)|set(chimp_links.other_copy_id)
    inv=ann[(ann.repName=='LTR10C')&ann.assembly.isin(['hg38','panTro6'])].copy()
    inv=inv.merge(maps.drop(columns=['source_subfamily','source_assembly']).rename(columns={'source_copy_id':'interval_id'}),on='interval_id',how='left',validate='one_to_one')
    inv['reciprocal_interval_link']=inv.interval_id.isin(accepted)
    inv['primary_length_eligible']=inv.length>250
    inv['audit_class']=np.where(inv.reciprocal_interval_link,'shared_annotated_locus','unresolved')
    # A shorter-flank sensitivity screen is evidence only, never an automatic insertion call.
    audit=[]
    for source,target in [('hg38','panTro6'),('panTro6','hg38')]:
        dest=OUT/'tables'/f'flank_audit_{source}.tsv'
        if dest.exists():audit.extend(pd.read_csv(dest,sep='\t').to_dict('records'));continue
        print('Chain audit',source,flush=True)
        fw=Chains(source,target);rv=Chains(target,source);records=[]
        for r in inv[(inv.assembly==source)&~inv.reciprocal_interval_link].itertuples():
            opts=[]
            for flank in [2000,500]:
                vals=[]
                for c,l,rr,a,b in fw.flanks(r.genoName,r.genoStart,r.genoEnd,flank):
                    back=reciprocal(c,l,rr,rv,r.genoStart,r.genoEnd,flank)
                    if len(back)==1:vals.append((c,l,rr,a,b))
                if len(vals)==1:
                    c,l,rr,a,b=vals[0];body=fw.map(c,r.genoStart,r.genoEnd)
                    cov=(body['covered']/r.length) if body else 0
                    opts.append(dict(interval_id=r.interval_id,assembly=source,length=r.length,flank_bp=flank,target_assembly=target,
                        target_chrom=c['qc'],target_start=a,target_end=b,target_span=b-a,mapping_strand=c['strand'],body_aligned_fraction=cov,
                        audit_evidence='shared_aligned_sequence' if cov>=.6 else 'candidate_empty_site' if b-a<=50 and cov<.1 else 'complex_or_unresolved_locus'))
                    break
            records.extend(opts or [dict(interval_id=r.interval_id,assembly=source,length=r.length,audit_evidence='unresolved_flanks')])
        pd.DataFrame(records).to_csv(dest,sep='\t',index=False);audit.extend(records)
        del fw,rv
    aud=pd.DataFrame(audit);aud.to_csv(OUT/'tables/unlinked_locus_audit.tsv',sep='\t',index=False)
    ad=aud.set_index('interval_id').audit_evidence
    inv.loc[~inv.reciprocal_interval_link,'audit_class']=inv.loc[~inv.reciprocal_interval_link,'interval_id'].map(ad)
    inv.to_csv(OUT/'tables/human_chimp_inventory.tsv',sep='\t',index=False)
    groups=pd.read_csv(ROOT/'21_ltr10c_ortholog_ancestors/tables/ortholog_groups.tsv',sep='\t')
    groups=groups[groups.human_length>250].copy();assert len(groups)==375
    md=pd.read_csv(ROOT/'21_ltr10c_ortholog_ancestors/tables/ortholog_copies.tsv',sep='\t')
    md=md[md.locus_id.isin(groups.locus_id)].copy()
    groups.to_csv(OUT/'tables/ortholog_groups.tsv',sep='\t',index=False)
    md.to_csv(OUT/'tables/ortholog_copies.tsv',sep='\t',index=False)
    seqs={}
    for db in DBS:
        path=ROOT/('21_ltr10c_ortholog_ancestors' if db in ['papAnu4','calJac4'] else '13_ltr10_all_primates')/'data'/f'{db}.sequences.json'
        if path.exists():seqs.update(json.loads(path.read_text()))
    models=load_models([P53,TEAD]);sc=scanner([P53,TEAD],models)
    scanmeta=pd.concat([md,inv],ignore_index=True).drop_duplicates('interval_id').copy()
    allhits=[];allpairs=[];calls=[];oriented={}
    for r in scanmeta.itertuples():
        seq=seqs[r.interval_id].upper();seq=rc(seq) if r.strand=='-' else seq
        oriented[r.interval_id]=seq;hh=[];pairs=[]
        for strand,ss in [('+',seq),('-',rc(seq))]:
            found,_=hits(ss,sc,[P53,TEAD],models)
            for motif,(starts,scores) in found.items():
                for start,score in zip(starts,scores):
                    off=int(start) if strand=='+' else len(seq)-int(start)-models[motif]['width']
                    hh.append(dict(interval_id=r.interval_id,motif=motif,strand=strand,start=off,score=float(score),word=ss[start:start+models[motif]['width']]))
            ps,psc=found[P53];ts,tsc=found[TEAD]
            delta=ts[:,None]+models[TEAD]['center']-ps[None,:]-models[P53]['center']
            ti,pi=np.where((delta>=80)&(delta<=85))
            for t,p in zip(ti,pi):
                pairs.append(dict(interval_id=r.interval_id,strand=strand,p53_start=int(ps[p]) if strand=='+' else len(seq)-int(ps[p])-models[P53]['width'],
                    tead_start=int(ts[t]) if strand=='+' else len(seq)-int(ts[t])-models[TEAD]['width'],distance=int(delta[t,p]),p53_score=float(psc[p]),tead_score=float(tsc[t])))
        unknown=sum(c not in 'ACGT' for c in seq)
        calls.append(dict(interval_id=r.interval_id,length=len(seq),ambiguous_bases=unknown,gc=(seq.count('G')+seq.count('C'))/max(1,len(seq)-unknown),
             p53_hits=sum(h['motif']==P53 for h in hh),tead_hits=sum(h['motif']==TEAD for h in hh),grammar_pairs=len(pairs),grammar='present' if pairs else 'unknown' if unknown else 'absent_observed_interval'))
        allhits.extend(hh);allpairs.extend(pairs)
    calls=pd.DataFrame(calls);calls.to_csv(OUT/'tables/sequence_calls.tsv',sep='\t',index=False)
    pd.DataFrame(allhits).to_csv(OUT/'tables/motif_hits.tsv.gz',sep='\t',index=False)
    pd.DataFrame(allpairs).to_csv(OUT/'tables/grammar_pairs.tsv.gz',sep='\t',index=False)
    with gzip.open(OUT/'data/sequences.LTR_oriented.fa.gz','wt') as f:
        for k,v in oriented.items():f.write('>'+k+'\n'+v+'\n')
    old=pd.read_csv(ROOT/'15_ltr10_sequence_pca/tables/copy_metadata.tsv',sep='\t').set_index('copy_id')
    check=calls[calls.interval_id.isin(old.index)].set_index('interval_id')
    assert np.array_equal(check.grammar.eq('present'),old.loc[check.index].grammar.eq('present'))
    assert np.array_equal(check.p53_hits,old.loc[check.index].p53_hit_count)
    mafft=ROOT/'22_ltr10c_paired_mafft/tools/mafft-linux64/mafft.bat'
    def align(locus):
        dest=OUT/'alignments'/locus;dest.mkdir(exist_ok=True)
        src=ROOT/'21_ltr10c_ortholog_ancestors/reconstructions'/locus/'input.fa'
        shutil.copyfile(src,dest/'input.fa')
        if not (dest/'mafft.fa').exists():
            with (dest/'mafft.tmp').open('w') as f,(dest/'mafft.log').open('w') as err:
                subprocess.run([str(mafft),'--localpair','--maxiterate','1000','--thread','1',str(dest/'input.fa')],stdout=f,stderr=err,check=True)
            (dest/'mafft.tmp').replace(dest/'mafft.fa')
        a={r.id:str(r.seq).upper() for r in SeqIO.parse(dest/'mafft.fa','fasta')}
        inp={r.id:str(r.seq).upper() for r in SeqIO.parse(src,'fasta')}
        assert set(a)==set(inp) and len(set(map(len,a.values())))==1
        assert all(a[k].replace('-','')==v for k,v in inp.items())
        return locus
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs=[ex.submit(align,l) for l in groups.locus_id]
        for i,f in enumerate(as_completed(futs),1):
            f.result()
            if i%50==0:print('MAFFT completed',i,flush=True)
    summary=dict(inventory=inv.groupby(['assembly','primary_length_eligible','audit_class']).size().rename('n').reset_index().to_dict('records'),
        shared_groups=len(groups),shared_sequences=len(md),sequence_calls=len(calls),prior_calls_reproduced=len(check),
        candidate_empty_sites=int((inv.audit_class=='candidate_empty_site').sum()),alignment_validation='all extant sequences recovered exactly; all groups aligned with MAFFT')
    (OUT/'preparation_summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
