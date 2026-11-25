#!/usr/bin/env python3
"""Fetch all named primate LTR10 RepeatMasker intervals and their genome DNA.

Uses UCSC bulk downloads, with byte ranges for 2bit sequence extraction.
Writes exclusively below this analysis directory; no upstream modifications.
"""
from pathlib import Path
import concurrent.futures as cf
import datetime
import gzip
import hashlib
import io
import json
import struct
import time
import urllib.request
import numpy as np
import pandas as pd
import pysam

OUT=Path(__file__).resolve().parent
NAMES={'LTR10'+s for s in ['A','B','B1','B2','C','D','E','F','G']}
GENOMES={
    'homo_sapiens':'hg38','pan_troglodytes':'panTro6','pan_paniscus':'panPan2',
    'gorilla_gorilla':'gorGor4','pongo_abelii':'ponAbe3','nomascus_leucogenys':'nomLeu3',
    'macaca_mulatta':'rheMac10','macaca_fascicularis':'macFas5',
    'chlorocebus_sabaeus':'chlSab2','microcebus_murinus':'micMur2'}
SERVER='https://hgdownload.soe.ucsc.edu/goldenPath'
COLS=['bin','swScore','milliDiv','milliDel','milliIns','genoName','genoStart','genoEnd','genoLeft','strand','repName','repClass','repFamily','repStart','repEnd','repLeft','id']

def get(url,start=None,end=None):
    headers={'User-Agent':'LTR10-comparative-sequence-analysis/1.0'}
    if start is not None:headers['Range']=f'bytes={start}-{end-1}'
    for retry in range(5):
        try:
            r=urllib.request.urlopen(urllib.request.Request(url,headers=headers),timeout=90)
            if start is not None:
                if r.status!=206:raise RuntimeError(f'Range request not honored: {url} {r.status}')
                content_range=r.headers.get('Content-Range','')
                if not content_range.startswith(f'bytes {start}-'):raise RuntimeError(f'Incorrect byte range {content_range}')
            data=r.read()
            if start is not None and len(data)!=end-start:raise RuntimeError(f'Incomplete range {len(data)} vs {end-start}')
            return data,dict(r.headers)
        except Exception:
            if retry==4:raise
            time.sleep(2**retry)

def annotation(species,db):
    dest=OUT/'data'/f'{db}.LTR10.rmsk.tsv'
    if dest.exists():
        d=pd.read_csv(dest,sep='\t')
        d['alternative_haplotype']=d.genoName.str.contains(r'_alt|_hap|_fix',regex=True)
        d.to_csv(dest,sep='\t',index=False)
        return d
    url=f'{SERVER}/{db}/database/rmsk.txt.gz'
    print('ANNOTATION',species,db,flush=True)
    payload,headers=get(url)
    found=[];total=0
    with gzip.open(io.BytesIO(payload),'rt') as h:
        for line in h:
            a=line.rstrip('\n').split('\t');total+=1
            if len(a)==17 and a[10] in NAMES:found.append(a)
    d=pd.DataFrame(found,columns=COLS)
    for col in ['genoStart','genoEnd','milliDiv','milliDel','milliIns','swScore','id']:d[col]=pd.to_numeric(d[col])
    d['species']=species;d['assembly']=db
    d['alternative_haplotype']=d.genoName.str.contains(r'_alt|_hap|_fix',regex=True)
    d['interval_id']=db+'|'+d.genoName+':'+d.genoStart.astype(str)+'-'+d.genoEnd.astype(str)+'|'+d.repName+'|'+d.strand
    d['duplicate_annotation']=d.interval_id.duplicated()
    d.to_csv(dest,sep='\t',index=False)
    receipt={'source_url':url,'retrieved_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
             'source_compressed_sha256':hashlib.sha256(payload).hexdigest(),'source_bytes':len(payload),'total_repeatmasker_rows':total,'LTR10_rows':len(d),
             'headers':headers,'species':species,'assembly':db}
    (OUT/'data'/f'{db}.annotation_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('ANNOTATION DONE',db,len(d),'LTR10 intervals;',total,'total annotation rows',flush=True)
    return d

class RemoteTwoBit:
    def __init__(self,db):
        self.db=db;self.url=f'{SERVER}/{db}/bigZips/{db}.2bit'
        prefix,self.headers=get(self.url,0,1_048_576)
        if struct.unpack('>I',prefix[:4])[0]==0x1A412743:self.endian='>'
        elif struct.unpack('<I',prefix[:4])[0]==0x1A412743:self.endian='<'
        else:raise ValueError('Not a 2bit file')
        version,count,reserved=struct.unpack(self.endian+'III',prefix[4:16])
        assert version==0 and reserved==0
        p=16;self.index={};self.info={}
        for _ in range(count):
            if p+260>len(prefix):prefix,_=get(self.url,0,len(prefix)*2)
            n=prefix[p];p+=1;name=prefix[p:p+n].decode();p+=n
            offset=struct.unpack(self.endian+'I',prefix[p:p+4])[0];p+=4
            self.index[name]=offset
        self.prefix_sha256=hashlib.sha256(prefix).hexdigest()

    def chrom_info(self,chrom):
        offset=self.index[chrom]
        # Read only N-block metadata; masking is intentionally ignored (uppercase DNA).
        header,_=get(self.url,offset,offset+8)
        size,n=struct.unpack(self.endian+'II',header)
        data,_=get(self.url,offset+8,offset+8+8*n+4)
        v=np.frombuffer(data,dtype=self.endian+'u4').astype(np.int64)
        starts=v[:n];lengths=v[n:2*n];mask_count=int(v[-1])
        packed_start=offset+16+8*n+8*mask_count
        return {'size':size,'n_starts':starts,'n_sizes':lengths,'packed_start':packed_start}

def fetch_sequences(species,db,d):
    records_path=OUT/'data'/f'{db}.sequences.json'
    if records_path.exists():return
    use=d[~d.alternative_haplotype & ~d.duplicate_annotation].copy()
    if not len(use):
        records_path.write_text('{}\n');return
    local_sequences={}
    local_fasta=OUT.parent/'data/reference/hg38.primary_chr1_22_X.fa'
    if db=='hg38':
        fa=pysam.FastaFile(str(local_fasta))
        for r in use[use.genoName.isin(fa.references)].itertuples():
            local_sequences[r.interval_id]=fa.fetch(r.genoName,r.genoStart,r.genoEnd).upper()
        fa.close()
    remote_use=use[~use.interval_id.isin(local_sequences)]
    tb=RemoteTwoBit(db)
    missing=sorted(set(remote_use.genoName)-set(tb.index))
    assert not missing,(db,missing)
    with cf.ThreadPoolExecutor(max_workers=4) as ex:
        info=dict(zip(sorted(remote_use.genoName.unique()),ex.map(tb.chrom_info,sorted(remote_use.genoName.unique()))))
    jobs=[]
    # Combine nearby packed-byte requests; only extracted LTR sequences are saved.
    for chrom,g in remote_use.groupby('genoName'):
        ci=info[chrom];current=[];left=right=None
        for r in g.sort_values('genoStart').to_dict('records'):
            a=int(r['genoStart'])//4;b=(int(r['genoEnd'])+3)//4
            assert 0<=r['genoStart']<r['genoEnd']<=ci['size']
            if current and a-right>131072:
                jobs.append((chrom,left,right,current));current=[]
            if not current:left=a;right=b
            else:right=max(right,b)
            current.append(r)
        if current:jobs.append((chrom,left,right,current))
    print('SEQUENCE',db,len(use),'intervals;',len(jobs),'range requests',flush=True)
    chunkdir=OUT/'data'/f'{db}_sequence_chunks';chunkdir.mkdir(exist_ok=True)
    def worker(item):
        j,(chrom,a,b,rows)=item
        cached=chunkdir/f'{j:05d}.json'
        if cached.exists():return json.loads(cached.read_text())
        ci=info[chrom];start=ci['packed_start']+a;end=ci['packed_start']+b
        packed,headers=get(tb.url,start,end)
        byte=np.frombuffer(packed,dtype=np.uint8)
        codes=((byte[:,None]>>np.array([6,4,2,0],dtype=np.uint8))&3).ravel()
        ascii_seq=np.frombuffer(b'TCAG',dtype=np.uint8)[codes]
        results={}
        for r in rows:
            lo=int(r['genoStart']);hi=int(r['genoEnd'])
            seq=ascii_seq[lo-a*4:hi-a*4].copy()
            hit=(ci['n_starts']<hi)&(ci['n_starts']+ci['n_sizes']>lo)
            for ns,nl in zip(ci['n_starts'][hit],ci['n_sizes'][hit]):seq[max(0,ns-lo):min(hi,ns+nl)-lo]=ord('N')
            text=seq.tobytes().decode();assert len(text)==hi-lo
            results[r['interval_id']]=text
        result={'records':results,'range_start':start,'range_end':end,'range_sha256':hashlib.sha256(packed).hexdigest(),'bytes':len(packed)}
        cached.write_text(json.dumps(result)+'\n')
        return result
    allseq=dict(local_sequences);receipts=[]
    with cf.ThreadPoolExecutor(max_workers=6) as ex:
        futures=[ex.submit(worker,item) for item in enumerate(jobs)]
        for k,fut in enumerate(cf.as_completed(futures)):
            result=fut.result();allseq.update(result['records']);receipts.append({k:v for k,v in result.items() if k!='records'})
            if (k+1)%100==0:print('SEQUENCE PROGRESS',db,k+1,'/',len(jobs),flush=True)
    assert len(allseq)==len(use)
    # Independently validate two coordinates using UCSC's sequence API.
    validation=[]
    for r in use.sort_values('interval_id').iloc[[0,-1]].to_dict('records'):
        time.sleep(1.1)
        url=f'https://api.genome.ucsc.edu/getData/sequence?genome={db};chrom={r["genoName"]};start={r["genoStart"]};end={r["genoEnd"]}'
        data,_=get(url);answer=json.loads(data)
        assert answer['dna'].upper()==allseq[r['interval_id']],r['interval_id']
        validation.append({'interval_id':r['interval_id'],'url':url,'matches_api':True})
    records_path.write_text(json.dumps(allseq)+'\n')
    (OUT/'data'/f'{db}.sequence_receipt.json').write_text(json.dumps({'source_url':tb.url,'headers':tb.headers,'prefix_sha256':tb.prefix_sha256,
        'intervals':len(allseq),'local_hg38_intervals':len(local_sequences),'local_hg38_source':str(local_fasta) if local_sequences else None,'range_requests':len(jobs),'bytes_retrieved':sum(x['bytes'] for x in receipts),'range_hashes':receipts,'independent_API_checks':validation},indent=2)+'\n')
    print('SEQUENCE DONE',db,len(allseq),flush=True)

def main():
    (OUT/'data').mkdir(parents=True,exist_ok=True)
    metadata,_=get('https://api.genome.ucsc.edu/list/ucscGenomes')
    catalog=json.loads(metadata)['ucscGenomes']
    (OUT/'data/assembly_metadata.json').write_text(json.dumps({db:catalog[db] for db in GENOMES.values()},indent=2)+'\n')
    annotations={};errors={}
    with cf.ThreadPoolExecutor(max_workers=3) as ex:
        futures={ex.submit(annotation,sp,db):(sp,db) for sp,db in GENOMES.items()}
        for fut in cf.as_completed(futures):
            sp,db=futures[fut]
            try:annotations[db]=fut.result()
            except Exception as e:errors[db]=repr(e);print('ANNOTATION FAILED',db,repr(e),flush=True)
    # Bound requests across genomes by processing genomes sequentially, six workers per genome.
    for sp,db in GENOMES.items():
        if db not in annotations:continue
        try:fetch_sequences(sp,db,annotations[db])
        except Exception as e:errors[db]=repr(e);print('SEQUENCE FAILED',db,repr(e),flush=True)
    (OUT/'data/download_errors.json').write_text(json.dumps(errors,indent=2)+'\n')
    print('FINISHED',json.dumps(errors),flush=True)
    if errors:raise SystemExit(1)

if __name__=='__main__':main()
