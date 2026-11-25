"""Collect native LTR10 annotation segments >=200 bp across nine primates.

Implements the Figure 1e collection strategy using the available species-specific
UCSC RepeatMasker tracks. It does not claim that these tracks share the paper's
Dfam 2.0 / RepeatMasker 4.0.6 release. No reference-model realignment, boundary
correction, fragment stitching, orthology selection, or context-based gate occurs.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time

from Bio import SeqIO
from Bio.Seq import Seq
import numpy as np
import pysam
import yaml


def sha256(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(8<<20),b''):result.update(block)
    return result.hexdigest()


def sequence_hash(seq):
    return hashlib.sha256(seq.encode()).hexdigest()


def write_json(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def write_table(path,rows,fields):
    with Path(path).open('w') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields,delimiter='\t')
        writer.writeheader();writer.writerows(rows)


class AnnotationSegmentCurator:
    """Preserve annotation intervals, with only length and extractability gates."""

    def __init__(self,config):
        self.path=Path(config).resolve()
        self.config=yaml.safe_load(self.path.read_text())
        self.source=Path(self.config['sources']).resolve()
        self.output=Path(self.config['output']).resolve()
        self.output.mkdir(parents=True,exist_ok=True)
        self.members=set(self.config['members'])
        self.previous=defaultdict(lambda:{'accepted':False,'reasons':set()})
        old=Path(self.config['previous'])/'candidates.jsonl'
        if old.exists():
            with old.open() as handle:
                for line in handle:
                    row=json.loads(line)
                    for key in row['original_ids']:
                        self.previous[key]['accepted'] |= not row['exclusion_reasons']
                        self.previous[key]['reasons'].update(row['exclusion_reasons'])

    @staticmethod
    def parse_record(line,assembly,species):
        """UCSC rmsk uses 0-based, half-open genomic coordinates."""
        f=line.rstrip('\n').split('\t')
        if len(f)!=17:raise ValueError(f'Unexpected rmsk format: {assembly}')
        return {'assembly':assembly,'species':species,'chromosome':f[5],
                'start':int(f[6]),'end':int(f[7]),'strand':f[9],
                'subfamily':f[10],'repName':f[10],'repClass':f[11],'repFamily':f[12],
                'repeatmasker_id':f[16],'score':int(f[1]),
                'milli_divergence':int(f[2]),'milli_deletion':int(f[3]),'milli_insertion':int(f[4]),
                'reference_start_raw':f[13],'reference_end_raw':f[14],'reference_left_raw':f[15]}

    @staticmethod
    def original_id(row):
        return f"{row['assembly']}|{row['chromosome']}:{row['start']}-{row['end']}|{row['subfamily']}|{row['strand']}"

    def extract(self,row,genome):
        """Never infer absent bases or shift an annotated boundary."""
        reasons=[]
        if row['strand'] not in ['+','-']:reasons.append('invalid_strand')
        if row['start']<0 or row['end']<=row['start']:reasons.append('invalid_coordinates')
        if row['end']-row['start']<self.config['minimum_length']:reasons.append('shorter_than_200')
        if row['chromosome'] not in genome.references:
            reasons.append('reference_contig_unavailable')
        elif row['end']>genome.get_reference_length(row['chromosome']):
            reasons.append('coordinates_outside_contig')
        if reasons:return None,None,reasons
        sequence=genome.fetch(row['chromosome'],row['start'],row['end']).upper()
        if row['strand']=='-':sequence=str(Seq(sequence).reverse_complement())
        assert len(sequence)==row['end']-row['start']
        margin=self.config['context_bases']
        start=max(0,row['start']-margin)
        end=min(genome.get_reference_length(row['chromosome']),row['end']+margin)
        context=genome.fetch(row['chromosome'],start,end).upper()
        if row['strand']=='-':
            context=str(Seq(context).reverse_complement()); offset=end-row['end']
        else:offset=row['start']-start
        assert context[offset:offset+len(sequence)]==sequence
        flags=[]
        unknown=sum(b not in 'ACGT' for b in sequence)
        if unknown:flags.append('unknown_sequence_bases')
        if any(b not in 'ACGT' for b in context):flags.append('unknown_context_bases')
        if row['start']-start<margin or end-row['end']<margin:flags.append('short_context_at_contig_edge')
        if any(x in row['chromosome'].lower() for x in ['_alt','_hap','_fix']):flags.append('alternative_or_patch_contig')
        result={**row,'copy_id':f"{row['assembly']}|{row['chromosome']}:{row['start']}-{row['end']}|{row['strand']}",
                'homology_group':'LTR10','component':'annotated_LTR_segment',
                'sequence':sequence,'length':len(sequence),'sequence_sha256':sequence_hash(sequence),
                'unknown_base_count':unknown,'observed_base_count':len(sequence)-unknown,
                'flags':flags,'boundary_status':'original_annotation_not_terminally_validated',
                'eos_semantics':self.config['training_contract']['eos_meaning'],
                'library_release':'historical_species_annotation_release_not_recorded'}
        ctx={'sequence':context,'source_offset':offset,'start':start,'end':end,
             'strand':row['strand'],'full_acgt_context':not any(b not in 'ACGT' for b in context),
             'full_context_margin':row['start']-start>=margin and end-row['end']>=margin}
        return result,ctx,[]

    def one_assembly(self,item):
        assembly,species=item
        directory=self.source/assembly
        annotations=directory/'rmsk.txt.gz'
        # Verify the cached annotation source before relying on its download receipt.
        annotation_receipt=json.loads((directory/'rmsk.txt.gz.receipt.json').read_text())
        assert sha256(annotations)==annotation_receipt['sha256']
        records=[]
        with gzip.open(annotations,'rt') as handle:
            for line in handle:
                fields=line.split('\t')
                if fields[10] in self.members:
                    records.append(self.parse_record(line,assembly,species))
        accepted,contexts,excluded,duplicates={}, {}, [], []
        with pysam.FastaFile(str(directory/f'{assembly}.fa')) as genome:
            for row in records:
                result,context,reasons=self.extract(row,genome)
                original=self.original_id(row)
                if reasons:
                    excluded.append({'original_id':original,'length':row['end']-row['start'],
                                     'reasons':';'.join(reasons)})
                    continue
                cid=result['copy_id']
                if cid in accepted:
                    assert accepted[cid]['sequence']==result['sequence']
                    accepted[cid]['original_annotations'].append(row)
                    accepted[cid]['original_ids'].append(original)
                    duplicates.append({'copy_id':cid,'redundant_annotation_id':original})
                    continue
                result.update(original_annotations=[row],original_ids=[original])
                accepted[cid]=result;contexts[cid]=context
        # Independently verify every extracted sequence against the original
        # twoBit genome, not just against the intermediate FASTA used to extract it.
        with (directory/f'{assembly}.2bit').open('rb') as handle:
            packed=SeqIO.to_dict(SeqIO.parse(handle,'twobit'))
            for row in accepted.values():
                seq=str(packed[row['chromosome']].seq[row['start']:row['end']]).upper()
                if row['strand']=='-':seq=str(Seq(seq).reverse_complement())
                assert seq==row['sequence'],row['copy_id']
        for row in accepted.values():
            priors=[self.previous[key] for key in row['original_ids']]
            row['prior_v3_accepted_candidate']=any(x['accepted'] for x in priors)
            row['prior_v3_exclusion_reasons']=sorted(set().union(*(x['reasons'] for x in priors)))
            row['annotation_labels']=sorted({x['subfamily'] for x in row['original_annotations']})
            if len(row['annotation_labels'])>1:row['flags'].append('conflicting_annotation_labels')
        summary={'assembly':assembly,'species':species,'original_records':len(records),
                 'records_at_least_200':sum(r['end']-r['start']>=self.config['minimum_length'] for r in records),
                 'retained_segments':len(accepted),'redundant_records_collapsed':len(duplicates),
                 'segments_with_unknown_bases':sum(r['unknown_base_count']>0 for r in accepted.values()),
                 'alternative_or_patch_segments':sum('alternative_or_patch_contig' in r['flags'] for r in accepted.values()),
                 'no_accepted_v3_candidate':sum(not r['prior_v3_accepted_candidate'] for r in accepted.values()),
                 'native_twobit_verified':len(accepted)}
        provenance={'assembly':assembly,'annotation_source':annotation_receipt,
                    'genome_source':json.loads((directory/f'{assembly}.2bit.receipt.json').read_text()),
                    'fasta_index_sha256':sha256(directory/f'{assembly}.fa.fai'),
                    'extracted_sequences_independently_verified_against_twobit':True}
        print(f"{assembly}: {len(records)} annotation rows -> {len(accepted)} segments",flush=True)
        return list(accepted.values()),contexts,excluded,duplicates,summary,provenance

    def run(self):
        receipt=self.output/'receipt.json'
        signature={'configuration_sha256':sha256(self.path),'script_sha256':sha256(Path(__file__))}
        if receipt.exists():
            old=json.loads(receipt.read_text())
            assert old['signature']==signature,'Version the run when implementation or configuration changes'
            for p,h in old['outputs'].items():assert sha256(self.output/p)==h,p
            print(json.dumps(old['counts'],indent=2));return
        started=time.monotonic()
        with ThreadPoolExecutor(max_workers=self.config['workers']) as pool:
            runs=list(pool.map(self.one_assembly,self.config['assemblies'].items()))
        rows=sorted([row for run in runs for row in run[0]],key=lambda r:r['copy_id'])
        contexts={key:value for run in runs for key,value in run[1].items()}
        exclusions=[row for run in runs for row in run[2]]
        duplicates=[row for run in runs for row in run[3]]
        assert len({r['copy_id'] for r in rows})==len(rows)
        with (self.output/'copies.jsonl').open('w') as out,(self.output/'sequences.fa').open('w') as fa:
            for row in rows:
                out.write(json.dumps(row)+'\n')
                fa.write(f">{row['copy_id']}\n{row['sequence']}\n")
        write_json(self.output/'source_contexts.json',contexts)
        write_json(self.output/'source_manifest.json',[run[5] for run in runs])
        summaries=[run[4] for run in runs]
        write_table(self.output/'counts_by_species.tsv',summaries,list(summaries[0]))
        write_table(self.output/'exclusions.tsv',exclusions,['original_id','length','reasons'])
        write_table(self.output/'redundant_annotations.tsv',duplicates,['copy_id','redundant_annotation_id'])
        fields=['copy_id','assembly','species','chromosome','start','end','strand','subfamily','length','unknown_base_count','sequence_sha256','prior_v3_accepted_candidate']
        write_table(self.output/'segments.tsv',[{k:r[k] for k in fields} for r in rows],fields)
        # Identical strings at different locations remain separate examples.
        # This group is supplied for later split construction, never as a filter.
        groups=defaultdict(list)
        for row in rows:
            key=sequence_hash(min(row['sequence'],str(Seq(row['sequence']).reverse_complement())))
            groups[key].append(row['copy_id'])
        write_table(self.output/'exact_sequence_groups.tsv',[
            {'sequence_group':key,'copy_id':cid,'group_size':len(members)}
            for key,members in sorted(groups.items()) for cid in members],['sequence_group','copy_id','group_size'])
        counts={'original_annotation_records':sum(r['original_records'] for r in summaries),
                'records_at_least_200':sum(r['records_at_least_200'] for r in summaries),
                'retained_segments':len(rows),'excluded_annotation_records':len(exclusions),
                'duplicate_annotation_records_collapsed':len(duplicates),
                'minimum_length':min(r['length'] for r in rows),'maximum_length':max(r['length'] for r in rows),
                'length_quantiles':{str(q):float(np.quantile([r['length'] for r in rows],q)) for q in [.25,.5,.75,.95,.99]},
                'by_annotation_label':dict(Counter(r['subfamily'] for r in rows)),
                'flag_counts':dict(Counter(f for r in rows for f in r['flags'])),
                'exclusion_reasons':dict(Counter(f for r in exclusions for f in r['reasons'].split(';'))),
                'no_accepted_v3_candidate':sum(not r['prior_v3_accepted_candidate'] for r in rows),
                'exact_or_reverse_complement_sequence_groups':len(groups),
                'independently_verified_native_sequences':len(rows),
                'all_acgt_segments':sum(not r['unknown_base_count'] for r in rows)}
        write_json(self.output/'qc.json',counts)
        write_json(self.output/'training_contract.json',self.config['training_contract'])
        outputs={p.name:sha256(p) for p in sorted(self.output.iterdir()) if p.is_file() and p.name!='receipt.json'}
        write_json(receipt,{'status':'complete','signature':signature,'counts':counts,
                          'command':[sys.executable,*sys.argv],'elapsed_seconds':time.monotonic()-started,
                          'created_utc':datetime.now(timezone.utc).isoformat(),
                          'versions':{p:importlib.metadata.version(p) for p in ['biopython','pysam','numpy','PyYAML']},
                          'outputs':outputs})
        print(json.dumps(counts,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True)
    args=parser.parse_args()
    AnnotationSegmentCurator(args.config).run()
