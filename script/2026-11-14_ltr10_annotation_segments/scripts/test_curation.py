"""Check permissive admission and native-strand extraction on known DNA."""
import importlib.util
from pathlib import Path

from Bio.Seq import Seq
import pysam
import pytest

ROOT=Path(__file__).resolve().parents[3]
SCRIPT=ROOT/'data/ltr10_evolution/processing/2026-11-14_annotation_min200/scripts/curate.py'
spec=importlib.util.spec_from_file_location('annotation_curation',SCRIPT)
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.fixture
def fixture(tmp_path):
    dna='ACGTTGCA'*100+'NNNN'+'GATTACA'*100
    path=tmp_path/'genome.fa'
    path.write_text('>chr1\n'+dna+'\n')
    pysam.faidx(str(path))
    curator=module.AnnotationSegmentCurator.__new__(module.AnnotationSegmentCurator)
    curator.config={'minimum_length':200,'context_bases':512,
                    'training_contract':{'eos_meaning':'annotation_segment_end'}}
    with pysam.FastaFile(str(path)) as genome:
        yield curator,genome,dna


def row(start,end,strand='+'):
    return {'assembly':'fixture','species':'fixture','chromosome':'chr1',
            'start':start,'end':end,'strand':strand,'subfamily':'LTR10A'}


def test_200_base_threshold_without_terminal_or_context_gate(fixture):
    curator,genome,dna=fixture
    retained,context,reasons=curator.extract(row(0,200),genome)
    assert not reasons
    assert retained['sequence']==dna[:200]
    assert 'short_context_at_contig_edge' in retained['flags']
    assert retained['boundary_status']=='original_annotation_not_terminally_validated'
    assert curator.extract(row(0,199),genome)[2]==['shorter_than_200']


def test_unknown_bases_remain_and_reverse_strand_is_exact(fixture):
    curator,genome,dna=fixture
    retained,context,reasons=curator.extract(row(700,1000,'-'),genome)
    assert not reasons
    assert retained['sequence']==str(Seq(dna[700:1000]).reverse_complement())
    assert retained['unknown_base_count']==4
    assert retained['length']==300
    offset=context['source_offset']
    assert context['sequence'][offset:offset+300]==retained['sequence']


def test_invalid_coordinates_cannot_create_artificial_dna(fixture):
    curator,genome,dna=fixture
    assert 'invalid_coordinates' in curator.extract(row(-1,250),genome)[2]
    assert 'coordinates_outside_contig' in curator.extract(row(0,len(dna)+1),genome)[2]
    missing=row(0,300);missing['chromosome']='absent'
    assert 'reference_contig_unavailable' in curator.extract(missing,genome)[2]
