"""Build label-independent LTR10 alignments and trees with immutable receipts.

Run from the repository root. Family labels are carried in a tip table only;
they do not select alignment groups, constrain topology, or select the diverse
subset. The input cohort still inherits the previous family-based curation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
from Bio import SeqIO
from scipy.spatial.distance import cdist
import yaml


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + '\n')


def write_fasta(path, records):
    Path(path).write_text(''.join(f'>{name}\n{seq}\n' for name, seq in records))


class JointPhylogenyBuilder:
    """Make full-cohort and independent subset trees without label constraints."""

    def __init__(self, config):
        self.config_path = Path(config).resolve()
        self.config = yaml.safe_load(self.config_path.read_text())
        self.output = Path(self.config['output']).resolve()
        self.source = Path(self.config['input']).resolve()
        self.output.mkdir(parents=True, exist_ok=True)

    def execute(self, name, command, inputs, outputs, stdout=None):
        """Resume only a completed run whose commands and file hashes match."""
        receipt = self.output / f'{name}.receipt.json'
        signature = {'command': command, 'inputs': {str(p): digest(p) for p in inputs},
                     'executable_sha256': digest(command[0]),
                     'OMP_NUM_THREADS': self.config['threads']}
        if receipt.exists():
            old = json.loads(receipt.read_text())
            if old['signature'] != signature or any(
                not Path(p).exists() or digest(p) != h for p, h in old['outputs'].items()
            ):
                raise RuntimeError(f'Frozen artifact changed: {name}')
            print(f'{name}: verified existing result', flush=True)
            return
        print(f'{name}: starting', flush=True)
        start = time.monotonic()
        with (self.output / f'{name}.stderr.log').open('w') as err:
            with Path(stdout or self.output / f'{name}.stdout.log').open('w') as out:
                subprocess.run(command, check=True, stdout=out, stderr=err,
                               env={**os.environ, 'OMP_NUM_THREADS': str(self.config['threads'])})
        save_json(receipt, {'signature': signature, 'elapsed_seconds': time.monotonic()-start,
                           'outputs': {str(p): digest(p) for p in outputs}})
        print(f'{name}: finished in {time.monotonic()-start:.1f} seconds', flush=True)

    def prepare(self):
        rows = [json.loads(line) for line in (self.source / 'copies.jsonl').open()]
        # Sequence-derived order prevents the named subfamilies from becoming
        # implicit alignment blocks. Identical strings retain all original loci.
        rows.sort(key=lambda r: (r['sequence_sha256'], r['copy_id']))
        assert len({r['copy_id'] for r in rows}) == len(rows)
        records, metadata = [], []
        for i, row in enumerate(rows):
            tip = f't{i:05d}'
            assert set(row['sequence']) <= set('ACGT')
            records.append((tip, row['sequence']))
            metadata.append({'tip': tip, **{k: row[k] for k in
                ['copy_id', 'assembly', 'species', 'subfamily', 'length', 'sequence_sha256']}})
        write_fasta(self.output / 'copies.fa', records)
        with (self.output / 'tips.tsv').open('w') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(metadata[0]), delimiter='\t')
            writer.writeheader(); writer.writerows(metadata)
        save_json(self.output / 'input_manifest.json', {
            'source': str(self.source / 'copies.jsonl'),
            'source_sha256': digest(self.source / 'copies.jsonl'),
            'copies': len(rows), 'unique_sequences': len({s for _, s in records}),
            'tip_labels_used_for_inference': False,
            'upstream_family_conditioned_curation': True,
            'root': 'No outgroup; tree is unrooted, Newick root is arbitrary',
            'config': self.config, 'config_sha256': digest(self.config_path)})
        return records

    def align(self, name, fasta, accurate=False):
        target = self.output / f'{name}.fa'
        options = ['--localpair', '--maxiterate', '1000'] if accurate else ['--retree', '2', '--maxiterate', '0']
        command = [str(Path(self.config['mafft']).resolve()), '--nuc', *options,
                   '--thread', str(self.config['threads']), str(fasta)]
        self.execute(name, command, [fasta], [target], target)
        original = {r.id: str(r.seq).upper() for r in SeqIO.parse(fasta, 'fasta')}
        aligned = {r.id: str(r.seq).upper() for r in SeqIO.parse(target, 'fasta')}
        assert set(original) == set(aligned)
        assert len({len(s) for s in aligned.values()}) == 1
        assert all(aligned[k].replace('-', '') == s for k, s in original.items())
        return target

    def masks(self, name, alignment):
        records = [(r.id, str(r.seq).upper()) for r in SeqIO.parse(alignment, 'fasta')]
        matrix = np.array([list(s) for _, s in records], dtype='S1')
        occupancy = np.isin(matrix, [b'A', b'C', b'G', b'T']).mean(axis=0)
        result = {}
        for threshold in self.config['occupancy_thresholds']:
            tag = f'{name}_occ{int(threshold*100)}'
            mask = occupancy >= threshold
            assert mask.sum() >= 50, f'Too little common sequence: {tag}'
            path = self.output / f'{tag}.fa'
            write_fasta(path, [(tip, ''.join(matrix[i, mask].astype('U1')))
                               for i, (tip, _) in enumerate(records)])
            save_json(self.output / f'{tag}.columns.json', {
                'full_alignment_sha256': digest(alignment), 'threshold': threshold,
                'columns_zero_based': np.flatnonzero(mask).tolist(),
                'input_columns': len(mask), 'retained_columns': int(mask.sum())})
            result[tag] = path
        return result

    def fasttree(self, name, alignment):
        target = self.output / f'{name}.nwk'
        command = [str(Path(self.config['fasttree']).resolve()), '-nt', '-gtr', '-gamma',
                   '-seed', str(self.config['seed']), str(alignment)]
        self.execute(name, command, [alignment], [target], target)
        return target

    def representatives(self, records):
        """Farthest-first selection on normalized 4-mer counts; ignore labels.

        This is a diversity-enriched sensitivity panel, not a random prevalence
        sample. Exact duplicate strings are represented only once in this panel.
        """
        unique = list({seq: tip for tip, seq in reversed(records)}.items())
        unique.sort(key=lambda x: hashlib.sha256(x[0].encode()).hexdigest())
        matrix = np.zeros((len(unique), 256), dtype=np.float64)
        mapping = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
        for i, (seq, _) in enumerate(unique):
            for start in range(len(seq)-3):
                k = 0
                for base in seq[start:start+4]:
                    k = 4*k + mapping[base]
                matrix[i, k] += 1
        matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
        selected, nearest, current = [], np.full(len(unique), np.inf), 0
        for _ in range(min(self.config['representatives'], len(unique))):
            selected.append(current)
            nearest = np.minimum(nearest, cdist(matrix, matrix[current:current+1], 'sqeuclidean')[:, 0])
            nearest[selected] = -1
            current = int(np.argmax(nearest))
        result = [(unique[i][1], unique[i][0]) for i in selected]
        path = self.output / 'representatives.fa'
        write_fasta(path, result)
        save_json(self.output / 'representatives.selection.json', {
            'method': 'Farthest-first Euclidean distance on L2-normalized 4-mer counts',
            'family_labels_used': False, 'size': len(result), 'tips': [n for n, _ in result],
            'limitation': 'Diversity-enriched subset, not a prevalence or random sample'})
        return path

    def run(self, stage):
        records = self.prepare()
        if stage in ['full', 'all']:
            alignment = self.align('joint_alignment', self.output / 'copies.fa')
            for name, path in self.masks('joint', alignment).items():
                self.fasttree(name, path)
        if stage in ['subset', 'all']:
            fasta = self.representatives(records)
            alignment = self.align('subset_linsi', fasta, accurate=True)
            paths = self.masks('subset', alignment)
            for name, path in paths.items():
                self.fasttree(name, path)
            # An independent tree engine plus a more thorough alignment method
            # checks broad structure without interpreting FastTree local support
            # as a conventional bootstrap. UFBoot and SH-aLRT remain distinct.
            alignment = paths['subset_occ50']
            prefix = self.output / 'subset_iqtree'
            command = [str(Path(self.config['iqtree']).resolve()), '-s', str(alignment),
                       '-m', 'GTR+F+G4', '-B', str(self.config['iqtree_bootstraps']),
                       '--alrt', str(self.config['iqtree_alrt']), '-bnni',
                       '-T', str(self.config['threads']), '-seed', str(self.config['seed']),
                       '--prefix', str(prefix)]
            self.execute('subset_iqtree', command, [alignment],
                         [Path(str(prefix)+'.treefile'), Path(str(prefix)+'.iqtree')])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--stage', choices=['full', 'subset', 'all'], default='all')
    args = parser.parse_args()
    JointPhylogenyBuilder(args.config).run(args.stage)
