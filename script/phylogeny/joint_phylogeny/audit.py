"""Audit LTR10 tree integrity, alignment coverage, support and robustness.

The checks distinguish software integrity from evolutionary evidence. Subfamily
labels are evaluated after inference; neither a label match nor high local
support alone validates a tree. Figures use the arbitrary Newick root only for
layout and make no claim about the direction or calendar time of evolution.
"""
from __future__ import annotations

import argparse
import copy
from collections import Counter
import csv
import hashlib
import itertools
import json
import math
import os
import re
from pathlib import Path
import sys

os.environ.setdefault('MPLCONFIGDIR', '/tmp/ltr10_phylogeny_matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Patch
import numpy as np
from Bio import Phylo, SeqIO
from scipy.stats import spearmanr
import yaml

sys.setrecursionlimit(30000)


def write_table(path, rows):
    if not rows:
        Path(path).write_text(''); return
    with Path(path).open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter='\t')
        writer.writeheader(); writer.writerows(rows)


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def matrix(path):
    rows = list(SeqIO.parse(path, 'fasta'))
    assert len({len(r.seq) for r in rows}) == 1
    return [r.id for r in rows], np.array([list(str(r.seq).upper()) for r in rows], dtype='S1')


class TreeIndex:
    """Root-independent split keys and exact patristic distance lookups.

    Restricting tip bits gives an induced subtree's bipartitions without slow
    repeated pruning. Canonicalization fixes the first tip on the same side,
    so rotating or rerooting a tree cannot manufacture topology differences.
    """

    def __init__(self, tree, names=None):
        self.tree = tree
        terminals = tree.get_terminals()
        actual = [t.name for t in terminals]
        assert len(actual) == len(set(actual)), 'Duplicate tree tip'
        self.names = sorted(names if names is not None else actual)
        assert set(self.names) <= set(actual)
        self.index = {name: i for i, name in enumerate(self.names)}
        self.full = (1 << len(self.names)) - 1
        self.bits, self.depth, self.parent, self.tips = {}, {}, {}, {}
        self.splits, self.edge_support = set(), {}
        for node in tree.find_clades(order='postorder'):
            if node.is_terminal():
                bit = 1 << self.index[node.name] if node.name in self.index else 0
                self.tips[node.name] = node
            else:
                bit = 0
                for child in node.clades:
                    bit |= self.bits[child]
            self.bits[node] = bit
            if 1 < bit.bit_count() < len(self.names)-1:
                key = self.canonical(bit)
                self.splits.add(key)
                support = self.support(node)
                if support is not None:
                    self.edge_support[key] = min(support, self.edge_support.get(key, support))
        self.depth[tree.root] = 0.0
        for node in tree.find_clades(order='preorder'):
            for child in node.clades:
                length = child.branch_length
                assert length is not None and math.isfinite(length) and length >= 0
                self.depth[child] = self.depth[node] + length
                self.parent[child] = node

    @staticmethod
    def support(node):
        if node.confidence is not None:
            return float(node.confidence)
        return None

    def canonical(self, bits):
        return bits ^ self.full if bits & 1 else bits

    def distance(self, left, right):
        a, b = self.tips[left], self.tips[right]
        ancestors, current = set(), a
        while True:
            ancestors.add(current)
            if current not in self.parent: break
            current = self.parent[current]
        current = b
        while current not in ancestors:
            current = self.parent[current]
        return max(0.0, self.depth[a]+self.depth[b]-2*self.depth[current])

    def compare(self, other, minimum=50):
        assert self.names == other.names
        n = len(self.names)
        deep = lambda xs: {b for b in xs if min(b.bit_count(), n-b.bit_count()) >= minimum}
        a, b = self.splits, other.splits
        da, db = deep(a), deep(b)
        strong = {k for k,v in self.edge_support.items() if v >= .95}
        return {'tips': n, 'splits_left': len(a), 'splits_right': len(b),
                'normalized_RF': len(a ^ b)/max(len(a)+len(b), 1),
                'strong_left_splits_retained': len(strong & b)/max(len(strong), 1),
                'deep_splits_left': len(da), 'deep_splits_right': len(db),
                'deep_normalized_RF': len(da ^ db)/max(len(da)+len(db), 1)}


class PhylogenyAudit:
    """Assess old family trees and the new joint inference on identical DNA."""

    def __init__(self, config):
        self.config = yaml.safe_load(Path(config).read_text())
        self.source = Path(self.config['input'])
        self.data = Path(self.config['output'])
        self.output = Path(self.config['results'])
        self.output.mkdir(parents=True, exist_ok=True)
        self.metadata = {r['tip']: r for r in csv.DictReader((self.data/'tips.tsv').open(), delimiter='\t')}
        self.copy_tip = {r['copy_id']: tip for tip,r in self.metadata.items()}
        self.families = sorted({r['subfamily'] for r in self.metadata.values()})
        self.colors = dict(zip(self.families, plt.get_cmap('tab10').colors))

    def tree_summary(self, path, name, expected=None):
        tree = Phylo.read(path, 'newick')
        index = TreeIndex(tree)
        if expected is not None: assert set(index.names) == set(expected)
        nodes = [n for n in tree.get_nonterminals() if n is not tree.root]
        supports = [n.confidence for n in nodes if n.confidence is not None]
        positive = [n for n in nodes if (n.branch_length or 0)>1e-6 and n.confidence is not None]
        row = {'tree': name, 'tips': len(index.names), 'internal_branches': len(nodes),
               'branches_with_local_support': len(supports),
               'local_support_median': float(np.median(supports)) if supports else None,
               'local_support_ge95_fraction': float(np.mean(np.array(supports)>=.95)) if supports else None,
               'nonzero_local_support_ge95_fraction': float(np.mean([n.confidence>=.95 for n in positive])) if positive else None,
               'terminal_length_median': float(np.median([n.branch_length for n in tree.get_terminals()])),
               'terminal_length_max': max(n.branch_length for n in tree.get_terminals()),
               'total_branch_length': tree.total_branch_length(), 'valid_tips_and_branches': True}
        return index, row

    def alignment_summary(self, path, name):
        names, mat = matrix(path)
        valid = np.isin(mat, [b'A', b'C', b'G', b'T'])
        counts = np.array([(mat == b).sum(0) for b in [b'A', b'C', b'G', b'T']])
        lengths = valid.sum(1)
        return {'alignment': name, 'tips': len(names), 'columns': mat.shape[1],
                'mean_occupancy': float(valid.mean()),
                'variable_columns': int(((counts>0).sum(0)>=2).sum()),
                'parsimony_informative_columns': int(((counts>=2).sum(0)>=2).sum()),
                'observed_bases_min': int(lengths.min()), 'observed_bases_median': float(np.median(lengths)),
                'tips_below_200_observed_bases': int((lengths<200).sum())}

    def family_splits(self, index, name):
        """Check labels against unrooted splits; no assumed ancestral root."""
        results = []
        for family in self.families:
            target = sum(1 << index.index[t] for t in index.names if self.metadata[t]['subfamily']==family)
            total = target.bit_count()
            if not total: continue
            best, pure = None, 0
            for b in index.splits:
                for side in [b, b ^ index.full]:
                    inside, size = (side & target).bit_count(), side.bit_count()
                    score = 2*inside/(size+total)
                    if best is None or score>best[0]: best = (score, inside, size, b)
                    if inside == size: pure = max(pure, size)
            score, inside, size, bit = best
            results.append({'tree': name, 'label': family, 'total': total,
                            'exact_unrooted_group': index.canonical(target) in index.splits,
                            'best_split_label_F1': score, 'label_members_in_best_group': inside,
                            'other_labels_in_best_group': size-inside,
                            'label_members_outside_best_group': total-inside,
                            'largest_pure_group': pure,
                            'best_group_FastTree_local_support': index.edge_support.get(bit)})
        return results

    def alignment_coverage(self):
        names, mat = matrix(self.data/'joint_alignment.fa')
        valid = np.isin(mat, [b'A', b'C', b'G', b'T'])
        occupancy = valid.mean(0)
        family_coverage = np.array([valid[[self.metadata[n]['subfamily']==f for n in names]].mean(0)
                                    for f in self.families])
        columns = [{'column_zero_based': j, 'overall_occupancy': occupancy[j],
                    **{f: family_coverage[i,j] for i,f in enumerate(self.families)}} for j in range(mat.shape[1])]
        write_table(self.output/'alignment_occupancy.tsv', columns)
        # If a column is absent in one label, an overall occupancy cutoff alone
        # is not evidence that it is shared by all lineages.
        shared = {str(c): int((family_coverage.min(0)>=c).sum()) for c in [.2,.5,.8]}
        fig, ax = plt.subplots(figsize=(13,4))
        keep = occupancy>=.2
        image = ax.imshow(family_coverage[:,keep], aspect='auto', interpolation='nearest', vmin=0,vmax=1,cmap='viridis')
        ax.set_yticks(range(len(self.families)), self.families)
        ax.set_xlabel('Columns retained at 20% overall occupancy (alignment order)')
        ax.set_title('How much of the joint alignment is present in each annotated group?')
        fig.colorbar(image, ax=ax, label='Fraction with an observed DNA base')
        fig.tight_layout(); fig.savefig(self.output/'alignment_coverage.png',dpi=180); plt.close(fig)
        return {'full_columns': mat.shape[1], 'columns_shared_at_each_group_occupancy': shared}

    def pair_checks(self, indexes):
        names, mat = matrix(self.data/'joint_alignment.fa')
        pos = {n:i for i,n in enumerate(names)}
        rng = np.random.default_rng(self.config['seed'])
        pairs=set()
        while len(pairs)<self.config['pair_sample_size']:
            i,j = sorted(rng.choice(len(names),2,replace=False).tolist()); pairs.add((i,j))
        rows=[]
        for i,j in sorted(pairs):
            a,b=names[i],names[j]
            valid=np.isin(mat[i],[b'A',b'C',b'G',b'T']) & np.isin(mat[j],[b'A',b'C',b'G',b'T'])
            n=int(valid.sum())
            rows.append({'left':a,'right':b,'same_label':self.metadata[a]['subfamily']==self.metadata[b]['subfamily'],
                         'shared_aligned_bases':n,'observed_identity':float((mat[i,valid]==mat[j,valid]).mean()) if n else None,
                         **{name:index.distance(a,b) for name,index in indexes.items()}})
        write_table(self.output/'sampled_pair_distances.tsv', rows)
        summary=[]
        for same in [True,False]:
            chosen=[r for r in rows if r['same_label']==same]
            for a,b in itertools.combinations(indexes,2):
                x,y=np.array([[r[a],r[b]] for r in chosen]).T
                summary.append({'same_annotation':same,'left_tree':a,'right_tree':b,'pairs':len(chosen),
                                'distance_spearman':float(spearmanr(x,y).statistic),
                                'median_absolute_change':float(np.median(abs(x-y))),
                                'median_relative_change':float(np.median(abs(x-y)/np.maximum(x,1e-8))),
                                'median_shared_bases':float(np.median([r['shared_aligned_bases'] for r in chosen])),
                                'median_identity':float(np.median([r['observed_identity'] for r in chosen]))})
        write_table(self.output/'distance_sensitivity.tsv', summary)
        return summary

    def plot_tree(self, index):
        """Circular branch-length drawing with labels added only as colors."""
        # Balance the display at an edge midpoint, using descendant counts only.
        # This is a visual rerooting, not an inference of ancestral direction.
        tree=copy.deepcopy(index.tree)
        counts={}
        for node in tree.find_clades(order='postorder'):
            counts[node]=1 if node.is_terminal() else sum(counts[c] for c in node.clades)
        edge=min((n for n in counts if n is not tree.root),
                 key=lambda n:abs(counts[n]-len(index.names)/2))
        tree.root_with_outgroup(edge, outgroup_branch_length=edge.branch_length/2)
        index=TreeIndex(tree)
        tree.ladderize()
        tips=tree.get_terminals()
        angle={node:2*np.pi*i/len(tips) for i,node in enumerate(tips)}
        for node in tree.get_nonterminals(order='postorder'):
            angle[node]=(min(angle[c] for c in node.clades)+max(angle[c] for c in node.clades))/2
        maxdepth=max(index.depth.values())
        segments, colors=[],[]
        def xy(r,t): return (r*np.cos(t),r*np.sin(t))
        for node in tree.find_clades():
            if node is tree.root: continue
            parent=index.parent[node]; a=angle[node]
            segments.append([xy(index.depth[parent],a),xy(index.depth[node],a)])
            colors.append('#303943' if node.confidence is not None and node.confidence>=.95 else '#b6bdc5')
        for node in tree.get_nonterminals():
            aa=np.linspace(min(angle[c] for c in node.clades),max(angle[c] for c in node.clades),24)
            rr=index.depth[node]
            points=[xy(rr,a) for a in aa]
            segments.extend([[points[i],points[i+1]] for i in range(len(points)-1)])
            colors.extend(['#b6bdc5']*(len(points)-1))
        fig,ax=plt.subplots(figsize=(11,11))
        ax.add_collection(LineCollection(segments,colors=colors,linewidths=.32,rasterized=True))
        ring=maxdepth*1.04
        for tip in tips:
            col=self.colors[self.metadata[tip.name]['subfamily']]
            ax.plot([ring*np.cos(angle[tip]),ring*1.035*np.cos(angle[tip])],
                    [ring*np.sin(angle[tip]),ring*1.035*np.sin(angle[tip])],color=col,lw=.8)
        ax.set_xlim(-ring*1.1,ring*1.1);ax.set_ylim(-ring*1.1,ring*1.1)
        ax.set_aspect('equal');ax.axis('off')
        ax.set_title('Joint LTR10 tree: 8,778 genomic copies\nLabels shown after inference; 50% column occupancy',fontsize=15)
        ax.legend(handles=[Patch(color=self.colors[f],label=f) for f in self.families],loc='lower center',ncol=5,bbox_to_anchor=(.5,-.035),frameon=False)
        ax.text(.5,-.065,'Dark branches: local support ≥0.95. Gray: lower or absent support. Display root is arbitrary.',transform=ax.transAxes,ha='center',fontsize=9)
        x,y=-ring*.95,-ring*.92
        ax.plot([x,x+.1],[y,y],color='black',lw=2)
        ax.text(x+.05,y-ring*.04,'0.1 substitutions/base',ha='center',fontsize=9)
        fig.savefig(self.output/'joint_tree.png',dpi=200,bbox_inches='tight')
        fig.savefig(self.output/'joint_tree.pdf',bbox_inches='tight');plt.close(fig)

    def run(self):
        tree_rows, align_rows, label_rows, comparison_rows=[],[],[],[]
        old={}
        for directory in sorted((self.source/'trees').iterdir()):
            if not directory.is_dir():continue
            name=directory.name
            old[name],row=self.tree_summary(directory/'alignment.fa.treefile','old_'+name)
            tree_rows.append(row)
            align_rows.append(self.alignment_summary(directory/'alignment.fa','old_'+name))
            tips=json.loads((directory/'tips.json').read_text())
            for terminal in old[name].tree.get_terminals(): terminal.name=self.copy_tip[tips[terminal.name]]
            old[name]=TreeIndex(old[name].tree)
            assert set(old[name].names)=={t for t,r in self.metadata.items() if r['subfamily']==name}
        joint={}
        for threshold in self.config['occupancy_thresholds']:
            name=f'joint_occ{int(threshold*100)}'
            joint[name],row=self.tree_summary(self.data/f'{name}.nwk',name,self.metadata)
            tree_rows.append(row)
            align_rows.append(self.alignment_summary(self.data/f'{name}.fa',name))
            label_rows.extend(self.family_splits(joint[name],name))
        for a,b in itertools.combinations(joint,2):
            comparison_rows.append({'left':a,'right':b,**joint[a].compare(joint[b])})
        for family,index in old.items():
            for name,new in joint.items():
                restricted=TreeIndex(new.tree,index.names)
                comparison_rows.append({'left':'old_'+family,'right':name+'_induced',**index.compare(restricted,minimum=10)})
        subset={}
        for threshold in self.config['occupancy_thresholds']:
            name=f'subset_occ{int(threshold*100)}'
            path=self.data/f'{name}.nwk'
            if not path.exists():continue
            subset[name],row=self.tree_summary(path,name)
            tree_rows.append(row);align_rows.append(self.alignment_summary(self.data/f'{name}.fa',name))
            label_rows.extend(self.family_splits(subset[name],name))
        if subset:
            for name,index in subset.items():
                comparison_rows.append({'left':'joint_occ50_induced','right':name,
                    **TreeIndex(joint['joint_occ50'].tree,index.names).compare(index,minimum=10)})
        iqpath=self.data/'subset_iqtree.treefile'
        iqsummary=None
        if iqpath.exists() and (self.data/'subset_iqtree.receipt.json').exists():
            tree=Phylo.read(iqpath,'newick'); iq=TreeIndex(tree)
            supports=[]
            for node in tree.get_nonterminals():
                if node.name and '/' in node.name:
                    alrt,bootstrap=map(float,node.name.split('/'))
                    supports.append((alrt,bootstrap))
            iqsummary={'tips':len(iq.names),'internal_with_support':len(supports),
                       'alrt80_and_ufboot95_fraction':sum(a>=80 and b>=95 for a,b in supports)/len(supports),
                       'ufboot95_fraction':sum(b>=95 for a,b in supports)/len(supports)}
            log=(self.data/'subset_iqtree.log').read_text()
            details=(self.data/'subset_iqtree.iqtree').read_text()
            composition=re.search(r'(\d+) sequences failed composition chi2 test',log)
            near_zero=re.search(r'WARNING: (\d+) near-zero internal branches',details)
            iqsummary.update({'composition_chi2_failed_at_nominal_05':int(composition.group(1)) if composition else 0,
                              'near_zero_internal_branches':int(near_zero.group(1)) if near_zero else 0,
                              'parameter_count_at_least_site_count_warning':'Given that K>=n' in details})
            comparison_rows.append({'left':'subset_occ50','right':'subset_iqtree',**subset['subset_occ50'].compare(iq,minimum=10)})
            label_rows.extend(self.family_splits(iq,'subset_iqtree'))
        coverage=self.alignment_coverage()
        distances=self.pair_checks(joint)
        self.plot_tree(joint['joint_occ50'])
        write_table(self.output/'tree_quality.tsv',tree_rows)
        write_table(self.output/'alignment_quality.tsv',align_rows)
        write_table(self.output/'label_groups.tsv',label_rows)
        write_table(self.output/'tree_comparisons.tsv',comparison_rows)
        report={'trees':tree_rows,'alignments':align_rows,'labels':label_rows,'comparisons':comparison_rows,
                'coverage':coverage,'distances':distances,'independent_subset_iqtree':iqsummary,
                'all_old_and_joint_tip_and_branch_checks_passed':True,
                'limitations':['Previous curation used family-specific reference models.',
                    'No outgroup or ancestral root is established.',
                    'FastTree SH-like local support is not full-tree bootstrap support.',
                    'IQ-TREE validation covers a diversity-selected 256-sequence subset.',
                    'Occupancy is not an alignment-confidence score.',
                    'Shared ancestry, tandem repeats, gene conversion and recombination can affect inference.',
                    'No model was retrained or frozen training input overwritten.']}
        save_json(self.output/'audit.json',report)
        print(json.dumps({'coverage':coverage,'iqtree':iqsummary,'joint_trees':tree_rows[9:12],
                          'full_tree_comparisons':comparison_rows[:3]},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True)
    args=parser.parse_args()
    PhylogenyAudit(args.config).run()
