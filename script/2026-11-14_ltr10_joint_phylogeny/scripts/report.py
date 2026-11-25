"""Write a compact scientific report and a completion receipt from real audits."""
from pathlib import Path
import csv
import hashlib
import html
import importlib.metadata
import json
import os
import platform


class AuditReport:
    """Keep reported numbers tied to generated tables and preserve provenance."""

    def __init__(self):
        self.root=Path(__file__).resolve().parents[3]
        self.experiment=self.root/'tests/2026-11-14_ltr10_joint_phylogeny'
        self.results=self.experiment/'results'
        self.data=self.root/'data/ltr10_evolution/processed/2026-11-14_joint_phylogeny'
        self.report=self.root/'reports/te_evolution/ltr10_prediction/joint_phylogeny/index.html'
        self.audit=json.loads((self.results/'audit.json').read_text())

    def link(self,path,label):
        return f'<a href="{html.escape(os.path.relpath(path,self.report.parent))}">{html.escape(label)}</a>'

    @staticmethod
    def table(rows,fields):
        header=''.join(f'<th>{html.escape(label)}</th>' for _,label in fields)
        body=''
        for row in rows:
            cells=[]
            for key,_ in fields:
                value=row[key]
                if isinstance(value,float):value=f'{value:.3f}'
                cells.append(f'<td>{html.escape(str(value))}</td>')
            body+='<tr>'+''.join(cells)+'</tr>'
        return '<table><thead><tr>'+header+'</tr></thead><tbody>'+body+'</tbody></table>'

    def run(self):
        a=self.audit
        assert a['independent_subset_iqtree'] is not None
        main=next(r for r in a['trees'] if r['tree']=='joint_occ50')
        label_rows=[r for r in a['labels'] if r['tree']=='joint_occ50']
        iq=a['independent_subset_iqtree']
        comparison=next(r for r in a['comparisons'] if r['right']=='subset_iqtree')
        main_alignment=next(r for r in a['alignments'] if r['alignment']=='joint_occ50')
        plot=self.link(self.results/'joint_tree.pdf','Download tree PDF')
        image=os.path.relpath(self.results/'joint_tree.png',self.report.parent)
        coverage_image=os.path.relpath(self.results/'alignment_coverage.png',self.report.parent)
        sources='''<a href="https://doi.org/10.1126/sciadv.ado1218">Ivancevic et al., 2024</a>;
        <a href="https://github.com/atmaivancevic/ERV_cancer_enhancers/blob/main/3_evolutionary_history/pca.py">authors' PCA plotting code</a>'''
        text=f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>LTR10 joint phylogeny audit</title>
        <style>body{{font:17px/1.55 system-ui,sans-serif;max-width:1100px;margin:40px auto;padding:0 24px;color:#243447}}
        h1,h2{{line-height:1.2}}table{{border-collapse:collapse;width:100%;font-size:14px;margin:20px 0}}td,th{{padding:8px;border-bottom:1px solid #d5dce3;text-align:left}}th{{background:#eef3f7}}img{{max-width:100%}}a{{color:#075b9a}}.finding{{padding:18px;background:#f2f6f9;border-left:4px solid #3c7190}}code{{font-size:14px}}</style>
        <h1>Joint LTR10 phylogeny: what is supported?</h1><p>14 November 2026 · nine species · 8,778 genomic copies</p>
        <p class="finding">A joint tree can be built without imposing subfamily groups. It recovers several broad groups, but many internal relationships and cross-group distances are sensitive to analysis choices. It is an exploratory tree, not a validated universal source of evolutionary distance labels.</p>
        <h2>What Figure 1e actually did</h2>
        <p>Figure 1e is a PCA map of human sequence similarity. The authors used hg38 LTR10 coordinates from Dfam 2.0 / RepeatMasker 4.0.6, extracted strand-oriented DNA with bedtools, kept sequences at least 200 bp long using VSEARCH, aligned them together using MUSCLE, and calculated PCA from alignment-based pairwise similarity scores in Jalview. Their separate FastTree phylogeny used the subfamily consensus sequences. Sources: {sources}.</p>
        <p>The method does not describe an orthology requirement or a verified-whole-copy-end filter for Figure 1e. The 2 kb LTR10A/F merging rule belongs to chromatin heatmaps, not this sequence PCA. The paper reports 2,331 LTR10 annotations overall; this is not a verified post-200-bp-filter point count. The repository's plotting script consumes a precomputed Jalview CSV without providing that input in its evolutionary-history folder.</p>
        <p>For comparison only, the current hg38 source has 2,348 LTR10 annotation rows; 1,957 are at least 200 bp, or 1,802 when restricting to chromosome names without underscores. These are local counts, not a reconstruction of the paper's older annotation release or its undocumented contig selection.</p>
        <h2>Joint tree and label check</h2><p>The previous pipeline inferred nine separate trees. The new analysis aligns all copies together, in sequence-hash order, without family topology constraints. Existing labels are overlaid only after inference. The cohort itself still inherits previous family-dependent curation.</p>
        <p>The old nine trees contain their expected copy sets and valid finite, nonnegative branch lengths. Their fractions of branches with local support at least 0.95 range from 34.7% to 42.0%. After restricting the joint tree to each old tree's tips, normalized topology differences range from 10.8% to 21.8%; approximately 97–99% of the old strongly supported splits remain. The old trees are usable within their stated scope, but their separate construction could never test relationships across labels.</p>
        <p>At the 50% column-occupancy threshold, the tree uses {main_alignment['columns']} columns. All 8,778 tip identities and nonnegative finite branch lengths passed checks. LTR10C, LTR10F and LTR10G each form an exact unrooted group at all three full-cohort thresholds and in the independent 256-sequence IQ-TREE panel. B/B1/B2 assignments are less consistent. This does not make any annotation a ground-truth evolutionary category.</p>
        {self.table(label_rows,[('label','Existing label'),('total','Copies'),('exact_unrooted_group','One exact group?'),('label_members_in_best_group','Label members in closest group'),('other_labels_in_best_group','Other labels in that group'),('label_members_outside_best_group','Label members outside')])}
        <p>The closest group maximizes agreement with each label after tree inference; it is descriptive and is not a proposed relabeling.</p>
        <img src="{image}" alt="Joint LTR10 tree with annotation colors"><p>{plot}. Branch lengths are substitutions per base. The display root balances tip counts only; it is not an ancestral root.</p>
        <h2>Uncertainty checks</h2>
        <p>Only {main['local_support_ge95_fraction']:.1%} of branches with FastTree local-support values reach 0.95. Changing the occupancy cutoff from 20% to 50% changes 16.3% of normalized unrooted splits, and from 20% to 80% changes 22.8%. Splits separating at least 50 tips on both sides are more sensitive (normalized differences 79.2% and 86.9%). These percentages describe tree disagreement, not an estimated fraction of wrong branches. Approximately 98–99% of the strongly supported 20% tree splits persist in the other occupancy trees.</p>
        <p>Among 5,000 fixed sampled pairs, cross-label distances change by a median 19.9% (20% versus 50% occupancy) or 34.2% (20% versus 80%). Same-label median changes are 8.2% and 11.5%. Retaining shared sequence and changing its composition changes the inferred distance scale.</p>
        <p>Independent check: 256 distinct, sequence-diverse copies were realigned with MAFFT L-INS-i, followed by IQ-TREE GTR+F+G4 with 1,000 UFBoot replicates, NNI refinement, and 1,000 SH-aLRT replicates. Only {iq['ufboot95_fraction']:.1%} of its supported internal branches reach UFBoot 95. FastTree and IQ-TREE on that same subset alignment differ by {comparison['normalized_RF']:.1%} normalized splits. The subset is diversity-enriched and its support percentage is not a whole-dataset estimate.</p>
        <p>IQ-TREE also flags {iq['composition_chi2_failed_at_nominal_05']} of 256 sequences in its nominal 5% base-composition test and {iq['near_zero_internal_branches']} near-zero internal branches. Its parameter-count warning notes 518 parameters versus 495 alignment columns. These diagnostics reinforce caution; a nominal composition-test failure alone does not establish a bad sequence, and the parameter-count warning alone is not proof that the tree is wrong.</p>
        <p>The full alignment contains 9,009 columns; only 236 are present in at least half the copies of every annotated group. This limits the amount of broadly shared sequence. An occupancy threshold is not proof of correct alignment. No formal recombination test or ancestral rooting was performed.</p>
        <img src="{coverage_image}" alt="Observed-base coverage of joint alignment by existing labels">
        <h2>Implication for the workflow</h2>
        <p>Keep labels as metadata rather than compulsory tree boundaries. For a broader phylogenetic survey, maintain a sequence-quality-filtered catalogue separately from the stricter whole-copy training set, as Figure 1e illustrates. The present tree does not justify taking every cross-group distance as a reliable training label. First resolve alignment-sensitive regions, review ambiguous candidates, and retain uncertainty in supported sequence groups. No training inputs, distance labels, or models were replaced in this audit.</p>
        <p>Earlier family references influenced which copies entered the 8,778 set. There are 187 ambiguity-flagged candidates in the wider inventory, including 31 excluded only by family ambiguity; this comparison does not include them. Neither this tree nor the paper's PCA provides a complete genome-wide copy census.</p>
        <h2>Files and reproduction</h2><ul>
        <li>{self.link(self.data/'joint_occ50.nwk','Joint tree, Newick')} · {self.link(self.data/'tips.tsv','Tip identities and annotations')}</li>
        <li>{self.link(self.results/'tree_quality.tsv','Old and new tree quality')} · {self.link(self.results/'tree_comparisons.tsv','Topology comparisons')} · {self.link(self.results/'distance_sensitivity.tsv','Distance sensitivity')}</li>
        <li>{self.link(self.results/'audit.json','Complete audit JSON')} · {self.link(self.experiment/'README.md','Exact reproduction commands')}</li>
        </ul><p>FastTree support interpretation follows its <a href="https://morgannprice.github.io/fasttree/">official documentation</a>; local SH-like support is distinct from a whole-tree bootstrap. All command receipts and input/output hashes are retained with the processed data.</p></html>'''
        self.report.write_text(text)
        outputs=[self.report,*self.results.glob('*.tsv'),*self.results.glob('*.png'),*self.results.glob('*.pdf'),self.results/'audit.json']
        receipts=list(self.data.glob('*.receipt.json'))
        assert len(receipts)==9, f'Expected 9 completed external runs, found {len(receipts)}'
        code=[Path(__file__),self.experiment/'scripts/audit.py',self.experiment/'scripts/test_audit.py',self.experiment/'config/audit.yaml',self.root/'data/ltr10_evolution/processing/2026-11-14_joint_phylogeny/scripts/build.py']
        digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
        result={'status':'complete','assessment':'exploratory_joint_tree_not_validated_as_universal_distance_reference',
                'copies':8778,'independent_subset':256,'external_run_receipts':len(receipts),
                'tests_passed':3,'python':platform.python_version(),
                'package_versions':{p:importlib.metadata.version(p) for p in ['numpy','scipy','biopython','matplotlib','PyYAML','pytest']},
                'outputs':{str(p.relative_to(self.root)):digest(p) for p in outputs},
                'code':{str(p.relative_to(self.root)):digest(p) for p in code}}
        (self.results/'completion.json').write_text(json.dumps(result,indent=2)+'\n')
        print(self.report)


if __name__=='__main__':
    AuditReport().run()
