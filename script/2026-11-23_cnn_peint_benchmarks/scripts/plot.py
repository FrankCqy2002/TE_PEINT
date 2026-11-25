"""Plot full-sequence CNN benchmarks and the original shared-site diagnostic.

This module is CPU-only and never loads a neural checkpoint. It verifies input
tables and uses the same evaluated population for plotted points and summaries.
"""
from __future__ import annotations

import csv
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr
import yaml

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]


def read_tsv(path):
    with Path(path).open() as handle:
        return list(csv.DictReader(handle, delimiter='\t'))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for part in iter(lambda: handle.read(1024*1024), b''):
            h.update(part)
    return h.hexdigest()


def write_tsv(path, rows):
    with Path(path).open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter='\t')
        writer.writeheader()
        writer.writerows(rows)


class BenchmarkFigures:
    """No hidden sequence filtering or group weighting in these plots."""

    def __init__(self):
        self.settings = yaml.safe_load((HERE/'config/benchmark.yaml').read_text())
        self.figure_config = yaml.safe_load((HERE/'config/figure.yaml').read_text())
        main = self.figure_config['main_panel_a']
        assert main['metric'] == 'joint_bits_per_DNA_base'
        assert main['include_all_target_DNA_bases'] and main['include_termination']
        assert not main['condition_on_target_length']
        self.output = REPO/self.settings['output']
        self.figures = HERE/'figures'
        self.figures.mkdir(exist_ok=True)
        self.receipt = json.loads((self.output/'receipt.json').read_text())
        assert self.receipt['status'] == 'complete' and not self.receipt['pilot']
        for name, sha in self.receipt['output_hashes'].items():
            assert digest(self.output/name) == sha
        self.rows = read_tsv(self.output/'observed_scores.tsv')
        self.refinement = json.loads((self.output/'refinement_receipt.json').read_text())
        assert self.refinement['base_receipt_sha256'] == digest(self.output/'receipt.json')
        assert self.refinement['output_sha256'] == digest(self.output/'refined_distance_estimates.tsv')
        self.estimates = read_tsv(self.output/'refined_distance_estimates.tsv')
        self.curves = np.load(self.output/'distance_curves.npz')
        self.baseline = read_tsv(REPO/self.settings['baseline_scores'])
        assert len(self.rows) == len(self.baseline) == 3012
        self.by_pair = {}
        for row, base in zip(self.rows, self.baseline):
            for key in ('pair_id','source_id','target_id','direction'):
                assert row[key] == base[key], (key, row[key], base[key])
            assert float(row['distance']) == float(base['distance'])
            assert int(row['target_length']) == int(base['target_length'])
            row['baseline_joint_nll'] = float(base['negative_log_probability'])
            self.by_pair.setdefault(row['pair_id'], []).append(row)
        assert len(self.by_pair) == len(self.estimates) == 1506
        assert all(len(v) == 2 for v in self.by_pair.values())
        fit = json.loads((REPO/self.settings['baseline_fit']).read_text())
        assert fit['input_hashes'] == self.receipt['model']['input_hashes']
        assert fit['fit_fold'] == 'train' and not fit['test_used_for_fitting']
        self.reference = np.array([float(r['tree_distance']) for r in self.estimates])
        self.predicted = np.array([float(r['cnn_distance']) for r in self.estimates])
        self.classical = np.array([float(r['jc69_aligned_distance']) for r in self.estimates])
        self.rng = np.random.default_rng(self.settings['plot']['seed'])
        cfg = yaml.safe_load((REPO/self.settings['model_config']).read_text())
        self.median = cfg['model']['distance_reference_median']
        start = self.median * self.settings['plot']['first_positive_edge_training_median_fraction']
        self.edges = start * 2.**np.arange(self.settings['plot']['positive_bin_count'])
        self.colors = {'CNN':'#187ca4', 'JC69':'#cc6d32', 'Uniform DNA':'#888888',
                       'JC69 + indels':'#cc6d32', 'CNN, fixed distance':'#9c6598'}
        plt.rcParams.update({'font.size':10, 'axes.titlesize':12, 'axes.labelsize':10,
                             'pdf.fonttype':42, 'ps.fonttype':42, 'axes.spines.top':False,
                             'axes.spines.right':False, 'figure.dpi':120})

    def bin_index(self, d):
        return 0 if d == 0 else 1 + int(np.searchsorted(self.edges, d, side='right'))

    def binned(self, keys, count_key):
        """Aggregate log scores by bases; resample whole cherries for descriptive CIs."""
        groups = {}
        for pair_id, rows in self.by_pair.items():
            d = float(rows[0]['distance'])
            k = self.bin_index(d)
            groups.setdefault(k, []).append((pair_id, d, rows))
        result = []
        for k, group in sorted(groups.items()):
            ds = np.array([g[1] for g in group])
            xs = float(np.exp(np.log(ds).mean())) if k else 0.
            counts = np.array([sum(int(r[count_key]) for r in g[2]) for g in group])
            # Same bootstrap draws are used for every model in a bin.
            draws = self.rng.integers(len(group), size=(self.settings['plot']['bootstrap_replicates'],len(group)))
            for name, (key, sign) in keys.items():
                ll = np.array([sign*sum(float(r[key]) for r in g[2]) for g in group])
                value = float(np.exp(ll.sum()/counts.sum()))
                replicate = np.exp(ll[draws].sum(1)/counts[draws].sum(1))
                low, high = np.quantile(replicate,[.025,.975])
                # Length is used only to report a per-base score. The summed
                # log probability still includes all letters and termination.
                bits = -ll.sum()/counts.sum()/math.log(2)
                bit_replicates = -ll[draws].sum(1)/counts[draws].sum(1)/math.log(2)
                bits_low,bits_high = np.quantile(bit_replicates,[.025,.975])
                result.append(dict(bin=k,model=name,distance=xs,minimum_distance=float(ds.min()),
                    maximum_distance=float(ds.max()),unordered_pairs=len(group),
                    scored_bases=int(counts.sum()),total_log_probability=float(ll.sum()),
                    geometric_mean_probability=value,ci_low=float(low),ci_high=float(high),
                    bits_per_base=float(bits),bits_ci_low=float(bits_low),bits_ci_high=float(bits_high)))
        return result

    def decorate_distance(self, ax):
        ax.set_xscale('symlog', linthresh=self.edges[0]/2)
        ax.set_xticks([0,.001,.01,.1,1],labels=['0','0.001','0.01','0.1','1'])
        ax.set_xlabel('Tree distance (substitutions per site)')
        ax.grid(axis='y',alpha=.2)

    def plot_likelihood(self, ax, table, title, *, joint_bits=False):
        metric = 'bits_per_base' if joint_bits else 'geometric_mean_probability'
        lower = 'bits_ci_low' if joint_bits else 'ci_low'
        upper = 'bits_ci_high' if joint_bits else 'ci_high'
        for name in dict.fromkeys(r['model'] for r in table):
            rows = [r for r in table if r['model'] == name]
            x = np.array([r['distance'] for r in rows])
            y = np.array([r[metric] for r in rows])
            regular = np.array([r['unordered_pairs'] > 1 for r in rows])
            ax.plot(x[regular],y[regular],'o-',ms=3,lw=1.7,label=name,color=self.colors[name])
            # A single cherry is a point, not an estimated population trend.
            # Retain it visibly, but do not turn it into a dip in a joined curve.
            ax.scatter(x[~regular],y[~regular],s=30,facecolors='white',edgecolors=self.colors[name],zorder=4)
            if name != 'Uniform DNA':
                ax.fill_between(x[regular],np.array([r[lower] for r in rows])[regular],
                                np.array([r[upper] for r in rows])[regular],
                                color=self.colors[name],alpha=.13)
            if name == 'CNN' and (~regular).any():
                j = np.flatnonzero(~regular)[0]
                offset = .14 if joint_bits else -.075
                ax.annotate('1 pair',xy=(x[j],y[j]),xytext=(.003,y[j]+offset),fontsize=8,
                            arrowprops={'arrowstyle':'-','color':'#777777','lw':.7})
        self.decorate_distance(ax)
        ax.set_xlim(-self.edges[0]/20,self.reference.max()*1.2)
        ax.set_ylim(0,max(r[upper] for r in table)*1.12 if joint_bits else 1.025)
        ax.set_ylabel('Joint bits per DNA base (lower is better)' if joint_bits else 'Geometric mean probability per base')
        ax.set_title(title,loc='left',weight='bold')
        ax.legend(frameon=False,fontsize=8,loc='upper left' if joint_bits else 'lower left')

    def plot_example_curves(self, ax):
        ids = self.curves['pair_ids'].tolist()
        grid, curves = self.curves['grid'], self.curves['curves']
        palette = ['#2679a1','#9b57a3','#d18032']
        saved = []
        estimates = {r['pair_id']:r for r in self.estimates}
        for pair_id,color in zip(self.receipt['example_pair_ids'],palette):
            i = ids.index(pair_id)
            row = estimates[pair_id]
            reference, inferred = float(row['tree_distance']),float(row['cnn_distance'])
            # Include the evaluated refined optimum and reference distance.
            # Otherwise a coarse display grid can visibly miss a narrow peak.
            curve_grid = np.r_[grid,inferred,reference]
            nll = np.r_[curves[i],float(row['cnn_joint_nll_at_estimate']),float(row['cnn_joint_nll_at_tree'])]
            order = np.argsort(curve_grid,kind='stable')
            curve_grid,nll = curve_grid[order],nll[order]
            # Relative likelihood avoids numerical underflow in full-sequence products.
            relative = np.exp(np.minimum(0.,float(row['cnn_joint_nll_at_estimate'])-nll))
            ax.plot(curve_grid,relative,color=color,lw=1.6,label=f'Tree d = {reference:.4f}')
            ax.axvline(reference,color=color,lw=1,ls='--',alpha=.6)
            ax.plot(inferred,1.,'v',color=color,ms=6)
            for d,v,ll in zip(curve_grid,relative,nll):
                saved.append(dict(pair_id=pair_id,distance=float(d),relative_likelihood=float(v),
                                  bidirectional_joint_nll=float(ll),tree_distance=reference,cnn_distance=inferred))
        self.decorate_distance(ax)
        ax.set_xlabel('Candidate distance supplied to CNN')
        ax.set_ylabel('Relative bidirectional likelihood')
        ax.set_title('b  Recover distance from a pair',loc='left',weight='bold')
        ax.set_ylim(-.02,1.08)
        ax.set_xlim(-self.edges[0]/20,self.receipt['search_upper_bound'])
        ax.legend(frameon=False,fontsize=8,loc='upper left')
        ax.text(.02,.04,'Dashed: tree distance\nTriangles: CNN maximum',transform=ax.transAxes,fontsize=8)
        write_tsv(self.output/'example_likelihood_curves.tsv',saved)

    def plot_scatter(self, ax, logarithmic=False):
        x,y = self.reference,self.predicted
        top = max(x.max(),y.max())*1.05
        ax.scatter(x,y,s=9,color=self.colors['CNN'],alpha=.38,linewidths=0,rasterized=True)
        ax.plot([0,top],[0,top],ls='--',color='#555555',lw=1)
        ax.set_xlim(-top*.015,top)
        ax.set_ylim(-top*.015,top)
        ax.set_aspect('equal',adjustable='box')
        if logarithmic:
            ax.set_xscale('symlog',linthresh=.0005)
            ax.set_yscale('symlog',linthresh=.0005)
            ax.set_xlim(0,top)
            ax.set_ylim(0,top)
        r = float(pearsonr(x,y).statistic)
        rho = float(spearmanr(x,y).statistic)
        mae = float(np.abs(x-y).mean())
        ax.text(.96,.04,f'n = {len(x):,} pairs\nPearson r = {r:.3f}\nSpearman ρ = {rho:.3f}\nMAE = {mae:.4f}',
                va='bottom',ha='right',transform=ax.transAxes,fontsize=9)
        ax.set_xlabel('Reference tree distance')
        ax.set_ylabel('Distance estimated by CNN')
        ax.set_title('b  All held-out LTR10 pairs',loc='left',weight='bold')

    def save(self, fig, stem):
        fig.savefig(self.figures/f'{stem}.png',dpi=220,bbox_inches='tight')
        fig.savefig(self.figures/f'{stem}.pdf',bbox_inches='tight')
        plt.close(fig)

    def run(self):
        shared = self.binned({'CNN':('cnn_shared_log_probability',1),
                              'JC69':('jc69_shared_log_probability',1),
                              'Uniform DNA':('uniform_shared_log_probability',1)},'shared_bases')
        joint = self.binned({'CNN':('cnn_joint_nll',-1),
                            'JC69 + indels':('baseline_joint_nll',-1),
                            'CNN, fixed distance':('cnn_fixed_distance_joint_nll',-1)},'target_length')
        write_tsv(self.output/'figure2a_shared_site_bins.tsv',shared)
        write_tsv(self.output/'complete_sequence_bins.tsv',joint)
        primary = [r for r in joint if r['model'] in self.figure_config['main_panel_a']['models']]
        write_tsv(self.output/'figure2a_complete_sequence_bins.tsv',primary)
        # The requested revised main figure scores the complete variable-length
        # target. The original shared-position version remains reproducible.
        fig,axes = plt.subplots(1,3,figsize=(15,4.3),layout='constrained',gridspec_kw={'width_ratios':[1.05,1.05,1]})
        self.plot_likelihood(axes[0],primary,'a  Predict complete observed targets',joint_bits=True)
        self.plot_example_curves(axes[1])
        self.plot_scatter(axes[2])
        fig.suptitle('CNN-based LTR10 model · complete-sequence Figure 2a–b · frozen epoch 37',fontsize=14,weight='bold')
        fig.supxlabel('Panel a includes all target DNA + termination · 1,506 test pairs · 99.9% of test source rows are LTR10F',fontsize=10)
        self.save(fig,self.figure_config['main_panel_a']['figure_stem'])
        fig,ax = plt.subplots(figsize=(6,4),layout='constrained')
        self.plot_likelihood(ax,primary,'a  Complete target DNA + termination',joint_bits=True)
        self.save(fig,'figure2a_complete_sequence')
        fig,ax = plt.subplots(figsize=(6,4),layout='constrained')
        self.plot_example_curves(ax)
        self.save(fig,'figure2b_distance_likelihood')
        fig,ax = plt.subplots(figsize=(5,5),layout='constrained')
        self.plot_scatter(ax)
        self.save(fig,'figure2b_distance_recovery')
        fig,axes = plt.subplots(1,3,figsize=(15,4.3),layout='constrained',gridspec_kw={'width_ratios':[1.05,1.05,1]})
        self.plot_likelihood(axes[0],shared,'a  Predict held-out DNA transitions')
        self.plot_example_curves(axes[1])
        self.plot_scatter(axes[2])
        fig.suptitle('CNN-based LTR10 model · original shared-site diagnostic · frozen epoch 37',fontsize=14,weight='bold')
        fig.supxlabel('3,012 directions / 1,506 cherries · branch holdout · 99.9% of test source rows are LTR10F',fontsize=10)
        self.save(fig,'cnn_peint_figure2ab')
        fig,ax = plt.subplots(figsize=(6,4),layout='constrained')
        self.plot_likelihood(ax,joint,'Complete targets: distance-input control',joint_bits=True)
        self.save(fig,'complete_sequence_comparison')
        fig,ax = plt.subplots(figsize=(6,4),layout='constrained')
        self.plot_likelihood(ax,shared,'Shared aligned positions: diagnostic')
        self.save(fig,'shared_aligned_site_diagnostic')
        fig,ax = plt.subplots(figsize=(5,5),layout='constrained')
        self.plot_scatter(ax,logarithmic=True)
        self.save(fig,'distance_recovery_log_axes')
        bases = sum(int(r['target_length']) for r in self.rows)
        shared_n = sum(int(r['shared_bases']) for r in self.rows)
        names = {'cnn':'cnn_joint_nll','classical_indel':'baseline_joint_nll',
                 'cnn_fixed_distance':'cnn_fixed_distance_joint_nll','cnn_zero_distance':'cnn_zero_distance_joint_nll'}
        scores = {name:math.fsum(float(r[key]) for r in self.rows)/math.log(2)/bases for name,key in names.items()}
        assert abs(scores['cnn']-self.receipt['cnn_joint_bpb']) < 1e-12
        def metrics(prediction,mask=None):
            x,y = self.reference,prediction
            if mask is not None:
                x,y=x[mask],y[mask]
            return dict(pairs=len(x),pearson_r=float(pearsonr(x,y).statistic),
                spearman_rho=float(spearmanr(x,y).statistic),mean_absolute_error=float(np.abs(x-y).mean()),
                median_absolute_error=float(np.median(np.abs(x-y))),mean_signed_error=float((y-x).mean()),
                root_mean_square_error=float(np.sqrt(np.mean((x-y)**2))))
        summary = dict(status='complete',directed_rows=len(self.rows),unordered_pairs=len(self.estimates),
            main_panel_a=self.figure_config['main_panel_a'],figure_config_sha256=digest(HERE/'config/figure.yaml'),
            shared_scored_bases=shared_n,total_target_DNA_bases=bases,joint_bpb=scores,
            geometric_shared_site_probabilities={name:math.exp(sum(float(r[key]) for r in self.rows)/shared_n)
                for name,key in [('cnn','cnn_shared_log_probability'),('jc69','jc69_shared_log_probability'),
                                 ('uniform','uniform_shared_log_probability'),
                                 ('cnn_DNA_conditioned','cnn_shared_DNA_conditioned_log_probability')]},
            distance_recovery=metrics(self.predicted),
            distance_recovery_positive_reference=metrics(self.predicted,self.reference>0),
            classical_JC69_aligned_distance_recovery=metrics(self.classical),
            estimates_at_zero=int((self.predicted==0).sum()),reference_distances_zero=int((self.reference==0).sum()),
            estimates_at_upper_bound=int((self.predicted==self.receipt['search_upper_bound']).sum()),
            estimates_beyond_training_max=int((self.predicted>self.receipt['training_max_distance']).sum()),
            predicted_distance_quantiles=np.quantile(self.predicted,[0,.01,.25,.5,.75,.95,.99,1]).tolist(),
            test_source_subfamilies=dict(Counter(r['source_subfamily'] for r in self.rows)),
            plot_script_sha256=digest(__file__),receipt_sha256=digest(self.output/'receipt.json'),
            refinement_receipt_sha256=digest(self.output/'refinement_receipt.json'),
            limitations=['Single LTR10 branch holdout, not unseen-family generalization',
                         'Reference tree inferred from whole cohort before splitting',
                         'Primary panel a scores full observed target DNA and termination; shared-site results are diagnostic',
                         'END denotes the observed interval boundary, not necessarily a biological LTR end',
                         'Pointwise pair-bootstrap bands are descriptive, not phylogenetically independent CIs'])
        (self.output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
        print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    BenchmarkFigures().run()
