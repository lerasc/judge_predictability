"""
Additional analyses for the revision of the paper (response to the reviewer of Artificial Intelligence and Law).

All functions read the same features.parquet as the other files of this repository. Because the citation features
(2,530 columns) are identical for all cases of a judge, we do not load them case by case, which would require more
than 16GB of memory. Instead, we load the non-citation columns and a judge-level citation matrix, and we map the
latter back to cases where needed. Fitting the NMF on case-level rows is equivalent to fitting it on the judge-level
matrix with each judge's row multiplied by the square root of the judge's number of cases, which is what we do here.

Each function writes its results to data/revision/ and returns them. Run the file to reproduce all results.
"""

import numpy             as np
import pandas            as pd
import pyarrow.parquet   as pq
import statsmodels.api   as sm

from scipy.stats             import norm, binomtest
from sklearn.decomposition   import NMF
from sklearn.preprocessing   import StandardScaler
from sklearn.model_selection import train_test_split, GroupKFold
from sklearn.metrics         import accuracy_score

from routines import get_project_folder, balanced_downsample, train_classifier, binomial_confidence_interval
from routines import false_discovery_correction


CITE_PREFIX = 'cite_count_case_'
BIO         = [ 'party_republican', 'promoted', 'gender_male', 'experience', 'workload', 'win_rate' ]
CONTINUOUS  = [ 'experience', 'workload', 'win_rate' ]
BASE_COLS   = [ 'subset', 'decision_date', 'case_type', 'judgement', 'judgement_confidence', 'judgement_ground_truth',
                'circuit' ] + BIO


########################################################################################################################
# Data loading.
########################################################################################################################

def load_base_features( confidence_th=0.4 ):
    """
    Load all non-citation columns for cases whose outcome classification deviates by at least confidence_th from 0.5
    (as in routines.load_raw_features). Adds a column 'has_cites' that is False for the early-career cases whose
    citation features are missing, i.e. the cases used to construct the citation histories.
    """

    dir  =  get_project_folder('data/features/', create=False)
    cols =  BASE_COLS + [ 'CAP_ID', 'judge_id', 'date' ]
    df   =  pd.read_parquet( f'{dir}features.parquet', columns=cols ).reset_index()
    df   =  df.loc[ :, ~df.columns.duplicated() ]
    df   =  df[ (df['judgement_confidence'] - 0.5).abs() >= confidence_th ].copy()

    df['judgement'] =  df['judgement'].astype(int)
    df['year']      =  df['decision_date'].dt.year
    df['decade']    = (df['year'] // 10) * 10
    df['has_cites'] =  df['judge_id'].isin( load_judge_citations().index ) & ~df['CAP_ID'].isin( early_career_cases() )

    return df


def _build_citation_cache( ):
    """
    Read the citation columns in batches and store (i) the judge-level citation matrix and (ii) the CAP_IDs of cases
    without citation features. We check that the citation features are identical across the cases of each judge.
    """

    dir    =  get_project_folder('data/features/', create=False)
    out    =  get_project_folder('data/revision/', create=True)
    pf     =  pq.ParquetFile( f'{dir}features.parquet' )
    names  = [ n for n in pf.schema_arrow.names if n.startswith(CITE_PREFIX) ]
    rows   =  {}                                                             # judge_id -> citation vector
    empty  = []                                                              # CAP_IDs without citation features

    for b in pf.iter_batches( batch_size=20000, columns=names + ['judge_id', 'CAP_ID'] ):

        jid  =  b.column('judge_id').to_numpy()
        cap  =  b.column('CAP_ID').to_numpy()
        X    =  np.column_stack([ b.column(n).to_numpy(zero_copy_only=False).astype(np.float32) for n in names ])
        nan  =  np.isnan(X).all(axis=1)
        empty += list( cap[nan] )

        for j, x in zip( jid[~nan], X[~nan] ):
            if j in rows: assert np.array_equal( rows[j], x ), f'citation features vary within judge {j}'
            else:         rows[j] = x

    J = pd.DataFrame( np.vstack(list(rows.values())), index=pd.Index(list(rows.keys()), name='judge_id'),
                      columns=[ n.replace(CITE_PREFIX, '') for n in names ] )
    J.to_parquet( f'{out}judge_citations.parquet' )
    pd.Series( empty, name='CAP_ID' ).to_frame().to_parquet( f'{out}early_career_cases.parquet' )


def load_judge_citations( ):
    """
    Return the judge-level citation matrix (one row per judge, one column per cited case). Rows sum to one.
    """

    out = get_project_folder('data/revision/', create=True)
    try:    return pd.read_parquet( f'{out}judge_citations.parquet' )
    except FileNotFoundError:
        _build_citation_cache()
        return pd.read_parquet( f'{out}judge_citations.parquet' )


def early_career_cases( ):
    """
    Return the CAP_IDs of the cases without citation features (the first 10% of each judge's cases).
    """

    out = get_project_folder('data/revision/', create=True)
    try:    return set( pd.read_parquet( f'{out}early_career_cases.parquet' )['CAP_ID'] )
    except FileNotFoundError:
        _build_citation_cache()
        return set( pd.read_parquet( f'{out}early_career_cases.parquet' )['CAP_ID'] )


def nmf_embeddings( judges_fit, case_counts=None, k=30, seed=0 ):
    """
    Fit an NMF with k components on the citation rows of the judges in judges_fit and return the embeddings of all
    judges. If case_counts (a Series indexed by judge) is given, each judge is weighted by its number of cases, which
    is equivalent to fitting the NMF on case-level rows as in case_classifications.load_features.
    """

    J  =  load_judge_citations().astype(np.float64)
    Jf =  J.loc[ judges_fit ]
    if case_counts is not None: Jf = Jf.mul( np.sqrt( case_counts.reindex(Jf.index).values ), axis=0 )

    nmf = NMF( n_components=k, max_iter=1000, random_state=seed )
    _   = nmf.fit( Jf.values )
    W   = nmf.transform( J.values )

    return pd.DataFrame( W, index=J.index, columns=[ f'NMF_dim_{i}' for i in range(k) ] )


def _controls( df ):
    """
    Control variables as in case_classifications.load_features: circuit dummies and the decision date.
    """

    C = pd.get_dummies( df['circuit'], prefix='circuit' ).astype(float)
    C['decision_date'] = df['decision_date'].astype('int64') / 10**15
    return C


def _standardize( IS, OS, cols ):
    """
    Standardize the columns cols of IS and OS with mean and standard deviation of IS.
    """

    IS, OS = IS.copy(), OS.copy()
    if len(cols) == 0: return IS, OS
    SS          =  StandardScaler().fit( IS[cols] )
    IS[cols]    =  SS.transform( IS[cols] )
    OS[cols]    =  SS.transform( OS[cols] )
    return IS, OS


########################################################################################################################
# 1. Summary statistics of the labels (Comments on IDB outcomes, the confidence threshold and pre-1970 cases).
########################################################################################################################

def label_summary( ):
    """
    Summary statistics on the outcome labels: (i) outcome shares among the cases mapped to the IDB, (ii) the share of
    plaintiff wins among validation cases above and below the confidence threshold, (iii) accuracy of the retained
    labels separately for plaintiff wins and losses, (iv) the share of cases decided before 1970.
    """

    df   =  load_base_features( confidence_th=0.0 )
    kept = (df['judgement_confidence'] - 0.5).abs() >= 0.4
    lab  =  df[ df['subset'].isin(['train', 'validation']) ]
    val  =  df[ df['subset'] == 'validation' ]
    vk   =  val[ kept[val.index] ]
    res  =  {}

    res['n cases (all)']                       =  len(df)
    res['n cases (retained, tau=0.4)']         =  int(kept.sum())
    res['n cases mapped to IDB (train+val)']   =  len(lab)
    res['n validation cases']                  =  len(val)
    res['IDB plaintiff win share (mapped)']    =  lab['judgement_ground_truth'].mean()
    res['IDB win share validation, retained']  =  vk['judgement_ground_truth'].mean()
    res['IDB win share validation, dropped']   =  val[ ~kept[val.index] ]['judgement_ground_truth'].mean()
    res['share of validation cases retained']  =  len(vk) / len(val)
    res['accuracy retained validation']        = (vk['judgement'] == vk['judgement_ground_truth']).mean()
    res['accuracy retained, true wins']        = (vk[vk['judgement_ground_truth']==1]['judgement'] == 1).mean()
    res['accuracy retained, true losses']      = (vk[vk['judgement_ground_truth']==0]['judgement'] == 0).mean()
    res['predicted win share retained validation'] = vk['judgement'].mean()
    res['plaintiff win share (retained, all)'] =  df[kept]['judgement'].mean()
    res['share retained decided before 1977']  = (df[kept]['year'] < 1977).mean()
    res['n judges (retained)']                 =  df[kept]['judge_id'].nunique()

    by_type = lab.groupby('case_type')['judgement_ground_truth'].agg(['size', 'mean'])
    by_type.columns = [ 'n mapped cases', 'IDB plaintiff win share' ]

    out = get_project_folder('data/revision/', create=True)
    pd.Series(res).to_csv( f'{out}label_summary.csv' )
    by_type.to_csv(        f'{out}label_summary_by_case_type.csv' )

    return pd.Series(res), by_type


########################################################################################################################
# 2. Dispersion of win rates across judges (Figure 1) with a stratified null model.
########################################################################################################################

def _dispersion_stats( df, label, min_cases, rng, n_perm ):
    """
    For judges with more than min_cases cases, compute the share of judges whose win rate deviates significantly (10%
    level, two-sided) from (i) the pooled win rate (binomial test, as in Figure 1) and (ii) a judge-specific expected
    win rate given the case type, circuit and decade of each of the judge's cases (normal approximation of the
    Poisson-binomial distribution). The null distribution of (ii) is obtained by permuting outcomes across cases
    within each case type x circuit x decade cell, which preserves case composition but removes any judge effect.
    """

    df     =  df.copy()
    cell   = [ 'case_type', 'circuit', 'decade' ]
    counts =  df.groupby('judge_id')[label].transform('size')
    df     =  df[ counts > min_cases ]

    def stratified_share( y ):
        p    =  y.groupby( [df[c] for c in cell] ).transform('mean')        # expected win probability per case
        g    =  pd.DataFrame({ 'y': y, 'p': p, 'v': p*(1-p), 'j': df['judge_id'] }).groupby('j').sum()
        z    = (g['y'] - g['p']) / np.sqrt( g['v'].clip(lower=1e-12) )
        return ( 2*norm.sf(z.abs()) <= 0.10 ).mean()

    bl      =  df[label].mean()
    pooled  =  df.groupby('judge_id')[label].agg(['sum', 'size'])
    pooled  = ( pooled.apply( lambda r: binomtest( int(r['sum']), int(r['size']), bl ).pvalue, axis=1 ) <= 0.10 ).mean()
    strat   =  stratified_share( df[label] )

    keys    =  df[cell].astype(str).agg('|'.join, axis=1)
    nulls   = []
    for _ in range(n_perm):
        y      =  df[label].copy()
        y[:]   =  df.groupby(keys)[label].transform( lambda s: rng.permutation(s.values) ).values
        nulls += [ stratified_share(y) ]

    return { 'n judges': df['judge_id'].nunique(), 'n cases': len(df), 'baseline win rate': bl,
             'share significant, pooled baseline': pooled, 'share significant, stratified': strat,
             'stratified, permutation null (mean)': np.mean(nulls),
             'stratified, permutation null (95th pct)': np.percentile(nulls, 95) }


def win_rate_dispersion( min_cases=20, n_perm=20, seed=0 ):
    """
    Repeat the analysis of Figure 1 for several variants: the main sample (tau=0.4), lower confidence thresholds,
    cases decided from 1977 onwards (the first year of the IDB records used for training), and the IDB labels of the mapped cases instead of the machine labels.
    """

    rng   =  np.random.default_rng(seed)
    all_  =  load_base_features( confidence_th=0.0 )
    tau   = (all_['judgement_confidence'] - 0.5).abs()
    res   =  {}

    for th in [ 0.4, 0.3, 0.2 ]:
        res[f'machine labels, tau={th}'] = _dispersion_stats( all_[tau >= th], 'judgement', min_cases, rng, n_perm )

    post = all_[ (tau >= 0.4) & (all_['year'] >= 1977) ]                 # IDB records used start in 1977
    res['machine labels, tau=0.4, from 1977'] = _dispersion_stats( post, 'judgement', min_cases, rng, n_perm )

    lab  =  all_[ all_['subset'].isin(['train', 'validation']) ].copy()
    lab['judgement_ground_truth'] = lab['judgement_ground_truth'].astype(int)
    res['IDB labels, all mapped cases'] = _dispersion_stats( lab, 'judgement_ground_truth', min_cases, rng, n_perm )

    res = pd.DataFrame(res).T
    out = get_project_folder('data/revision/', create=True)
    res.to_csv( f'{out}win_rate_dispersion.csv' )

    return res


########################################################################################################################
# 3. Label errors at the judge level.
########################################################################################################################

def judge_level_label_errors( min_cases=20 ):
    """
    On the cases mapped to the IDB and retained at tau=0.4, compare each judge's win rate computed from the machine
    labels with the win rate computed from the IDB labels, and test whether the net labeling error (machine minus IDB)
    varies across judges more than expected if errors were unrelated to the judge (chi-square test of homogeneity of
    the net error rate).
    """

    df  =  load_base_features( confidence_th=0.4 )
    df  =  df[ df['subset'].isin(['train', 'validation']) ].copy()
    df['err'] = df['judgement'] - df['judgement_ground_truth']                     # +1 false win, -1 false loss

    g   =  df.groupby('judge_id').agg( n=('err', 'size'), machine=('judgement', 'mean'),
                                       idb=('judgement_ground_truth', 'mean'), net=('err', 'mean'),
                                       false_win=('err', lambda e: (e==1).sum()), false_loss=('err', lambda e: (e==-1).sum()) )
    g   =  g[ g['n'] > min_cases ]

    # Homogeneity test: under judge-independent errors, the number of false wins and false losses of each judge are
    # multinomial with common rates. We test the false-win and false-loss counts with a chi-square statistic.
    from scipy.stats import chi2
    res = { 'n judges': len(g), 'n cases': int(g['n'].sum()),
            'corr(machine, IDB win rate)': g['machine'].corr(g['idb']),
            'mean abs diff win rate': (g['machine'] - g['idb']).abs().mean(),
            'sd of judge net error': g['net'].std() }

    for col in [ 'false_win', 'false_loss' ]:
        r      =  g[col].sum() / g['n'].sum()
        exp    =  g['n'] * r
        stat   = ( (g[col] - exp)**2 / (exp * (1 - r)) ).sum()
        res[f'{col} rate']           = r
        res[f'{col} chi2 p-value']   = chi2.sf( stat, df=len(g)-1 )

    # Does the net error correlate with the judge's (IDB) win rate? Positive correlation would inflate dispersion.
    res['corr(net error, IDB win rate)'] = g['net'].corr( g['idb'] )

    out = get_project_folder('data/revision/', create=True)
    pd.Series(res).to_csv( f'{out}judge_level_label_errors.csv' )

    return pd.Series(res)


########################################################################################################################
# 4. Logistic regressions of Appendices E and I with standard errors clustered by judge.
########################################################################################################################

def _regression_sample( case_type, feat, seed=0, test_size=0.25 ):
    """
    Construct the balanced regression sample as in case_classifications.classify_one_feature_constellation
    (generic split, standardization on the training part, NMF fitted on the training part, balancing, then training
    and test parts combined). Returns features X, outcome y and judge ids.
    """

    df  =  load_base_features( confidence_th=0.4 )
    df  =  df[ df['case_type'] == case_type ]
    df  =  df[ df['has_cites'] ] if feat == 'cite_count' else df.dropna( subset=BIO )

    IS, OS = train_test_split( df, test_size=test_size, random_state=seed, shuffle=True )

    if feat == 'bio':
        XI, XO   =  pd.concat([ IS[BIO], _controls(IS) ], axis=1), pd.concat([ OS[BIO], _controls(OS) ], axis=1)
        XI, XO   =  _standardize( XI, XO, [ 'decision_date' ] + CONTINUOUS )
    else:
        W        =  nmf_embeddings( IS['judge_id'].unique(), IS['judge_id'].value_counts(), seed=seed )
        EI, EO   =  W.loc[ IS['judge_id'] ].set_index(IS.index), W.loc[ OS['judge_id'] ].set_index(OS.index)
        XI, XO   =  pd.concat([ EI, _controls(IS) ], axis=1), pd.concat([ EO, _controls(OS) ], axis=1)
        XI, XO   =  _standardize( XI, XO, [ 'decision_date' ] + list(W.columns) )

    XO  =  XO.reindex( columns=XI.columns, fill_value=0.0 )
    I   =  balanced_downsample( pd.concat([ XI, IS[['judgement', 'judge_id']] ], axis=1), seed=seed )
    O   =  balanced_downsample( pd.concat([ XO, OS[['judgement', 'judge_id']] ], axis=1), seed=seed )
    D   =  pd.concat([ I, O ], axis=0 )
    X   =  D.drop( columns=['judgement', 'judge_id', 'circuit_9'], errors='ignore' ).astype(float)

    return X, D['judgement'].astype(float), D['judge_id']


def clustered_regressions( seed=0 ):
    """
    Fit the logistic regressions of Appendix E (biographic features) and Appendix I (citation embeddings) without
    penalty, with conventional and with judge-clustered standard errors. Returns all coefficients.
    """

    rows = []
    for feat in [ 'bio', 'cite_count' ]:
        for ct in [ 'civil_rights', 'contract', 'labor', 'other', 'prisoner_petitions', 'torts' ]:

            X, y, g  =  _regression_sample( ct, feat, seed=seed )
            X        =  sm.add_constant(X)
            naive    =  sm.Logit( y, X ).fit( disp=0 )
            clus     =  sm.Logit( y, X ).fit( disp=0, cov_type='cluster', cov_kwds={'groups': g.values} )

            for v in X.columns:
                rows += [{ 'feat': feat, 'case_type': ct, 'variable': v, 'coef': naive.params[v],
                           'se': naive.bse[v], 'p': naive.pvalues[v], 'se_cluster': clus.bse[v],
                           'p_cluster': clus.pvalues[v], 'n': len(y), 'n_judges': g.nunique(),
                           'pseudo_r2': naive.prsquared }]

    res = pd.DataFrame(rows)
    out = get_project_folder('data/revision/', create=True)
    res.to_csv( f'{out}clustered_regressions.csv', index=False )

    return res


########################################################################################################################
# 5. Judge characteristics and citation embeddings at the judge level (Appendix G).
########################################################################################################################

def judge_characteristics_vs_citations( k=30, seed=0, confidence_th=0.4 ):
    """
    Regress judge characteristics on the citation embeddings at the judge level (one observation per judge), with and
    without controls for the decade of appointment and the circuit. Continuous characteristics are averaged over the
    judge's cases; 'promoted' is 1 if the judge was ever promoted. Reports R^2 (OLS) or McFadden pseudo-R^2 (logit).
    The citation features do not depend on confidence_th, which only changes the cases over which characteristics
    such as the historical win rate are averaged.
    """

    df   =  load_base_features( confidence_th=confidence_th )
    df['appointed'] = df['decision_date'].dt.year - df['experience']
    J    =  df.groupby('judge_id').agg( experience=('experience', 'mean'), workload=('workload', 'mean'),
                                         win_rate=('win_rate', 'mean'), gender_male=('gender_male', 'max'),
                                         party_republican=('party_republican', 'max'), promoted=('promoted', 'max'),
                                         appointed=('appointed', 'median'),
                                         circuit=('circuit', lambda c: c.mode().iloc[0]) )
    W    =  nmf_embeddings( J.index.intersection(load_judge_citations().index), k=k, seed=seed )
    J    =  J.join( W, how='inner' )
    J    =  J[ W.loc[J.index].sum(axis=1) > 0 ]

    E    =  pd.DataFrame( StandardScaler().fit_transform(J[W.columns]), index=J.index, columns=W.columns )
    C    =  pd.concat([ pd.get_dummies( (J['appointed']//10*10).astype(int), prefix='dec', drop_first=True ),
                        pd.get_dummies( J['circuit'], prefix='circ', drop_first=True ) ], axis=1).astype(float)

    def fit( y, X, binary ):
        X = sm.add_constant(X)
        if binary: return sm.Logit( y, X ).fit( disp=0, method='bfgs', maxiter=2000 ).prsquared
        else:      return sm.OLS(   y, X ).fit().rsquared

    rows = []
    for v in [ 'experience', 'gender_male', 'party_republican', 'promoted', 'win_rate', 'workload' ]:
        m   =  J[v].notna()
        b   =  v not in CONTINUOUS
        rows += [{ 'variable': v, 'n judges': int(m.sum()),
                   'R2 embeddings':              fit( J.loc[m, v], E[m], b ),
                   'R2 controls':                fit( J.loc[m, v], C[m], b ),
                   'R2 embeddings + controls':   fit( J.loc[m, v], pd.concat([E[m], C[m]], axis=1), b ) }]

    res = pd.DataFrame(rows).set_index('variable')
    res['incremental R2 of embeddings'] = res['R2 embeddings + controls'] - res['R2 controls']

    out = get_project_folder('data/revision/', create=True)
    res.to_csv( f'{out}judge_characteristics_vs_citations_tau={confidence_th}.csv' )

    return res


########################################################################################################################
# 6. Do citation embeddings do more than identify judges? (judge-indicator benchmark and held-out judges)
########################################################################################################################

def _fit_predict( IS, OS, feats, seed, method='GB' ):
    """
    Balance training and test data, fit the classifier of the paper (gradient boost by default) on the columns feats,
    and return out-of-sample predictions (one row per test case, with judge_id).
    """

    I   =  balanced_downsample( IS, seed=seed )
    O   =  balanced_downsample( OS, seed=seed )
    preds, _ = train_classifier( I[feats].astype(float), I['judgement'], O[feats].astype(float), O['judgement'],
                                 method=method )
    preds['judge_id'] = O['judge_id']

    return preds


def _design( df, IS_idx, seed, judges=False ):
    """
    Feature matrix for df: NMF citation embeddings fitted on the training cases (weighted by the number of cases per
    judge), biographic features, controls and, if judges is True, judge indicators. Continuous features are
    standardized on the training cases. Returns the matrix and the column names of each feature group.
    """

    IS  =  df.loc[IS_idx]
    W   =  nmf_embeddings( IS['judge_id'].unique(), IS['judge_id'].value_counts(), seed=seed )
    E   =  W.loc[ df['judge_id'] ].set_index(df.index)
    J   =  pd.get_dummies( df['judge_id'], prefix='judge' ).astype(np.float32) if judges else pd.DataFrame(index=df.index)
    C   =  _controls(df)
    D   =  pd.concat([ df[['judgement', 'judge_id'] + BIO], E, J, C ], axis=1)

    groups = { 'citations': list(W.columns), 'bio': BIO, 'judges': list(J.columns), 'controls': list(C.columns) }
    scale  = [ 'decision_date' ] + CONTINUOUS + list(W.columns)

    return D, groups, scale


def judge_identity_tests( seeds=(0, 1), test_size=0.25 ):
    """
    For each case type, compare out-of-sample accuracies of classifiers trained on different feature groups, always
    together with the control variables (circuit and decision date):
      - controls only,
      - biographic features (as in the paper),
      - citation embeddings (as in the paper),
      - judge indicators (one dummy per judge), i.e. a pure judge lookup,
      - citation embeddings and judge indicators.
    The comparisons are run (i) with a random split of cases, so that judges appear in training and test data, as in
    the paper, and (ii) with entire judges held out, so that the classifier has never seen any case of a test judge
    (judge indicators are then uninformative and omitted). Gradient boost (GB) is the classifier of the paper; we also
    report the L2-penalized logistic regression (LR), which is the natural model for judge indicators. All models use
    the same cases: those with citation features and biographic features.
    """

    base =  load_base_features( confidence_th=0.4 )
    base =  base[ base['has_cites'] ].dropna( subset=BIO )
    rows = []

    for ct, df in base.groupby('case_type'):
        for seed in seeds:
            for split in [ 'cases', 'judges' ]:

                if split == 'cases':
                    IS_idx, OS_idx = train_test_split( df.index, test_size=test_size, random_state=seed, shuffle=True )
                else:
                    tr_j, _        = train_test_split( df['judge_id'].unique(), test_size=test_size, random_state=seed )
                    IS_idx, OS_idx = df.index[ df['judge_id'].isin(tr_j) ], df.index[ ~df['judge_id'].isin(tr_j) ]

                D, grp, scale  =  _design( df, IS_idx, seed, judges=(split == 'cases') )
                IS, OS         =  _standardize( D.loc[IS_idx], D.loc[OS_idx], scale )
                ctrl           =  grp['controls']
                models         = { 'controls': ctrl, 'bio': grp['bio'] + ctrl, 'citations': grp['citations'] + ctrl }
                if split == 'cases':
                    models.update({ 'judge indicators': grp['judges'] + ctrl,
                                    'citations + judge indicators': grp['citations'] + grp['judges'] + ctrl })

                for name, feats in models.items():
                    for method in [ 'GB', 'LR' ]:
                        p     =  _fit_predict( IS, OS, feats, seed, method=method )
                        rows += [{ 'case_type': ct, 'seed': seed, 'split': split, 'model': name, 'method': method,
                                   'accuracy': accuracy_score( p['true'], p['predicted'] ), 'n_test': len(p) }]

    res = pd.DataFrame(rows)
    out = get_project_folder('data/revision/', create=True)
    res.to_csv( f'{out}judge_identity_tests.csv', index=False )

    return res


def per_judge_predictability( split='judges', features='citations', n_folds=4, seed=0, mc=50, th=0.025, nr=30 ):
    """
    Repeat the per-judge analysis of Figure 5 (classification_analysis.examine_predicability_per_judge).

    split:      'within' splits each judge's cases into n_folds folds and predicts each fold with a classifier trained
                on the other folds, so that every judge appears in the training data, as in the paper. 'judges' splits
                the judges into n_folds groups and predicts the cases of each group with a classifier trained on the
                other groups, so that predictions are made for judges the classifier has never seen. In both cases,
                every case is predicted exactly once. (The paper pooled the test predictions of five random splits,
                in which some cases appear more than once.)
    features:   'citations' (citation embeddings and controls, as in the paper) or 'controls' (circuit and decision
                date only), to separate the contribution of the citation features from that of the controls.
    """

    base  =  load_base_features( confidence_th=0.4 )
    base  =  base[ base['has_cites'] ]
    preds = []

    for ct, df in base.groupby('case_type'):

        if split == 'judges':
            folds = [ (df.index[a], df.index[b]) for a, b in GroupKFold( n_splits=n_folds ).split( df, groups=df['judge_id'] ) ]
        else:
            rng   =  np.random.default_rng(seed)
            fold  =  df.groupby('judge_id')['judgement'].transform( lambda g: rng.permutation(len(g)) % n_folds )
            folds = [ (df.index[fold != f], df.index[fold == f]) for f in range(n_folds) ]

        for IS_idx, OS_idx in folds:
            D, grp, scale = _design( df, IS_idx, seed )
            feats         = ( grp['citations'] if features == 'citations' else [] ) + grp['controls']
            IS, OS        = _standardize( D.loc[IS_idx], D.loc[OS_idx], scale )
            I             = balanced_downsample( IS, seed=seed )
            p, _          = train_classifier( I[feats].astype(float), I['judgement'], OS[feats].astype(float),
                                              OS['judgement'], method='GB' )
            p['judge_id'] = OS['judge_id']
            preds        += [ p ]

    preds = pd.concat(preds)
    out   = get_project_folder('data/revision/', create=True)
    preds.to_parquet( f'{out}per_judge_predictions_split={split}_features={features}.parquet' )

    infos = []
    for s in range(1, nr+1):
        vals = []
        for judge, sdf in preds.groupby('judge_id'):
            sdf  =  sdf[ (0.5 - sdf['proba']).abs() >= th ]
            sdf  =  balanced_downsample( sdf, target='true', seed=s )
            if len(sdf) < mc: continue
            n       =  len(sdf)
            succ    = (sdf['true'] == sdf['predicted']).sum()
            lb, ub  =  binomial_confidence_interval( n, p=0.5, q=90 )
            cl      = 'over' if succ >= ub else 'under' if succ <= lb else 'undecided'
            pv      =  binomtest( int(succ), n, 0.5, alternative='greater' ).pvalue
            vals   += [ (judge, n, succ/n, cl, pv) ]
        d      =  pd.DataFrame( vals, columns=['judge', 'n', 'accuracy', 'class', 'pvalue'] )
        if len(d) == 0: continue
        bh     =  false_discovery_correction( d['pvalue'], formatted=False )['bh']
        infos += [{ 'n judges': len(d), 'outperform': (d['class']=='over').sum(),
                    'underperform': (d['class']=='under').sum(), 'BH share significant': bh,
                    'mean accuracy': d['accuracy'].mean() }]

    res = pd.DataFrame(infos).describe()
    res.to_csv( f'{out}per_judge_predictability_split={split}_features={features}.csv' )

    return res


########################################################################################################################
# 7. Replication with the IDB labels of the mapped cases.
########################################################################################################################

def idb_label_replication( seeds=(0, 1, 2), test_size=0.25 ):
    """
    On the cases mapped to the IDB (training and validation cases of the text classifier), predict outcomes with the
    biographic features and controls, once with the IDB labels and once with the machine labels of the same cases, and
    report out-of-sample accuracies per case type.
    """

    base  =  load_base_features( confidence_th=0.0 )
    base  =  base[ base['subset'].isin(['train', 'validation']) ].dropna( subset=BIO )
    rows  = []

    for ct, df in base.groupby('case_type'):
        for label in [ 'judgement_ground_truth', 'judgement' ]:
            for seed in seeds:
                IS_idx, OS_idx = train_test_split( df.index, test_size=test_size, random_state=seed, shuffle=True )
                D       =  pd.concat([ df[BIO], _controls(df), df[['judge_id']] ], axis=1)
                D['judgement'] = df[label].astype(int)
                IS, OS  =  _standardize( D.loc[IS_idx], D.loc[OS_idx], [ 'decision_date' ] + CONTINUOUS )
                feats   =  BIO + [ c for c in D.columns if c.startswith('circuit_') ] + [ 'decision_date' ]
                p       =  _fit_predict( IS, OS, feats, seed )
                rows   += [{ 'case_type': ct, 'label': label, 'seed': seed, 'n_test': len(p),
                             'accuracy': accuracy_score( p['true'], p['predicted'] ) }]

    res = pd.DataFrame(rows)
    out = get_project_folder('data/revision/', create=True)
    res.to_csv( f'{out}idb_label_replication.csv', index=False )

    return res


if __name__ == '__main__':

    print( label_summary() )
    print( win_rate_dispersion() )
    print( judge_level_label_errors() )
    print( clustered_regressions() )
    for th in [ 0.4, 0.3, 0.2 ]: print( judge_characteristics_vs_citations( confidence_th=th ) )
    print( judge_identity_tests() )
    for split in [ 'within', 'judges' ]:
        for features in [ 'citations', 'controls' ]:
            print( per_judge_predictability( split=split, features=features ) )
    print( idb_label_replication() )
