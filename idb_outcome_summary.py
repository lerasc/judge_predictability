"""
Summary statistics of case outcomes in the raw IDB civil data (response to the reviewer, Comment 8).

Run locally, where the raw IDB files are available:

    python idb_outcome_summary.py /path/to/IDB/raw/

The script applies the same restrictions as preprocess_IDB_data.py (cases filed after 1 January 1977 and terminated
before 2020) and reports the share of each value of the IDB variable JUDGMENT: plaintiff (1), defendant (2), both (3),
unknown (4), and missing (-9, -8, 0), overall and by case type (NOS codes, aggregated as in the paper if the mapping is
available). The overall shares fill the placeholder in the response to Comment 8; the shares by case type are optional.
"""

import sys
import pandas as pd


def idb_outcome_summary( path ):
    """
    Load the two raw IDB civil files from the folder path and return the outcome shares overall and by NOS code.
    """

    kw   =  dict( sep='\t', usecols=['FILEDATE', 'TERMDATE', 'NOS', 'JUDGMENT'], parse_dates=['FILEDATE', 'TERMDATE'] )
    cv   =  pd.concat([ pd.read_csv( path + 'Civil 1970 to 1987.zip', **kw ),
                        pd.read_csv( path + 'cv88on_0.zip', encoding='latin1', **kw ) ])
    cv   =  cv[ (cv['FILEDATE'] > '1977-01-01') & (cv['TERMDATE'] < '2020-01-01') ]

    lab  = { 1: 'plaintiff', 2: 'defendant', 3: 'both', 4: 'unknown' }
    cv['outcome'] = cv['JUDGMENT'].map(lab).fillna('missing')

    overall = cv['outcome'].value_counts( normalize=True ).round(3)
    by_nos  = pd.crosstab( cv['NOS'], cv['outcome'], normalize='index' ).round(3)

    return len(cv), overall, by_nos


if __name__ == '__main__':

    path              =  sys.argv[1] if len(sys.argv) > 1 else 'add/path/to/IDB/raw/'
    n, overall, by_nos =  idb_outcome_summary( path if path.endswith('/') else path + '/' )

    print( f'IDB civil cases filed 1977-2019: {n:,}' )
    print( overall )
    by_nos.to_csv( 'idb_outcome_shares_by_nos.csv' )
    print( 'Shares by NOS code written to idb_outcome_shares_by_nos.csv' )
