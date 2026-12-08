"""Build the planned full-league 2001-2020 award dataset.

This script is intentionally separate from the verified compact experiment. It downloads
a public copy of the Kaggle-derived Basketball-Reference player-season dataset, creates
pre-vote candidate pools, and labels MVP, DPOY, and ROTY winners without using final vote
rank to select candidates. Expanded results should only be added to the report after the
external data and winner joins have been run and audited end-to-end.

Primary statistics source documented by the public repository:
https://github.com/nvellanki11/NBA_Stats_and_MVP_Predictor
Original Kaggle dataset: orelsorekml/nba-player-stats-including-mvp-share
DPOY and ROTY winner labels are from NBA.com award-history pages.
"""
from pathlib import Path
from urllib.request import urlretrieve
import unicodedata
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'data'/'external_full_player_stats_1991_2020.csv'
OUT=ROOT/'data'/'nba_award_full_league_2001_2020.csv'
URL='https://raw.githubusercontent.com/nvellanki11/NBA_Stats_and_MVP_Predictor/main/original_data/NBA_stats_including_MVP.csv'

DPOY_WINNERS={
2001:'Dikembe Mutombo',2002:'Ben Wallace',2003:'Ben Wallace',2004:'Ron Artest',2005:'Ben Wallace',
2006:'Ben Wallace',2007:'Marcus Camby',2008:'Kevin Garnett',2009:'Dwight Howard',2010:'Dwight Howard',
2011:'Dwight Howard',2012:'Tyson Chandler',2013:'Marc Gasol',2014:'Joakim Noah',2015:'Kawhi Leonard',
2016:'Kawhi Leonard',2017:'Draymond Green',2018:'Rudy Gobert',2019:'Rudy Gobert',2020:'Giannis Antetokounmpo'}
ROTY_WINNERS={
2001:'Mike Miller',2002:'Pau Gasol',2003:"Amar'e Stoudemire",2004:'LeBron James',2005:'Emeka Okafor',
2006:'Chris Paul',2007:'Brandon Roy',2008:'Kevin Durant',2009:'Derrick Rose',2010:'Tyreke Evans',
2011:'Blake Griffin',2012:'Kyrie Irving',2013:'Damian Lillard',2014:'Michael Carter-Williams',
2015:'Andrew Wiggins',2016:'Karl-Anthony Towns',2017:'Malcolm Brogdon',2018:'Ben Simmons',
2019:'Luka Doncic',2020:'Ja Morant'}

KEEP_RENAME={
    'Player':'player','Pos_x':'position','Age_x':'age','Tm':'team','G_x':'G','GS':'GS','MP_x':'MP',
    'PTS':'PTS','TRB':'TRB','AST':'AST','STL':'STL','BLK':'BLK','FG%':'FG_pct','3P%':'TP_pct','FT%':'FT_pct',
    'PER':'PER','TS%':'TS_pct','OWS':'OWS','DWS':'DWS','WS':'WS','WS/48':'WS48','OBPM':'OBPM','DBPM':'DBPM',
    'BPM':'BPM','VORP':'VORP','USG%':'USG_pct','W/L%':'team_win_pct','Share':'mvp_vote_share','Year':'season_end'
}

def norm_name(x):
    s=str(x).replace('’',"'").replace('´',"'")
    return ''.join(c for c in unicodedata.normalize('NFKD',s) if not unicodedata.combining(c)).strip().lower()

# Some source datasets retroactively use a player's later legal/name change
# for earlier seasons. Keep award-history names readable above, then map them
# to the player name actually used by the statistics source.
SOURCE_NAME_ALIASES = {
    norm_name('Ron Artest'): norm_name('Metta World Peace'),
}

def source_player_key(name):
    key = norm_name(name)
    return SOURCE_NAME_ALIASES.get(key, key)

def download_if_needed():
    if RAW.exists() and RAW.stat().st_size>100_000:
        return
    print('Downloading public player-season dataset...')
    urlretrieve(URL,RAW)

def main():
    download_if_needed()
    raw=pd.read_csv(RAW)
    missing=[c for c in KEEP_RENAME if c not in raw.columns]
    if missing: raise RuntimeError(f'Missing expected columns: {missing}')
    d=raw[list(KEEP_RENAME)].rename(columns=KEEP_RENAME).copy()
    d=d[(d.season_end>=1991)&(d.season_end<=2020)].copy()
    d['player_key']=d.player.map(norm_name)
    # Dataset has one season-level row per player; if duplicates appear, keep the row with most games.
    d=d.sort_values(['player_key','season_end','G'],ascending=[True,True,False]).drop_duplicates(['player_key','season_end'])
    first_year=d.groupby('player_key').season_end.min().rename('first_year')
    d=d.join(first_year,on='player_key')
    d['is_rookie']=(d.season_end==d.first_year).astype(int)

    out=[]
    for year in range(2001,2021):
        season=d[d.season_end==year].copy()
        if season.empty: continue
        # Pre-vote eligibility rule: at least half of the maximum games played that season.
        min_g=max(20,int(np.floor(season.G.max()*0.50)))
        general=season[season.G>=min_g].copy()

        # MVP: winner can be derived from the included MVP share field, but share is never retained as a feature.
        mvp=general.copy(); mvp['award']='MVP'; mvp['winner']=0
        if (mvp.mvp_vote_share.fillna(0)>0).any():
            winner_idx=mvp.mvp_vote_share.fillna(-1).idxmax(); mvp.loc[winner_idx,'winner']=1
        else:
            raise RuntimeError(f'No MVP voting share found for {year}')
        out.append(mvp)

        # DPOY: full eligible pool; winner label comes from NBA award history, not candidate selection.
        dp=general.copy(); dp['award']='DPOY'; dp['winner']=(dp.player_key==source_player_key(DPOY_WINNERS[year])).astype(int)
        if dp.winner.sum()!=1: raise RuntimeError(f'DPOY winner match failed for {year}: {DPOY_WINNERS[year]}')
        out.append(dp)

        # ROTY: all observed first-year players with at least 20 games, not the eventual vote-getters.
        rt=season[(season.is_rookie==1)&(season.G>=20)].copy(); rt['award']='ROTY'
        rt['winner']=(rt.player_key==source_player_key(ROTY_WINNERS[year])).astype(int)
        if rt.winner.sum()!=1: raise RuntimeError(f'ROTY winner match failed for {year}: {ROTY_WINNERS[year]}')
        out.append(rt)

    final=pd.concat(out,ignore_index=True)
    # Remove outcome information and helper columns from model-ready export.
    final=final.drop(columns=['mvp_vote_share','player_key','first_year'],errors='ignore')
    final['season']=final.season_end.map(lambda y:f'{y-1}-{str(y)[-2:]}')
    cols=['season','season_end','award','winner','player','position','age','team','is_rookie','G','GS','MP','PTS','TRB','AST','STL','BLK',
          'FG_pct','TP_pct','FT_pct','PER','TS_pct','OWS','DWS','WS','WS48','OBPM','DBPM','BPM','VORP','USG_pct','team_win_pct']
    final=final[cols].sort_values(['season_end','award','player']).reset_index(drop=True)
    OUT.parent.mkdir(exist_ok=True)
    final.to_csv(OUT,index=False)
    print(f'Wrote {len(final):,} rows to {OUT}')
    print(final.groupby('award').agg(rows=('player','size'),seasons=('season_end','nunique'),winners=('winner','sum')))

if __name__=='__main__': main()
