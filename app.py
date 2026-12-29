import streamlit as st, pandas as pd, numpy as np, plotly.express as px, plotly.graph_objects as go
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
st.set_page_config(page_title="MandiSense AI",page_icon="🌾",layout="wide",initial_sidebar_state="expanded")
st.markdown("""<style>
[data-testid="stHeader"]{background:#0d1c20!important}[data-testid="stSidebar"] p,[data-testid="stSidebar"] label,[data-testid="stSidebar"] small,[data-testid="stSidebar"] h1{color:#ddf5ea!important}[data-testid="stSidebar"] [role="radiogroup"] label{color:#ddf5ea!important}
.stApp{background:radial-gradient(circle at 85% 5%,#153c34 0%,#0a171b 35%,#091115 75%);color:#e5f5ef}
[data-testid="stSidebar"]{background:#0d1c20;border-right:1px solid #244039}
h1,h2,h3{color:#e8fff4;letter-spacing:-.7px}
.hero{padding:32px;border:1px solid #30604e;border-radius:24px;background:linear-gradient(115deg,#15392e,#102329 70%,#173d32);margin-bottom:24px}
.hero h1{font-size:48px;margin:10px 0;color:#e6fff1}.hero p{color:#a7c9bb;font-size:17px}
.pill{color:#77e6ad;font-size:12px;letter-spacing:2px;font-weight:700}
.metric{padding:20px;border:1px solid #29463e;border-radius:18px;background:linear-gradient(145deg,#152a2a,#101f24);min-height:125px}
.metric small{color:#9ab9b0}.metric strong{display:block;font-size:30px;color:#e8fff5;margin-top:8px}.metric em{font-size:12px;color:#78d9a8;font-style:normal}
.stButton button,.stDownloadButton button{border-radius:12px;border:1px solid #34755c}.block-container{padding-top:2rem}
</style>""",unsafe_allow_html=True)
@st.cache_data
def load():
 from pathlib import Path
 f=Path('data/mandi_prices_2025.csv')
 if f.exists():
  d=pd.read_csv(f); d['Arrival_Date']=pd.to_datetime(d.Arrival_Date); d['Modal_Price']=pd.to_numeric(d.Modal_Price,errors='coerce')
  return d.dropna(subset=['Arrival_Date','Modal_Price']).query('Modal_Price>0')
 f=Path('data/model_dataset.csv')
 if f.exists():
  d=pd.read_csv(f).rename(columns={'date':'Arrival_Date','commodity':'Commodity','price':'Modal_Price'}); d['Arrival_Date']=pd.to_datetime(d.Arrival_Date); d['State']='Uttar Pradesh'; d['Market']='Puwaha'; return d
 st.error('Place mandi_prices_2025.csv or model_dataset.csv in the data folder.'); st.stop()
d=load()
colors={'Onion':'#b78bff','Potato':'#f4bd67','Tomato':'#ff837d'}
layout=dict(paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',font_color='#b6d1c7',margin=dict(l=15,r=15,t=35,b=20),hovermode='x unified',legend=dict(orientation='h'))
def show(fig):
 fig.update_layout(**layout); fig.update_xaxes(gridcolor='#263c3a'); fig.update_yaxes(gridcolor='#263c3a'); st.plotly_chart(fig,use_container_width=True)
def metric(label,value,note=''):
 return f'<div class="metric"><small>{label}</small><strong>{value}</strong><em>{note}</em></div>'
st.sidebar.markdown('# 🌾 MandiSense AI\n<small>MARKET INTELLIGENCE PLATFORM</small>',unsafe_allow_html=True)
page=st.sidebar.radio('NAVIGATION',['🏠 Overview','🔮 AI Forecast','🗺️ Market Intelligence','📰 News Intelligence','🧪 Model Performance','🎛️ Scenario Simulator','📁 Dataset Explorer','ℹ️ About'])
st.sidebar.divider()
st.sidebar.caption('COMMODITY')
commodity=st.sidebar.selectbox('Commodity',list(colors))
sub=d[d.Commodity==commodity]
state_options = list(sub['State'].dropna().unique())
state_options.sort()
state = st.sidebar.selectbox('State', state_options, index=state_options.index('Uttar Pradesh') if 'Uttar Pradesh' in state_options else 0)
ss = sub[sub['State'] == state]
# All usable markets are browsable; forecast eligibility is separate.
markets = ss.groupby('Market')['Arrival_Date'].nunique().sort_values(ascending=False)
market_options = markets.index.tolist()
if not market_options:
 st.warning('No usable records for this selection. Choose another state or commodity.')
 st.stop()
preferred = next((m for m in market_options if str(m).strip().casefold() == 'puwaha'), market_options[0])
market = st.sidebar.selectbox('Market', market_options, index=market_options.index(preferred), format_func=lambda m: f"{m} · {int(markets.loc[m])} reporting days", help='All markets with positive usable prices are shown. Reporting days do not guarantee forecast eligibility.')
st.sidebar.caption(f"{len(market_options):,} markets available for {commodity} in {state}.")
g=ss[ss.Market==market].groupby('Arrival_Date').Modal_Price.median().sort_index()
if g.empty:
 st.warning('No usable prices for this market. Choose another market.'); st.stop()
s=g.asfreq('D')
f=pd.DataFrame({'price':s})
for k in [1,2,3,7,14]: f[f'lag{k}']=s.shift(k)
f['mean7']=s.shift(1).rolling(7).mean(); f['dow']=f.index.dayofweek; f['month']=f.index.month
features=[x for x in f.columns if x!='price']
usable=f.dropna()
cut=int(len(usable)*.8); split=usable.index[cut] if len(usable)>1 else f.index[-1]; train=usable.iloc[:cut]; test=usable.iloc[cut:]
ready=len(train)>=30 and len(test)>=5 and train['price'].notna().all() and test['price'].notna().all()

@st.cache_data
def fit(train,test):
 model=HistGradientBoostingRegressor(max_iter=150,max_leaf_nodes=12,l2_regularization=1,random_state=42).fit(train[features],train.price)
 pred=model.predict(test[features]); return model,pred
forecast=None; mae=rmse=base=np.nan; pred=[]
if ready:
 model,pred=fit(train,test)
 mae=mean_absolute_error(test.price,pred); rmse=np.sqrt(mean_squared_error(test.price,pred)); base=mean_absolute_error(test.price,test.lag1)
 if len(s)>=14:
  nextx=pd.DataFrame([[s.iloc[-k] for k in [1,2,3,7,14]]+[s.iloc[-7:].mean(),(s.index[-1]+pd.Timedelta(days=1)).dayofweek,(s.index[-1]+pd.Timedelta(days=1)).month]],columns=features)
  if nextx.notna().all().all(): forecast=model.predict(nextx)[0]
delta=(g.iloc[-1]/g.iloc[-2]-1)*100 if len(g)>1 else None
color=colors[commodity]
def history():
 fig=go.Figure(); fig.add_trace(go.Scatter(x=g.index,y=g.values,name='Median price',line=dict(color=color,width=2),fill='tozeroy',fillcolor='rgba(64,210,150,.08)')); fig.update_layout(title=f'{commodity} · {market} price history',yaxis_title='₹ / quintal'); show(fig)
def performance():
 fig=go.Figure(); fig.add_scatter(x=test.index,y=test.price,name='Actual',line=dict(color='#73e6b0')); fig.add_scatter(x=test.index,y=pred,name='Predicted',line=dict(color='#a68aff',dash='dash')); fig.add_scatter(x=test.index,y=test.lag1,name='Naïve baseline',line=dict(color='#f5ba70',dash='dot')); fig.update_layout(title='Chronological holdout · actual vs predicted',yaxis_title='₹ / quintal'); show(fig)
def headline(k,title,desc):
 st.markdown(f'<div class="hero"><div class="pill">MANDISENSE AI / {k}</div><h1>{title}</h1><p>{desc}</p></div>',unsafe_allow_html=True)
if page=='🏠 Overview':
 headline('01 · MARKET PULSE','Know the market before it moves.','Real mandi data · Three essential vegetables · Explainable market signals')
 cols=st.columns(4)
 for c,h in zip(cols,[metric('DATASET RECORDS',f'{len(d):,}','Real observations'),metric('MARKETS',f'{d.Market.nunique():,}','Across available data'),metric('LATEST PRICE',f'₹{g.iloc[-1]:,.0f}','per quintal · selected market'),metric('DAILY CHANGE',f'{delta:+.1f}%' if delta is not None else 'Unavailable','vs previous available observation')]): c.markdown(h,unsafe_allow_html=True)
 st.info('How to read this page: prices are in ₹ per quintal (100 kg). Select a vegetable, state and market in the sidebar. Latest price is the median reported modal price for the selected market on its latest reporting date. Forecasts require enough complete historical observations; unavailable does not mean the market has no data.')
 st.caption(f"Loaded source: data/mandi_prices_2025.csv · {commodity} → {state} → {market} · {len(g)} reporting days · {len(usable)} complete model rows · Evaluation: {'available' if ready else 'insufficient complete rows'}")
 st.write('')
 a,b=st.columns([2,1])
 with a: history()
 with b:
  st.subheader('Market snapshot')
  st.caption(f'{market}, {state}')
  st.markdown(metric('NEXT-DAY ESTIMATE',f'₹{forecast:,.0f}' if forecast is not None else 'Unavailable',(s.index[-1]+pd.Timedelta(days=1)).strftime('%d %b %Y')),unsafe_allow_html=True)
  st.write('Data coverage:',g.index.min().date(),'to',g.index.max().date()); st.caption('Forecasts are historical out-of-sample demonstrations, not live market prices.')
 st.subheader('Commodity comparison across all loaded markets')
 st.caption('Each line is the median reported market price for that commodity on each date; this is not a selected-market forecast.')
 daily=d.groupby(['Arrival_Date','Commodity']).Modal_Price.median().reset_index(); fig=px.line(daily,x='Arrival_Date',y='Modal_Price',color='Commodity',color_discrete_map=colors); show(fig)
elif page=='🔮 AI Forecast':
 headline('02 · PREDICTIVE ENGINE','Forecast the next market day.','HistGradientBoosting · Lag features · Chronological evaluation')
 a,b,c=st.columns(3)
 for col,h in zip([a,b,c],[metric('NEXT-DAY ESTIMATE',f'₹{forecast:,.0f}' if forecast is not None else 'Unavailable','per quintal'),metric('LATEST OBSERVED',f'₹{g.iloc[-1]:,.0f}',str(g.index.max().date())),metric('FORECAST DATE',str((s.index[-1]+pd.Timedelta(days=1)).date()),'Next calendar day')]): col.markdown(h,unsafe_allow_html=True)
 history(); st.info('The model uses previous 1, 2, 3, 7 and 14 calendar-day prices, a seven-day average, weekday and month. Missing observations are not forward-filled.')
 st.dataframe(f.tail(14),use_container_width=True)
elif page=='🗺️ Market Intelligence':
 headline('03 · MARKET RADAR','Compare markets, discover price patterns.','Choose a state and compare available markets using real observations.')
 opts=ss.groupby('Market').Arrival_Date.nunique().sort_values(ascending=False)
 chosen=st.multiselect('Compare markets',opts.index.tolist(),default=opts.index[:min(4,len(opts))].tolist())
 comp=ss[ss.Market.isin(chosen)].groupby(['Arrival_Date','Market']).Modal_Price.median().reset_index()
 if len(comp):
  fig=px.line(comp,x='Arrival_Date',y='Modal_Price',color='Market',title=f'{commodity} market comparison'); show(fig)
  summary=ss[ss.Market.isin(chosen)].groupby('Market').Modal_Price.agg(['median','min','max','count']).sort_values('median'); st.dataframe(summary,use_container_width=True)
 st.caption('All usable markets are available above. Market medians summarize reported prices, not transport costs or net profit. Sparse markets can be explored even when they cannot support forecasting.')
elif page=='📰 News Intelligence':
 headline('04 · TEXT SIGNAL LAB','Turn advisories into structured signals.','Rule-based keyword extraction · Demonstration only · Not integrated into the trained model')
 news=st.text_area('Paste a dated news article or agricultural advisory',value='Heavy rainfall disrupted onion arrivals and transport in the region.',height=170)
 rules={'Weather':['rain','flood','drought','heat','storm'],'Supply':['shortage','surplus','arrival','arrivals','harvest','production'],'Transport':['transport','road','strike','logistics','disruption'],'Policy':['government','export','import','ban','subsidy','restriction']}
 hits={k:[w for w in words if w in news.lower()] for k,words in rules.items()}
 if st.button('Analyze advisory'):
  if not news.strip(): st.warning('Paste some text first.')
  else:
   for k,v in hits.items(): st.markdown(metric(k,str(len(v)),', '.join(v) if v else 'No keyword detected'),unsafe_allow_html=True)
   st.warning('These are keyword counts, not causal impacts or validated sentiment. Historical dated news alignment and text-model evaluation remain future work.')
elif page=='🧪 Model Performance':
 headline('05 · MODEL VALIDATION','Evidence, not just predictions.','Chronological 80/20 split of usable observations · Gradient boosting vs previous-day baseline')
 if not ready:
  st.warning(f'Not enough complete observations to evaluate {market}: {len(usable)} complete rows. Need at least 30 training and 5 test rows. Try another market. Browsing remains available.')
  st.stop()
 a,b,c=st.columns(3)
 for col,h in zip([a,b,c],[metric('MODEL MAE',f'₹{mae:,.1f}','Lower is better'),metric('MODEL RMSE',f'₹{rmse:,.1f}','Penalizes large errors'),metric('BASELINE MAE',f'₹{base:,.1f}','Previous calendar day')]): col.markdown(h,unsafe_allow_html=True)
 performance()
 st.info('MAE is the average absolute prediction error in ₹ per quintal. RMSE gives larger mistakes more weight. Baseline MAE is the error from using the previous calendar-day price as the prediction. Compare model MAE with baseline MAE; lower is better.')
 st.write(f'Training rows: {len(train)} · Test rows: {len(test)} · Split date: {split.date()}')
 st.download_button('Download evaluation predictions',pd.DataFrame({'date':test.index,'actual':test.price,'predicted':pred,'baseline':test.lag1}).to_csv(index=False),'predictions.csv','text/csv')
 st.caption('Metrics are market-specific. This single holdout is not a substitute for multi-market rolling validation.')
elif page=='🎛️ Scenario Simulator':
 headline('06 · SCENARIO STUDIO','Explore possible price movements.','Transparent percentage adjustment · Not a causal model')
 if forecast is None: st.warning('No next-day estimate is available because required recent prices are missing.')
 else:
  change=st.slider('Hypothetical price change (%)',-30,30,0); scenario=forecast*(1+change/100)
  st.markdown(metric('HYPOTHETICAL PRICE',f'₹{scenario:,.0f}',f'{change:+d}% vs model estimate'),unsafe_allow_html=True)
  fig=go.Figure(go.Bar(x=['Model estimate','Scenario'],y=[forecast,scenario],marker_color=['#71dfab','#b58bff'])); show(fig)
  st.info('Illustrative arithmetic only. This does not establish the effect of rainfall, supply or policy.')
elif page=='📁 Dataset Explorer':
 headline('07 · DATA EXPLORER','Inspect the evidence yourself.','Filter commodity, state, market and price range.')
 lo,hi=float(ss.Modal_Price.min()),float(ss.Modal_Price.max()); bounds=st.slider('Price range (₹ / quintal)',lo,hi,(lo,hi)) if lo<hi else (lo,hi)
 filtered=ss[ss.Modal_Price.between(*bounds)]
 st.dataframe(filtered,use_container_width=True); st.download_button('Download filtered data',filtered.to_csv(index=False),'market_data.csv','text/csv')
elif page=='ℹ️ About':
 headline('08 · RESEARCH','Forecasting with Text','TS5 · Indian mandi prices · Onion, Potato and Tomato')
 st.subheader('Dataset scope'); st.write(f'Loaded usable positive-price records: {len(d):,}. States: {d.State.nunique():,}; markets: {d.Market.nunique():,}. These reflect the loaded cleaned dataset and may differ from raw file counts. Source: data/mandi_prices_2025.csv. Selected market: {market}, {state}.'); st.subheader('Methodology'); st.write('Real mandi observations → market-level median aggregation → calendar-aligned lag features → gradient boosting → chronological holdout → MAE/RMSE and naïve baseline.')
 st.subheader('Research contribution under evaluation'); st.write('Integrating dated agricultural text signals with market-level price forecasting, with interpretable evidence and baseline comparison. The current model uses price features only.')
 st.subheader('Limitations'); st.write('No historical news integration yet; no causal claims; market reporting gaps and extreme values remain; forecasts are next calendar day only; results are preliminary.')
