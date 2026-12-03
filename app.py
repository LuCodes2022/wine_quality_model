from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from engine import WineEngine

st.set_page_config(page_title='Wine Intelligence 2.0',page_icon='🍷',layout='wide')
ROOT=Path(__file__).resolve().parent/'artifacts'
@st.cache_resource
def load_engine(): return WineEngine(ROOT)
@st.cache_data
def read(name): return pd.read_csv(ROOT/name)
try: e=load_engine()
except Exception as exc:
    st.error(f'Unable to load model: {exc}');st.stop()
b=e.bundle; data=read('wine_data_clean.csv'); rel=read('reliability_metrics.csv').iloc[0]; metrics=b['test_metrics']
labels={f:f.replace('_',' ').capitalize() for f in e.features}; labels['ph']='pH'
st.sidebar.title('🍷 Wine Intelligence')
page=st.sidebar.radio('Explore',['Overview','Quality predictor','Virtual laboratory','Optimization','Benchmarking','Data & model analytics','Wine report'])
if 'profile' not in st.session_state: st.session_state.profile=b['feature_medians'].copy()
with st.sidebar.expander('Wine profile',expanded=page=='Quality predictor'):
    st.caption('Shared across all pages. Values use dataset units.')
    if st.button('Reset to training medians'):
        st.session_state.profile=b['feature_medians'].copy()
        for f in e.features: st.session_state.pop('input_'+f,None)
        st.rerun()
    with st.form('profile_form'):
        p={f:st.number_input(labels[f],value=float(st.session_state.profile[f]),format='%.5f',key='input_'+f) for f in e.features}
        if st.form_submit_button('Apply profile'): st.session_state.profile=p
p=st.session_state.profile
st.title('Wine Intelligence 2.0')
st.caption('Explainable machine learning • virtual laboratory • observational decision support')
a=e.assess(p)
def score():
    c=st.columns(3);c[0].metric('Predicted quality',f"{a['prediction']:.2f} / 10");c[1].metric('90% target interval',f"{a['lower']:.2f} – {a['upper']:.2f}");c[2].metric('Reference distance',f"{a['distance']:.2f}")
    if a['unusual']: st.warning('Unusual profile: predictions may be unreliable. '+('Outside training ranges: '+', '.join(a['outside']) if a['outside'] else 'Distance exceeds calibration threshold.'))
    else: st.info('Profile is not flagged by the reference-distance/range checks. This is not a guarantee of accuracy.')
    st.caption(f"Observed held-out interval coverage: {rel.row_coverage:.1%}. Coverage is marginal, not a probability for this individual wine.")
if page=='Overview':
    st.header('From prediction to exploration')
    st.write('Explore how physicochemical measurements relate to expert wine ratings, compare historical profiles and investigate model-based alternatives.')
    c=st.columns(4);c[0].metric('Clean observations',len(data));c[1].metric('Test MAE',f"{metrics['MAE']:.3f}");c[2].metric('Test R²',f"{metrics['R2']:.3f}");c[3].metric('Interval coverage',f'{rel.row_coverage:.1%}')
    st.subheader('Methodology');st.write('125 exact duplicates removed after ID removal. Grouped model selection, independent calibration and held-out testing. Random Forest selected by cross-validation MAE.')
    st.bar_chart(read('split_audit.csv').split.value_counts());st.write('Use the sidebar to navigate and apply a shared wine profile.')
elif page=='Quality predictor':
    st.header('Quality predictor');score();st.dataframe(pd.DataFrame({'Feature':[labels[f] for f in e.features],'Input':[p[f] for f in e.features],'Training median':[b['feature_medians'][f] for f in e.features]}),hide_index=True)
elif page=='Virtual laboratory':
    st.header('Virtual wine laboratory');score();f=st.selectbox('Property to vary',e.features,format_func=labels.get)
    lo,hi=e.ref[f].quantile([.05,.95]);s=e.simulate(p,f,np.linspace(lo,hi,40));fig=px.line(s,x=f,y='prediction',labels={'prediction':'Predicted quality',f:labels[f]});flag=s[s.unusual];fig.add_scatter(x=flag[f],y=flag.prediction,mode='markers',name='Unusual profile',marker=dict(color='orange',symbol='x'));fig.add_vline(x=p[f],line_dash='dash');st.plotly_chart(fig,use_container_width=True);st.caption('One feature varies at a time; other properties stay fixed. These scenarios may not be chemically achievable.')
elif page=='Optimization':
    st.header('Constrained profile search');score();editable=st.multiselect('Properties allowed larger changes',e.features,default=['volatile_acidity','sulphates','alcohol'],format_func=labels.get);limit=st.slider('Maximum change in selected properties (training standard deviations)',.25,2.,.75,.25);other=st.slider('Maximum change in other properties',0.,1.,.25,.25);penalty=st.slider('Distance penalty',0.,.5,.1,.05)
    opts=e.optimize(p,editable,limit,other,penalty)
    if opts.empty:st.info('No qualifying alternative found under these constraints, or input is unusual. No improvement is claimed.')
    else:
        st.metric('Best candidate predicted gain',f"{opts.iloc[0].gain:+.2f}");st.dataframe(opts,hide_index=True);st.dataframe(pd.DataFrame({'Original':p,'Alternative':opts.iloc[0][e.features]}).assign(Change=lambda x:x.Alternative-x.Original));st.caption('Candidates are observed training profiles ranked by predicted gain minus distance penalty. Gains are not causal or guaranteed.')
elif page=='Benchmarking':
    st.header('Historical benchmarking');k=st.slider('Number of neighbors',3,20,5);near=e.benchmark(p,k);st.metric('Mean observed neighbor rating',f'{near.quality.mean():.2f}');st.dataframe(near,hide_index=True);st.dataframe(pd.DataFrame({'Your profile':p,'Neighbor mean':near[e.features].mean()}));st.caption('Distances use standardized features. Exact matches may be included; reference observations are training data.')
elif page=='Data & model analytics':
    st.header('Data & model analytics');f=st.selectbox('Explore feature',e.features,format_func=labels.get);st.plotly_chart(px.box(data,x='quality',y=f,labels={f:labels[f]}),use_container_width=True);st.plotly_chart(px.imshow(data.corr(),zmin=-1,zmax=1,color_continuous_scale='RdBu_r',aspect='auto'),use_container_width=True);cv=read('model_comparison.csv');st.plotly_chart(px.bar(cv,x='CV MAE (mean)',y='Model',orientation='h',error_x='CV MAE (std)'),use_container_width=True);imp=read('feature_importance.csv');st.plotly_chart(px.bar(imp,x='importance_mean',y='feature',orientation='h',error_x='importance_std',labels={'importance_mean':'Increase in MAE'}),use_container_width=True);st.caption('Permutation importance is global, not an individual causal explanation. Error bars show variation across folds or shuffles, not confidence intervals.')
else:
    st.header('Personalized wine report');score();near=e.benchmark(p);opts=e.optimize(p,['volatile_acidity','sulphates','alcohol']);report=f"Wine Intelligence 2.0\nPredicted quality: {a['prediction']:.2f}/10\n90% target interval: {a['lower']:.2f}–{a['upper']:.2f}\nObserved test coverage: {rel.row_coverage:.1%}\nUnusual profile: {a['unusual']}\nNearest reference mean rating: {near.quality.mean():.2f}\n";report+=('No qualifying alternative under default constraints.' if opts.empty else f'Best default candidate predicted gain: {opts.iloc[0].gain:+.2f}.');report+='\nObservational model outputs are not causal or production instructions. Expert ratings are subjective.';st.text(report);st.download_button('Download report',report,'wine_report.txt')
st.divider();st.caption('Educational research prototype. Not a validated winemaking or additive recommendation system. Dataset: Kaggle Wine Quality (yasserh).')
