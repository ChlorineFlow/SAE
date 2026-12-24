import numpy as np,pandas as pd
from scipy.signal import lfilter
from scipy.special import expit
r=np.random.default_rng(41927)
N=2400
m=432
n=m+288+12
t=np.arange(n)-11
clip=np.clip
def z():return r.normal()
def ar(p=.96):
 x=r.normal(size=n)*np.sqrt(1-p*p)
 x[0]=z()
 return lfilter([1],[1,-p],x)
def generate():
 age=int(clip(round(63+16*z()),18,94))
 sex=r.binomial(1,.56)
 c=min(4,r.poisson(.55+age*.013))
 s=.72*z()+.56*ar(.995)+.26*ar()+.16*(c-1.4)+.1+(t/432)*(.46*z()-.16)
 vent=(s+.9*z()+.25*ar(.994)> .25).astype(int)
 press=(s+.65*z()+.25*ar(.994)>.55).astype(int)
 sed=clip(.24+.4*z()+1.17*vent+.24*s+.38*ar(.991),0,3)
 b=.66*s+.63*z()+.59*ar(.996)+.2*ar()+.012*(age-63)
 a=.54*s+.26*b+.41*z()+.45*ar(.99)
 hazard=.00008+.008*expit(1.8*b+.7*a+.35*s+.2*(c-1)-3.25)
 events=t[(t>144)&(r.random(n)<hazard)]
 event=events[0] if len(events) else 0
 power=np.array([.5+.36*b+.22*sed,.02+.08*b,-.23-.33*b-.23*sed,-.59-.14*b-.09*sed])
 power=np.exp(power+np.array([.26*z()+.19*ar()+.09*ar(0) for _ in range(4)]))
 power=power/power.sum(axis=0)
 # Mix in a small broadband component to keep bands within the reference envelope.
 d,th,al,be=(power*.94+np.array([.029,.018,.003,.01])[:,None]).round(4)
 be=(1-d-th-al).round(4)
 hr=clip(91+9*s+5*a-3*sed+8*z()+5*ar()+2*ar(0),42,174.9).round(1)
 rm=clip(np.exp(3.55-.23*a-.12*s+.05*sed+.26*z()+.21*ar()+.08*ar(0)),4.3,130).round(1)
 sd=clip(rm*(1.26+.09*z())+abs(6*ar())+2*ar(0),6,180).round(1)
 mp=clip(82-7*s+4*press-1.4*sed+6*z()+4.8*ar()+1.7*ar(0),48,123)
 pp=clip(46+2*s+7*z()+3.4*ar(),30,74)
 db=clip(mp-pp/3,23,160-pp).round(1)
 sb=(db+pp).round(1)
 mp=((sb+2*db)/3).round(1)
 change=(mp-np.roll(mp,12)).round(1)
 def hold(x,k):return x[(np.arange(n)//k)*k]
 f=dict(minutes_since_sepsis=5*t,age_years=age,sex_male=sex,comorbidity_count=c,mechanical_ventilation=vent,sedation_level_sim_0_3=sed.round().astype(int),vasopressor_exposure=press,
 eeg_delta_rel_power=d,eeg_theta_rel_power=th,eeg_alpha_rel_power=al,eeg_beta_rel_power=be,eeg_alpha_delta_ratio=(al/d).round(4),
 eeg_burst_suppression_pct=clip((sed-1.5)*9+3*(b-1)+1.3*ar()+ar(0),0,27.9).round(2),
 eeg_spectral_entropy=clip(.81-.09*b-.06*sed+.055*ar()+.022*ar(0),.19,.99).round(3),
 eeg_mean_coherence=clip(.55-.06*b-.045*sed+.078*ar()+.02*ar(0),.05,.92).round(3),
 ecg_mean_rr_ms=(60000/hr).round(1),ecg_rmssd_ms=rm,ecg_sdnn_ms=sd,
 heart_rate_bpm=hr,sbp_mmhg=sb,dbp_mmhg=db,map_mmhg=mp,map_change_1h_mmhg=change,
 spo2_pct=clip(97.6-1.35*s+.8*vent+.95*ar()+.55*ar(0),87.6,100).round(1),
 respiratory_rate_bpm=clip(19+2.8*s-1.1*sed+1.8*ar()+.8*ar(0),7,34).round(1),
 temperature_c=clip(37.1+.37*s+.32*z()+.25*ar(.99)+.05*ar(0),35,39.26).round(2),
 lactate_mmol_l=hold(clip(np.exp(.62+.29*s+.28*z()+.18*ar()),.4,12).round(2),48),
 glucose_mg_dl=hold(clip(132+13*s+22*z()+9*ar(),50,256).round(1),24),
 creatinine_mg_dl=hold(clip(np.exp(.12+.22*s+.11*c+.25*z()+.15*ar(.99)),.35,7).round(2),144))
 df=pd.DataFrame(f).iloc[12:12+min(m,event-1 if event else m)].copy()
 return df,int(event)*5
splits=r.permutation(['train']*1920+['validation']*240+['test']*240)
files={k:open('synthetic_sae_'+k+'.csv','w') for k in ['all','train','validation','test']}
audit=[]
for i in range(1,N+7):
 df,e=generate()
 if i>N:
  while (i<=N+3 and not 1100<=e<=2150) or (i>N+3 and e):df,e=generate()
 pid='PT'+str(i)
 df.insert(0,'patient_id',pid)
 split=splits[i-1] if i<=N else 'live'
 audit.append([pid,split,e,len(df)])
 if i>N:
  df.to_csv('synthetic_live_'+pid+'.csv',index=False)
  continue
 for h in [6,12,24]:
  df['target_sae_'+str(h)+'h']=((e>0)&(df.minutes_since_sepsis+h*60>=e)).astype(int)
 data=df.to_csv(index=False,header=False)
 for k in ('all',split):
  if files[k].tell()==0:files[k].write(','.join(df.columns)+'\n')
  files[k].write(data)
for f in files.values():f.close()
pd.DataFrame(audit,columns=['patient_id','split','onset_minute_or_zero','rows']).to_csv('audit.csv',index=False)
print(audit[-6:])
