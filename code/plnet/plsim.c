/* Exact-flow simulation of continuous piecewise-linear systems   z' = A0 z + W sat(z) + b,
   sat(z)_i = max(-1, min(1, z_i)).  In each region the field is affine and the solution is advanced by its Taylor
   series (order chosen so that the truncation error is below the rounding error), and every switching time is located
   on the Taylor polynomial.  The field is continuous, so tangent vectors need no correction at the switching times.
   Not rigorous; used for trajectories, Lyapunov exponents and averages of observables.                          */
#include <stdlib.h>
#include <string.h>
#include <math.h>
#define KT 18
typedef struct { int n; const double *A0,*W,*b; double *A,*c; int *D; double nrm; } Sys;

static void region(Sys *S){                      /* A = A0 + W E_D, c = W D + b */
  int n=S->n; double best=0;
  for(int i=0;i<n;i++){ double ci=S->b[i], row=0;
    for(int j=0;j<n;j++){ double w=S->W[i*n+j]; double a=S->A0[i*n+j]+(S->D[j]==0?w:0.0); S->A[i*n+j]=a; row+=fabs(a);
      if(S->D[j]) ci+=w*S->D[j]; }
    S->c[i]=ci; if(row>best) best=row; }
  S->nrm=best; }

static void init_region(Sys *S,const double *z){ for(int i=0;i<S->n;i++) S->D[i]= z[i]>1.0?1:(z[i]<-1.0?-1:0); region(S); }

static double poly(const double *co,int n,int i,int K,double t){ double r=co[K*n+i]; for(int k=K-1;k>=0;k--) r=r*t+co[k*n+i]; return r; }
static double dpoly(const double *co,int n,int i,int K,double t){ double r=K*co[K*n+i]; for(int k=K-1;k>=1;k--) r=r*t+k*co[k*n+i]; return r; }

/* One event-to-event or step advance.  Returns the time advanced; *ev = index of the unit that switches or -1. */
static double advance(Sys *S,double *z,double *V,int nv,double hmax,double *co,double *tmp,int *ev,double *lastside,
                      double *Iz,double *Iq,int no,const int *oi,const int *oj,double *I2){
  int n=S->n; double h=hmax; double hh=1.0/(S->nrm+1e-12); if(h>hh) h=hh;
  memcpy(co,z,n*sizeof(double));
  for(int i=0;i<n;i++){ double s=S->c[i]; const double *a=S->A+i*n; for(int j=0;j<n;j++) s+=a[j]*z[j]; co[n+i]=s; }
  for(int k=2;k<=KT;k++) for(int i=0;i<n;i++){ double s=0; const double *a=S->A+i*n; const double *p=co+(k-1)*n; for(int j=0;j<n;j++) s+=a[j]*p[j]; co[k*n+i]=s/k; }
  /* first switching time in (0,h]: tested on 8 sub-intervals, then refined */
  double tb=h; int ib=-1; double sb=0;
  for(int i=0;i<n;i++){
    double th[2]; int nt=0; if(S->D[i]==0){ th[nt++]=1.0; th[nt++]=-1.0; } else th[nt++]=(double)S->D[i];
    double bnd=0; for(int k=1;k<=KT;k++) bnd+=fabs(co[k*n+i])*pow(h,k);
    for(int q=0;q<nt;q++){ double s=th[q];
      if(fabs(z[i]-s)>bnd) continue;
      double side= S->D[i]==0 ? (s>0?-1.0:1.0) : (double)S->D[i];    /* inside means side*(z_i - s) > 0 */
      double tp=0;
      for(int m=1;m<=8;m++){ double t=h*m/8.0; if(tp>=tb) break; double v=side*(poly(co,n,i,KT,t)-s);
        if(v<0){ double lo=tp,hi=t; if(tp==0 && lastside[i]!=0){ /* starts on the threshold: skip the root at 0 */
              double d=side*dpoly(co,n,i,KT,0.0); if(d>0){ lo=1e-13; } }
          for(int it=0;it<80;it++){ double mi=0.5*(lo+hi); if(side*(poly(co,n,i,KT,mi)-s)<0) hi=mi; else lo=mi; if(hi-lo<1e-16*(1+hi)) break; }
          double r=0.5*(lo+hi); for(int it=0;it<3;it++){ double d=dpoly(co,n,i,KT,r); if(d!=0){ double rn=r-(poly(co,n,i,KT,r)-s)/d; if(rn>0&&rn<=h) r=rn; } }
          if(r<tb){ tb=r; ib=i; sb=s; } break; }
        tp=t; } } }
  h=tb;
  if(Iz) for(int i=0;i<n;i++){ double r=co[KT*n+i]/(KT+1); for(int k=KT-1;k>=0;k--) r=r*h+co[k*n+i]/(k+1); Iz[i]+=r*h; }
  if(no>0){ static const double gx[8]={-0.9602898564975363,-0.7966664774136267,-0.5255324099163290,-0.1834346424956498,0.1834346424956498,0.5255324099163290,0.7966664774136267,0.9602898564975363};
    static const double gw[8]={0.1012285362903763,0.2223810344533745,0.3137066458778873,0.3626837833783620,0.3626837833783620,0.3137066458778873,0.2223810344533745,0.1012285362903763};
    for(int g=0;g<8;g++){ double t=0.5*h*(1+gx[g]); for(int o=0;o<no;o++) I2[o]+=0.5*h*gw[g]*poly(co,n,oi[o],KT,t)*poly(co,n,oj[o],KT,t); } }
  (void)Iq;
  for(int i=0;i<n;i++) z[i]=poly(co,n,i,KT,h);
  /* tangent vectors: V <- exp(hA) V */
  for(int v=0;v<nv;v++){ double *x=V+v*n; memcpy(tmp,x,n*sizeof(double)); double f=1;
    for(int k=1;k<=KT;k++){ for(int i=0;i<n;i++){ double s=0; const double *a=S->A+i*n; for(int j=0;j<n;j++) s+=a[j]*tmp[j]; tmp[n+i]=s*h/k; }
      double mx=0; for(int i=0;i<n;i++){ x[i]+=tmp[n+i]; tmp[i]=tmp[n+i]; if(fabs(tmp[i])>mx) mx=fabs(tmp[i]); } if(mx<1e-18) break; } (void)f; }
  for(int i=0;i<n;i++) lastside[i]=0;
  *ev=ib;
  if(ib>=0){ z[ib]=sb; lastside[ib]=1; double d=dpoly(co,n,ib,KT,h);
    int old=S->D[ib]; int nw; if(old==0) nw=(int)sb; else nw=0; (void)d; S->D[ib]=nw; region(S); }
  return h; }

static void gs(double *V,int n,int nv,double *lg){ for(int a=0;a<nv;a++){ double *x=V+a*n; for(int p=0;p<2;p++) for(int c=0;c<a;c++){ double *y=V+c*n,s=0; for(int i=0;i<n;i++) s+=x[i]*y[i]; for(int i=0;i<n;i++) x[i]-=s*y[i]; }
  double r=0; for(int i=0;i<n;i++) r+=x[i]*x[i]; r=sqrt(r); if(lg) lg[a]+=log(r); for(int i=0;i<n;i++) x[i]/=r; } }

/* Trajectory with returns to the section {z_kap = s, crossed upwards if up=1, downwards if up=-1}:
   discards ttrans, then records at most nret returns (state and time) and stops at tmax.
   Returns the number of returns; z is updated.                                                                     */
int returns(int n,const double *A0,const double *W,const double *b,double *z,int kap,double s,int up,double ttrans,int nret,double tmax,double hmax,double *Pout,double *Tout){
  Sys S={n,A0,W,b,malloc(n*n*8),malloc(n*8),malloc(n*4),0}; double *co=malloc((KT+1)*n*8),*tmp=malloc(2*n*8),*ls=calloc(n,8); init_region(&S,z);
  double t=0; int cnt=0,ev; while(cnt<nret && t<tmax){ int dk=S.D[kap]; double h=advance(&S,z,NULL,0,hmax,co,tmp,&ev,ls,NULL,NULL,0,NULL,NULL,NULL); t+=h;
    if(!(fabs(z[kap])<1e6)) { cnt=-1; break; }
    if(ev==kap && z[kap]==s && t>ttrans){ int nk=S.D[kap]; int dir= nk>dk?1:-1; if(dir==up){ memcpy(Pout+cnt*n,z,n*8); Tout[cnt]=t; cnt++; } } }
  free(S.A);free(S.c);free(S.D);free(co);free(tmp);free(ls); return cnt; }

/* Lyapunov exponents (nv largest) over nb batches of length tb after a transient; averages of z (Iz, nb x n) and of the
   products z_oi z_oj (I2, nb x no) over the same batches; number of upward returns per batch in Rb.                       */
void lyap(int n,const double *A0,const double *W,const double *b,double *z,int nv,double ttrans,int nb,double tb,double hmax,double *L,double *Iz,int no,const int *oi,const int *oj,double *I2,int kap,double s,double *Rb){
  Sys S={n,A0,W,b,malloc(n*n*8),malloc(n*8),malloc(n*4),0}; double *co=malloc((KT+1)*n*8),*tmp=malloc(2*n*8),*ls=calloc(n,8),*V=calloc(nv*n+1,8); init_region(&S,z);
  for(int a=0;a<nv;a++) for(int i=0;i<n;i++) V[a*n+i]= sin(1.0+3.7*a+1.3*i*(a+1)); if(nv) gs(V,n,nv,NULL);
  int ev; double t=0,tq=0; while(t<ttrans){ double h=advance(&S,z,V,nv,hmax,co,tmp,&ev,ls,NULL,NULL,0,NULL,NULL,NULL); t+=h; tq+=h; if(tq>0.3&&nv){ gs(V,n,nv,NULL); tq=0; } }
  if(nv) gs(V,n,nv,NULL);
  for(int B=0;B<nb;B++){ double *lg=L+B*nv; for(int a=0;a<nv;a++) lg[a]=0; double tt=0; tq=0; for(int i=0;i<n;i++) Iz[B*n+i]=0; for(int o=0;o<no;o++) I2[B*no+o]=0; Rb[B]=0;
    while(tt<tb){ int dk=S.D[kap]; double h=advance(&S,z,V,nv,hmax,co,tmp,&ev,ls,Iz+B*n,NULL,no,oi,oj,I2+B*no); tt+=h; tq+=h; if(ev==kap&&z[kap]==s&&S.D[kap]>dk) Rb[B]+=1; if(tq>0.3&&nv){ gs(V,n,nv,lg); tq=0; } }
    if(nv) gs(V,n,nv,lg); for(int a=0;a<nv;a++) lg[a]/=tt; for(int i=0;i<n;i++) Iz[B*n+i]/=tt; for(int o=0;o<no;o++) I2[B*no+o]/=tt; Rb[B]/=tt; }
  free(S.A);free(S.c);free(S.D);free(co);free(tmp);free(ls);free(V); }

/* integrals of z and of products along an orbit over the time T; returns the closing error */
double orbit_integrals(int n,const double *A0,const double *W,const double *b,double *z,const int *D0,double T,double hmax,double *Iz,int no,const int *oi,const int *oj,double *I2){
  Sys S={n,A0,W,b,malloc(n*n*8),malloc(n*8),malloc(n*4),0}; double *co=malloc((KT+1)*n*8),*tmp=malloc(2*n*8),*ls=calloc(n,8),*z0=malloc(n*8); memcpy(z0,z,n*8);
  if(D0){ for(int i=0;i<n;i++){ S.D[i]=D0[i]; if(fabs(fabs(z[i])-1.0)<1e-12) ls[i]=1; } region(&S);} else init_region(&S,z);
  for(int i=0;i<n;i++) Iz[i]=0; for(int o=0;o<no;o++) I2[o]=0; double t=0; int ev; while(T-t>1e-13){ double hm=hmax; if(hm>T-t) hm=T-t; t+=advance(&S,z,NULL,0,hm,co,tmp,&ev,ls,Iz,NULL,no,oi,oj,I2); }
  double e=0; for(int i=0;i<n;i++) if(fabs(z[i]-z0[i])>e) e=fabs(z[i]-z0[i]); free(S.A);free(S.c);free(S.D);free(co);free(tmp);free(ls);free(z0); return e; }

/* Follows the solution from the point z of the region D0 until the threshold z_kap = s has been crossed upwards nret
   times.  V: n x n matrix stored by columns, multiplied by the derivative of the flow (NULL: not computed).  The events
   (time since the last event, unit, threshold) and the regions before the events are recorded.  Returns the number of
   events, or -1 if tmax or maxev is reached first.                                                                   */
int follow(int n,const double *A0,const double *W,const double *b,double *z,const int *D0,int kap,double s,int nret,double tmax,double hmax,double *V,int nv,int maxev,double *dt,int *iev,double *sev,int *Dev,int *Dend,double *Ttot){
  Sys S={n,A0,W,b,malloc(n*n*8),malloc(n*8),malloc(n*4),0}; double *co=malloc((KT+1)*n*8),*tmp=malloc(2*n*8),*ls=calloc(n,8);
  for(int i=0;i<n;i++){ S.D[i]=D0[i]; if(fabs(fabs(z[i])-1.0)<1e-13) ls[i]=1; } region(&S);
  double t=0,tl=0; int ne=0,cnt=0,ev,ok=0; int *Dp=malloc(n*4);
  while(t<tmax && ne<maxev){ memcpy(Dp,S.D,n*4); double h=advance(&S,z,V,nv,hmax,co,tmp,&ev,ls,NULL,NULL,0,NULL,NULL,NULL); t+=h; tl+=h; if(!(fabs(z[kap])<1e6)) break;
    if(ev>=0){ dt[ne]=tl; iev[ne]=ev; sev[ne]=z[ev]; memcpy(Dev+ne*n,Dp,n*4); ne++; tl=0;
      if(ev==kap && z[kap]==s && S.D[kap]==(s>0?1:0) && Dp[kap]==(s>0?0:-1)){ cnt++; if(cnt==nret){ ok=1; break; } } } }
  memcpy(Dend,S.D,n*4); *Ttot=t; free(S.A);free(S.c);free(S.D);free(co);free(tmp);free(ls);free(Dp); return ok?ne:-1; }

/* Upward crossings of all the planes z_i = 1 (index i) and z_i = -1 (index n + i) along one trajectory: at most nmax states
   are kept for each plane whose entry in slot[] is a number 0,1,...  (-1: only counted).                                  */
int crossings(int n,const double *A0,const double *W,const double *b,double *z,double ttrans,double tmax,double hmax,const int *slot,int nmax,double *Pout,double *Tout,int *cnt){
  Sys S={n,A0,W,b,malloc(n*n*8),malloc(n*8),malloc(n*4),0}; double *co=malloc((KT+1)*n*8),*tmp=malloc(2*n*8),*ls=calloc(n,8); int *Dp=malloc(n*4); init_region(&S,z);
  for(int i=0;i<2*n;i++) cnt[i]=0;
  double t=0; int ev,tot=0; while(t<ttrans+tmax){ memcpy(Dp,S.D,n*4); double h=advance(&S,z,NULL,0,hmax,co,tmp,&ev,ls,NULL,NULL,0,NULL,NULL,NULL); t+=h;
    if(ev>=0 && t>ttrans && S.D[ev]>Dp[ev]){ int q= z[ev]>0?ev:n+ev; int sl=slot[q]; if(sl>=0 && cnt[q]<nmax){ memcpy(Pout+((long)sl*nmax+cnt[q])*n,z,n*8); Tout[(long)sl*nmax+cnt[q]]=t; } cnt[q]++; tot++; } }
  free(S.A);free(S.c);free(S.D);free(co);free(tmp);free(ls);free(Dp); return tot; }
