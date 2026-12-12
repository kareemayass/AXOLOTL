#include <algorithm>
#include <array>
#include <vector>
#include <cmath>
using P=std::array<double,5>;
using T=std::array<P,3>;
using V=std::array<double,3>;
struct Edge{double a,b,va,vb,w;};
struct E{double x;int id;};
static constexpr double nodes[5]={.046910077030668,.23076534494715845,.5,.7692346550528415,.953089922969332};
static constexpr double ws[5]={.11846344252809454,.23931433524968324,.28444444444444444,.23931433524968324,.11846344252809454};
static constexpr int choose[5][5]={{1},{1,1},{1,2,1},{1,3,3,1},{1,4,6,4,1}};
struct Tables{double L[5][5]={};Tables(){for(int i=0;i<5;i++){P p={1};int n=0;for(int j=0;j<5;j++)if(i!=j){double d=nodes[i]-nodes[j];for(int k=n+1;k>=0;k--)p[k]=((k?p[k-1]:0)-nodes[j]*p[k])/d;n++;}for(int k=0;k<5;k++)L[i][k]=p[k];}}};
static const Tables tab;
static void moments(const Edge&e,double x,double s,double ds,V &val,std::array<V,4>*diff){
 double l=e.b-e.a,vr=e.vb-e.va,h=e.w/l;
 V ga={},gb={};
 for(int j=0;j<2;j++){
  double lo=std::max((x-e.b)/s,j?0.:-1.),hi=std::min((x-e.a)/s,j?1.:0.);if(hi<=lo)continue;
  for(double n:{.2113248654051871,.7886751345948129}){
   double z=lo+(hi-lo)*n, f=((x-e.a)-s*z)/l, v=e.va+vr*f+ds*z, mass=.5*(hi-lo)*h*(1-std::abs(z));
   val[0]+=mass;val[1]+=mass*v;val[2]+=mass*v*v;
   if(diff){ga[1]+=mass*(1-f);gb[1]+=mass*f;ga[2]+=2*v*mass*(1-f);gb[2]+=2*v*mass*f;}
  }
 }
 if(diff){
  for(int side=0;side<2;side++){
   double z=(x-(side?e.b:e.a))/s,k=std::max(0.,1-std::abs(z))*h/s,v=(side?e.vb:e.va)+ds*z;
   V end={k,k*v,k*v*v};V dv=side?gb:ga;
   for(int c=0;c<3;c++){(*diff)[side][c]=(side?1:-1)*(end[c]-val[c]/l)-vr/l*dv[c];(*diff)[side+2][c]=dv[c];}
  }
 }
}
// Compose powers of the parent coordinate with a child coordinate o+h*y.
static void transform(double o,double h,double M[5][5]){
 double op[]={1,o,o*o,o*o*o,o*o*o*o},hp[]={1,h,h*h,h*h*h,h*h*h*h};
 for(int k=0;k<5;k++)for(int j=0;j<=k;j++)M[k][j]=choose[k][j]*op[k-j]*hp[j];
}
extern "C" double smooth(int n,const double *a,const double*b,const double*va,const double*vb,const double*w,double s,double ds,double*grad,int want){
 int m=1;while(m<6*n)m*=2;std::vector<E> events;events.reserve(6*n);
 for(int i=0;i<n;i++)for(int j=0;j<6;j++)events.push_back({(j<3?a[i]:b[i])+((j%3)-1)*s,6*i+j});
 std::sort(events.begin(),events.end(),[](E a,E b){return a.x==b.x?a.id<b.id:a.x<b.x;});
 std::vector<double>x(m+1,events.back().x);std::vector<std::array<int,6>> pos(n);
 for(int i=0;i<6*n;i++){x[i]=events[i].x;pos[events[i].id/6][events[i].id%6]=i;}
 for(auto &v:pos)std::sort(v.begin(),v.end());
 std::vector<T> tree(2*m),adj(want?2*m:0);
 auto edgepass=[&](bool reverse){
 for(int i=0;i<n;i++){Edge e={a[i],b[i],va[i],vb[i],w[i]};
  for(int k=0;k<5;k++){int il=pos[i][k],ir=pos[i][k+1];double x0=x[il],len=x[ir]-x0;if(len<=0)continue;
   T coef={},back={};std::array<std::array<V,4>,5>der={};
   for(int h=0;h<5;h++){V val={};moments(e,x0+nodes[h]*len,s,ds,val,reverse?&der[h]:nullptr);
    if(!reverse)for(int c=0;c<3;c++)for(int v=0;v<5;v++)coef[c][v]+=val[c]*tab.L[h][v];}
   int l=il+m,r=ir+m;
   for(int size=1;l<r;l/=2,r/=2,size*=2){
    auto add=[&](int node){int base=(node-m/size)*size;double M[5][5];transform((x[base]-x0)/len,(x[base+size]-x[base])/len,M);
     for(int c=0;c<3;c++)for(int v=0;v<5;v++)for(int j=0;j<=v;j++){
      if(reverse)back[c][v]+=M[v][j]*adj[node][c][j];else tree[node][c][j]+=M[v][j]*coef[c][v];}};
    if(l%2)add(l++);if(r%2)add(--r);
   }
   if(reverse)for(int h=0;h<5;h++)for(int c=0;c<3;c++){double z=0;for(int v=0;v<5;v++)z+=back[c][v]*tab.L[h][v];for(int k=0;k<4;k++)grad[k*n+i]+=z*der[h][k][c];}
  }
 }};
 edgepass(false);
 auto propagate=[&](int size,bool reverse){
  int lev=m/size;
  for(int k=0;k<lev;k++){int node=lev+k,il=k*size,im=il+size/2;double len=x[il+size]-x[il];if(len<=0)continue;
   double h=(x[im]-x[il])/len;
   for(int ch=0;ch<2;ch++){double M[5][5];transform(ch?h:0,ch?1-h:h,M);int child=2*node+ch;
    for(int c=0;c<3;c++)for(int v=0;v<5;v++)for(int j=0;j<=v;j++){
     if(reverse)adj[node][c][v]+=M[v][j]*adj[child][c][j];else tree[child][c][j]+=M[v][j]*tree[node][c][v];}
   }
  }};
 for(int size=m;size>1;size/=2)propagate(size,false);
 double energy=0;
 for(int i=0;i<6*n-1;i++){double width=x[i+1]-x[i];if(width<=0)continue;
  for(int j=0;j<5;j++){double y=nodes[j],vol=ws[j]*width;V z={};for(int c=0;c<3;c++)for(int k=4;k>=0;k--)z[c]=z[c]*y+tree[m+i][c][k];
   double R=z[0],J=z[1],S=z[2];energy+=vol*R*(R*S-J*J);
   if(want){V d={2*R*S-J*J,-2*R*J,R*R};for(int k=0;k<5;k++,vol*=y)for(int c=0;c<3;c++)adj[m+i][c][k]+=vol*d[c];}
  }}
 if(want){for(int size=2;size<=m;size*=2)propagate(size,true);edgepass(true);}
 return energy;
}
