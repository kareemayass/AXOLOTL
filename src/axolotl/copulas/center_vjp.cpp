// Exact VJP for translating triangular-smoothed uniform intervals.
// Queries are a subset of persistent edge draws; repeated queries allowed.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
#include <numeric>
using A=std::array<double,3>;
struct Node {int l,r; double x,h; A mom{},poly{};};
struct Tree {
 std::vector<Node> v; const std::vector<double>& x; const std::vector<double>& g;
 Tree(const std::vector<double>& xx,const std::vector<double>& gg):v(4*xx.size()+4),x(xx),g(gg){build(1,0,x.size());}
 void build(int k,int l,int r){auto& n=v[k];n.l=l;n.r=r;n.x=x[l];n.h=x[r-1]-x[l];if(r-l==1){n.mom[0]=g[l];return;}int m=(l+r)/2;build(2*k,l,m);build(2*k+1,m,r);for(int j:{2*k,2*k+1}){auto& c=v[j];double a=n.h?(c.x-n.x)/n.h:0,b=n.h?c.h/n.h:0;n.mom[0]+=c.mom[0];n.mom[1]+=a*c.mom[0]+b*c.mom[1];n.mom[2]+=a*a*c.mom[0]+2*a*b*c.mom[1]+b*b*c.mom[2];}}
 // Evaluate exact piecewise-quadratic density on the local node coordinate, then both sum and add.
 template<class F> double visit(int k,int l,int r,const F& f){auto& n=v[k];if(r<=n.l||l>=n.r)return 0;if(l<=n.l&&n.r<=r){double p=f(n.x),q=n.h?f(n.x+.5*n.h):p,z=n.h?f(n.x+n.h):p;A c{p,4*q-3*p-z,2*(z+p-2*q)};double sum=0;for(int i=0;i<3;i++){n.poly[i]+=c[i];sum+=c[i]*n.mom[i];}return sum;}return visit(2*k,l,r,f)+visit(2*k+1,l,r,f);}
 void finish(int k,A parent,std::vector<double>& rho){auto& n=v[k];for(int i=0;i<3;i++)parent[i]+=n.poly[i];if(n.r-n.l==1){rho[n.l]=parent[0];return;}for(int j:{2*k,2*k+1}){auto& c=v[j];double a=n.h?(c.x-n.x)/n.h:0,b=n.h?c.h/n.h:0;A ch{parent[0]+a*(parent[1]+a*parent[2]),b*(parent[1]+2*a*parent[2]),b*b*parent[2]};finish(j,ch,rho);}}
};
// Integrate triangular density over an interval in its uniform coordinate.
static double dens(double x,double a,double b,double s,double w){
 const double h=b-a, z=(x-a)/s, d=h/s;
 // f=(x-a-s*z_noise)/h. Split at noise=0, clip in f-space to [0,1].
 double ans=0;
 for(int sign:{-1,1}){double lo=sign<0?-1:0,hi=sign<0?0:1;double l=std::max(0.,(z-hi)/d),r=std::min(1.,(z-lo)/d);if(r>l){double mid=.5*(l+r);ans+=(r-l)*std::max(0.,1-sign*(z-d*mid));}}
 return w*ans/s;
}
extern "C" int center_vjp(int n,int m,const double*a,const double*b,const double*w,double s,const double*x,const int*idx,const double*g,double*out){
 if(n<=0||m<=0||s<=0)return 1;
 std::fill(out,out+n,0.);std::vector<int> order(m);std::iota(order.begin(),order.end(),0);std::sort(order.begin(),order.end(),[&](int i,int j){return x[i]<x[j];});
 std::vector<double> xx(m),gg(m),rho(m);for(int i=0;i<m;i++){xx[i]=x[order[i]];gg[i]=g[order[i]];}
 Tree tr(xx,gg);
 for(int j=0;j<n;j++){if(!(b[j]>a[j]))return 2;std::array<double,6> k{a[j]-s,a[j],a[j]+s,b[j]-s,b[j],b[j]+s};std::sort(k.begin(),k.end());auto f=[&](double y){return dens(y,a[j],b[j],s,w[j]);};double sum=0;for(int h=0;h<5;h++){if(k[h+1]<=k[h])continue;int l=std::lower_bound(xx.begin(),xx.end(),k[h])-xx.begin();int r=(h==4?std::upper_bound(xx.begin(),xx.end(),k[h+1]):std::lower_bound(xx.begin(),xx.end(),k[h+1]))-xx.begin();if(l<r)sum+=tr.visit(1,l,r,f);}out[j]=-sum;}
 tr.finish(1,A{},rho);for(int i=0;i<m;i++)out[idx[order[i]]]+=gg[i]*rho[i];return 0;
}
