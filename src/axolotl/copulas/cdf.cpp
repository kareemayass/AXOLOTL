// Forward density channel of the compact triangular production kernel.
// Preserve interpolation nodes, summation order and event tie ordering.
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace {
using Polynomial = std::array<double, 5>;
using Matrix = std::array<Polynomial, 5>;
constexpr double nodes[] = {.046910077030668, .23076534494715845, .5,
                            .7692346550528415, .953089922969332};
constexpr int choose[5][5] = {{1}, {1,1}, {1,2,1}, {1,3,3,1}, {1,4,6,4,1}};

Matrix interpolation() {
    Matrix table{};
    for (int i=0; i<5; ++i) {
        auto &p = table[i];
        p[0] = 1;
        int degree = 0;
        for (int j=0; j<5; ++j) {
            if (i == j) continue;
            for (int k=degree+1; k>=0; --k)
                p[k] = ((k ? p[k-1] : 0) - nodes[j]*p[k]) / (nodes[i]-nodes[j]);
            ++degree;
        }
    }
    return table;
}
const Matrix table = interpolation();

double density(double a, double b, double w, double x, double s) {
    double value = 0, height = w/(b-a);
    for (int j=0; j<2; ++j) {
        double lo = std::max((x-b)/s, j ? 0. : -1.);
        double hi = std::min((x-a)/s, j ? 1. : 0.);
        if (hi <= lo) continue;
        for (double node : {.2113248654051871, .7886751345948129}) {
            double z = lo+(hi-lo)*node;
            value += .5*(hi-lo)*height*(1-std::abs(z));
        }
    }
    return value;
}

// Add the parent polynomial evaluated at o+h*y to the child.
void add(Polynomial &child, const Polynomial &parent, double o, double h) {
    double op[] = {1,o,o*o,o*o*o,o*o*o*o}, hp[] = {1,h,h*h,h*h*h,h*h*h*h};
    for (int v=0; v<5; ++v)
        for (int j=0; j<=v; ++j)
            child[j] += (choose[v][j]*op[v-j]*hp[j])*parent[v];
}
} // namespace

extern "C" double cdf(int n, const double *a, const double *b, const double *w,
                      double s, const double *queries, double *ranks) try {
    int m = 1;
    while (m < 6*n) m *= 2;
    std::vector<std::pair<double,int>> events;
    events.reserve(6*n);
    for (int i=0; i<n; ++i)
        for (int j=0; j<6; ++j)
            events.emplace_back((j<3 ? a[i] : b[i])+((j%3)-1)*s, 6*i+j);
    std::sort(events.begin(), events.end());
    std::vector<double> x(m+1, events.back().first);
    std::vector<std::array<int,6>> pos(n);
    for (int i=0; i<6*n; ++i) {
        auto [value,id] = events[i];
        x[i] = value;
        pos[id/6][id%6] = i;
    }
    std::vector<Polynomial> tree(2*m);
    for (int i=0; i<n; ++i) {
        std::sort(pos[i].begin(), pos[i].end());
        for (int k=0; k<5; ++k) {
            int il=pos[i][k], ir=pos[i][k+1];
            double origin=x[il], length=x[ir]-origin;
            if (length<=0) continue;
            Polynomial coef{};
            for (int h=0; h<5; ++h) {
                double value=density(a[i],b[i],w[i],origin+nodes[h]*length,s);
                for (int v=0; v<5; ++v) coef[v]+=value*table[h][v];
            }
            int l=il+m, r=ir+m;
            for (int size=1; l<r; l/=2,r/=2,size*=2) {
                auto insert = [&](int node) {
                    int base=(node-m/size)*size;
                    add(tree[node],coef,(x[base]-origin)/length,(x[base+size]-x[base])/length);
                };
                if (l%2) insert(l++);
                if (r%2) insert(--r);
            }
        }
    }
    for (int size=m; size>1; size/=2) {
        for (int k=0; k<m/size; ++k) {
            int node=m/size+k, il=k*size;
            double length=x[il+size]-x[il];
            if (length<=0) continue;
            double h=(x[il+size/2]-x[il])/length;
            add(tree[2*node],tree[node],0,h);
            add(tree[2*node+1],tree[node],h,1-h);
        }
    }
    std::vector<double> cum(6*n);
    double sum=0, err=0;
    for (int i=0; i<6*n-1; ++i) {
        cum[i]=sum;
        double part=0;
        for (int j=0; j<5; ++j) part+=tree[m+i][j]/(j+1);
        double y=(x[i+1]-x[i])*part-err, t=sum+y;
        err=(t-sum)-y;
        sum=t;
    }
    for (int i=0; i<n; ++i) {
        int k=int(std::upper_bound(x.begin(),x.begin()+6*n,queries[i])-x.begin())-1;
        if (k<0) { ranks[i]=0; continue; }
        if (k>=6*n-1) { ranks[i]=sum; continue; }
        double f=(queries[i]-x[k])/(x[k+1]-x[k]), v=0;
        for (int j=4; j>=0; --j) v=v*f+tree[m+k][j]/(j+1);
        ranks[i]=cum[k]+(queries[i]-x[k])*v;
    }
    return sum;
} catch (...) {
    return std::numeric_limits<double>::quiet_NaN();
}
