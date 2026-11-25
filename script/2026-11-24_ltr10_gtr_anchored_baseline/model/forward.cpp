// Exact, unbanded alignment sum and posterior event counts for the INTERIOR.
// The Python model adds the two forced anchor substitutions. No endpoint
// survival penalty or insertion slot outside those anchors belongs here.
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

static double ladd(double a, double b) {
    if (a == -INFINITY) return b;
    if (b == -INFINITY) return a;
    return std::max(a,b) + std::log1p(std::exp(-std::abs(a-b)));
}

// counts[0:16] = surviving source -> emitted target counts; counts[16] =
// insertions; counts[17] = deletions. Each path has exactly n+1 slot stops.
// Scaled probability arithmetic is fast. Full log arithmetic is an independent
// fallback for extreme lengths/rates or a posterior crossing an underflow tail.
extern "C" double interior_forward(const int* x, int n, const int* y, int m,
        const double* p, double insertion_distance, double deletion_distance,
        int want_counts, int log_mode, double* counts, int* used_log) {
    std::fill(counts, counts+18, 0.0);
    const double r = -std::expm1(-insertion_distance);
    const double stop = std::exp(-insertion_distance);
    const double survival = std::exp(-deletion_distance);
    const double deletion = -std::expm1(-deletion_distance);
    const double a = r*0.25, b = stop*deletion;
    double c[16];
    for (int k=0;k<16;k++) c[k]=stop*survival*p[k];
    const int width=m+1;
    const size_t cells=size_t(n+1)*width;
    std::vector<double> f(cells, log_mode ? -INFINITY : 0.0);
    std::vector<double> scale(n+1, 1.0);
    double log_scale=0.0;
    f[0]=log_mode ? 0.0 : 1.0;
    const double la=std::log(a), lb=std::log(b);
    double lc[16];
    for(int k=0;k<16;k++) lc[k]=std::log(c[k]);
    for(int j=1;j<=m;j++) f[j]=log_mode ? f[j-1]+la : f[j-1]*a;
    for(int i=1;i<=n;i++) {
        const size_t row=size_t(i)*width, prev=row-width;
        f[row]=log_mode ? f[prev]+lb : f[prev]*b;
        double maximum=f[row];
        for(int j=1;j<=m;j++) {
            const int k=x[i-1]*4+y[j-1];
            f[row+j]=log_mode ? ladd(ladd(f[row+j-1]+la,f[prev+j]+lb),f[prev+j-1]+lc[k])
                : f[row+j-1]*a+f[prev+j]*b+f[prev+j-1]*c[k];
            maximum=std::max(maximum,f[row+j]);
        }
        if(!log_mode) {
            if(!(maximum>0.0) || !std::isfinite(maximum))
                return interior_forward(x,n,y,m,p,insertion_distance,deletion_distance,want_counts,1,counts,used_log);
            scale[i]=maximum;
            log_scale+=std::log(maximum);
            for(int j=0;j<=m;j++) f[row+j]/=maximum;
        }
    }
    if(!log_mode && !(f.back()>1e-250))
        return interior_forward(x,n,y,m,p,insertion_distance,deletion_distance,want_counts,1,counts,used_log);
    const double result=(log_mode ? f.back() : std::log(f.back())+log_scale)-insertion_distance;
    *used_log=log_mode;
    if(!want_counts || !std::isfinite(result)) return result;

    // Reverse-mode differentiation of the forward sum gives expected event
    // counts without enumerating alignments. Two posterior rows suffice.
    std::vector<double> w(width,0.0), previous(width,0.0);
    w[m]=1.0;
    for(int i=n;i>=0;i--) {
        const size_t row=size_t(i)*width;
        std::fill(previous.begin(),previous.end(),0.0);
        for(int j=m;j>=0;j--) {
            if(w[j]==0.0) continue;
            if(!log_mode && f[row+j]<1e-250)
                return interior_forward(x,n,y,m,p,insertion_distance,deletion_distance,want_counts,1,counts,used_log);
            const double weight=w[j];
            if(j>0) {
                const double v=weight*(log_mode ? std::exp(f[row+j-1]+la-f[row+j]) : f[row+j-1]*a/f[row+j]);
                w[j-1]+=v; counts[16]+=v;
            }
            if(i>0) {
                const double v=weight*(log_mode ? std::exp(f[row-width+j]+lb-f[row+j]) : f[row-width+j]*b/(scale[i]*f[row+j]));
                previous[j]+=v; counts[17]+=v;
                if(j>0) {
                    const int k=x[i-1]*4+y[j-1];
                    const double u=weight*(log_mode ? std::exp(f[row-width+j-1]+lc[k]-f[row+j]) : f[row-width+j-1]*c[k]/(scale[i]*f[row+j]));
                    previous[j-1]+=u; counts[k]+=u;
                }
            }
        }
        w.swap(previous);
    }
    return result;
}
