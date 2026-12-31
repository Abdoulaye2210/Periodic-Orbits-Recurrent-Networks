/* Fast (non-rigorous) simulation of the piecewise-linear network
       z' = -z + W sigma(z) + b,   sigma(u) = (|u+1| - |u-1|)/2,
   by the classical Runge-Kutta method with a fixed step.  Used only to produce data and initial guesses.
   compile:  gcc -O3 -march=native -shared -fPIC -o libsim.so sim.c -lm                                   */
#include <math.h>
#include <stdlib.h>
#include <string.h>

static inline double sat(double u) { return u > 1.0 ? 1.0 : (u < -1.0 ? -1.0 : u); }

static void field(int n, const double *W, const double *b, const double *z, double *f, double *y)
{
    for (int i = 0; i < n; i++) y[i] = sat(z[i]);
    for (int i = 0; i < n; i++) {
        double s = b[i] - z[i];
        const double *w = W + (size_t)i * n;
        for (int j = 0; j < n; j++) s += w[j] * y[j];
        f[i] = s;
    }
}

static void rk4(int n, const double *W, const double *b, double *z, double dt, double *wk)
{
    double *k1 = wk, *k2 = wk + n, *k3 = wk + 2 * n, *k4 = wk + 3 * n, *t = wk + 4 * n, *y = wk + 5 * n;
    field(n, W, b, z, k1, y);
    for (int i = 0; i < n; i++) t[i] = z[i] + 0.5 * dt * k1[i];
    field(n, W, b, t, k2, y);
    for (int i = 0; i < n; i++) t[i] = z[i] + 0.5 * dt * k2[i];
    field(n, W, b, t, k3, y);
    for (int i = 0; i < n; i++) t[i] = z[i] + dt * k3[i];
    field(n, W, b, t, k4, y);
    for (int i = 0; i < n; i++) z[i] += dt * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) / 6.0;
}

/* Integrate from z (overwritten) for nsteps steps; record the upward crossings of the plane z[kap] = s
   (linear interpolation) in out (maxout rows of n+1 numbers: the point and the time).  Returns their number. */
long simulate_section(int n, const double *W, const double *b, double *z, double dt, long nsteps,
                      int kap, double s, double *out, long maxout)
{
    double *wk = (double *)malloc(sizeof(double) * 6 * n), *zo = (double *)malloc(sizeof(double) * n);
    long cnt = 0;
    for (long it = 0; it < nsteps; it++) {
        memcpy(zo, z, sizeof(double) * n);
        rk4(n, W, b, z, dt, wk);
        if (zo[kap] < s && z[kap] >= s && cnt < maxout) {
            double a = (s - zo[kap]) / (z[kap] - zo[kap]);
            double *o = out + cnt * (n + 1);
            for (int i = 0; i < n; i++) o[i] = zo[i] + a * (z[i] - zo[i]);
            o[kap] = s;
            o[n] = (it + a) * dt;
            cnt++;
        }
    }
    free(wk); free(zo);
    return cnt;
}

/* trajectory sampled every 'every' steps: out has nsteps/every rows of n numbers */
void simulate_traj(int n, const double *W, const double *b, double *z, double dt, long nsteps, long every, double *out)
{
    double *wk = (double *)malloc(sizeof(double) * 6 * n);
    long r = 0;
    for (long it = 0; it < nsteps; it++) {
        rk4(n, W, b, z, dt, wk);
        if ((it + 1) % every == 0) { memcpy(out + r * n, z, sizeof(double) * n); r++; }
    }
    free(wk);
}

/* Lyapunov spectrum (k leading exponents) by the standard QR method on the variational equation
       v' = J(z) v,   J(z) = -I + W diag(1_{|z_i|<1}).
   State and tangent vectors are advanced together by the classical Runge-Kutta method, the tangent vectors with
   the Jacobian evaluated at the same four stage states as the state, so that the pair (z, v) is integrated as one
   system.  (An earlier version froze the Jacobian at the state of the beginning of each step; this is only first
   order at the switching times and gave an exponent 0.19 instead of 0.14 for the three-cell network with
   dt = 0.005.)  The tangent vectors are reorthonormalized by modified Gram-Schmidt every 'every' steps.      */
static void jmul(int n, const double *W, const unsigned char *m, const double *v, double *out)
{
    for (int i = 0; i < n; i++) {
        double s = -v[i]; const double *w = W + (size_t)i * n;
        for (int l = 0; l < n; l++) if (m[l]) s += w[l] * v[l];
        out[i] = s;
    }
}

void lyapunov(int n, const double *W, const double *b, double *z, double dt, long nsteps, long every, int k, double *lam)
{
    double *wk = (double *)malloc(sizeof(double) * 12 * n);
    double *k1 = wk, *k2 = wk + n, *k3 = wk + 2 * n, *k4 = wk + 3 * n, *t = wk + 4 * n, *y = wk + 5 * n;
    double *l1 = wk + 6 * n, *l2 = wk + 7 * n, *l3 = wk + 8 * n, *l4 = wk + 9 * n, *tv = wk + 10 * n;
    unsigned char *m = (unsigned char *)malloc((size_t)4 * n);
    double *Q = (double *)calloc((size_t)n * k, sizeof(double));
    double *acc = (double *)calloc(k, sizeof(double));
    /* generic initial tangent vectors (columns j: Q[j*n + i]), orthonormalized: coordinate vectors are not
       generic here, because the directions of units that stay saturated are invariant, with exponent -1 */
    for (int j = 0; j < k; j++) for (int i = 0; i < n; i++) Q[(size_t)j * n + i] = sin(1.0 + 7.3 * i + 12.9 * j + 0.37 * i * j);
    for (int j = 0; j < k; j++) {
        double *v = Q + (size_t)j * n;
        for (int p = 0; p < j; p++) {
            double *u = Q + (size_t)p * n, d = 0.0;
            for (int i = 0; i < n; i++) d += u[i] * v[i];
            for (int i = 0; i < n; i++) v[i] -= d * u[i];
        }
        double nr = 0.0;
        for (int i = 0; i < n; i++) nr += v[i] * v[i];
        nr = sqrt(nr);
        for (int i = 0; i < n; i++) v[i] /= nr;
    }
    for (long it = 0; it < nsteps; it++) {
        /* stages of the state, and the masks of the unsaturated units at the four stage states */
        for (int i = 0; i < n; i++) m[i] = fabs(z[i]) < 1.0;
        field(n, W, b, z, k1, y);
        for (int i = 0; i < n; i++) t[i] = z[i] + 0.5 * dt * k1[i];
        for (int i = 0; i < n; i++) m[n + i] = fabs(t[i]) < 1.0;
        field(n, W, b, t, k2, y);
        for (int i = 0; i < n; i++) t[i] = z[i] + 0.5 * dt * k2[i];
        for (int i = 0; i < n; i++) m[2 * n + i] = fabs(t[i]) < 1.0;
        field(n, W, b, t, k3, y);
        for (int i = 0; i < n; i++) t[i] = z[i] + dt * k3[i];
        for (int i = 0; i < n; i++) m[3 * n + i] = fabs(t[i]) < 1.0;
        field(n, W, b, t, k4, y);
        /* tangent vectors with the same stages */
        for (int j = 0; j < k; j++) {
            double *v = Q + (size_t)j * n;
            jmul(n, W, m, v, l1);
            for (int i = 0; i < n; i++) tv[i] = v[i] + 0.5 * dt * l1[i];
            jmul(n, W, m + n, tv, l2);
            for (int i = 0; i < n; i++) tv[i] = v[i] + 0.5 * dt * l2[i];
            jmul(n, W, m + 2 * n, tv, l3);
            for (int i = 0; i < n; i++) tv[i] = v[i] + dt * l3[i];
            jmul(n, W, m + 3 * n, tv, l4);
            for (int i = 0; i < n; i++) v[i] += dt * (l1[i] + 2 * l2[i] + 2 * l3[i] + l4[i]) / 6.0;
        }
        for (int i = 0; i < n; i++) z[i] += dt * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) / 6.0;
        if ((it + 1) % every == 0) {                                     /* modified Gram-Schmidt */
            for (int j = 0; j < k; j++) {
                double *v = Q + (size_t)j * n;
                for (int p = 0; p < j; p++) {
                    double *u = Q + (size_t)p * n, d = 0.0;
                    for (int i = 0; i < n; i++) d += u[i] * v[i];
                    for (int i = 0; i < n; i++) v[i] -= d * u[i];
                }
                double nr = 0.0;
                for (int i = 0; i < n; i++) nr += v[i] * v[i];
                nr = sqrt(nr);
                acc[j] += log(nr);
                for (int i = 0; i < n; i++) v[i] /= nr;
            }
        }
    }
    for (int j = 0; j < k; j++) lam[j] = acc[j] / (nsteps * dt);
    free(wk); free(m); free(Q); free(acc);
}
