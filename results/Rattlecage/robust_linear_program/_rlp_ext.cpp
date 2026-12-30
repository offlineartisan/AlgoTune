#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include <algorithm>

/*
 * Pure C++ Self-Dual Homogeneous Nesterov-Todd Mehrotra Predictor-Corrector SOCP Solver
 * specialized for Robust Linear Programs:
 *
 *   minimize    c^T x
 *   subject to  q_i^T x + ||P_i^T x||_2 <= b_i,  i = 0..m-1
 *
 * Status return: 0 = optimal, 1 = unbounded, -1 = fallback needed.
 */

static inline bool cholesky_decomp(int n, double *L) {
    for (int i = 0; i < n; i++) {
        for (int j = 0; j <= i; j++) {
            double s = L[i * n + j];
            for (int k = 0; k < j; k++) s -= L[i * n + k] * L[j * n + k];
            if (i == j) {
                if (s <= 1e-18) return false;
                L[i * n + j] = sqrt(s);
            } else {
                L[i * n + j] = s / L[j * n + j];
            }
        }
    }
    return true;
}

static inline void cholesky_solve(int n, const double *L, const double *rhs, double *x) {
    for (int i = 0; i < n; i++) {
        double s = rhs[i];
        const double *Li = L + i * n;
        for (int k = 0; k < i; k++) s -= Li[k] * x[k];
        x[i] = s / Li[i];
    }
    for (int i = n - 1; i >= 0; i--) {
        double s = x[i];
        for (int k = i + 1; k < n; k++) s -= L[k * n + i] * x[k];
        x[i] = s / L[i * n + i];
    }
}

static inline void soc_prod(int d, const double *u, const double *v, double *out) {
    double dot = u[0] * v[0];
    double u0 = u[0], v0 = v[0];
    for (int j = 1; j < d; j++) {
        dot += u[j] * v[j];
        out[j] = u0 * v[j] + v0 * u[j];
    }
    out[0] = dot;
}

static inline void soc_div(int d, const double *lam, const double *rhs, double *out) {
    double l0 = lam[0];
    double lbar2 = 0.0, ldotr = 0.0;
    for (int j = 1; j < d; j++) {
        lbar2 += lam[j] * lam[j];
        ldotr += lam[j] * rhs[j];
    }
    double det = l0 * l0 - lbar2;
    double inv_det = 1.0 / det;
    double out0 = (l0 * rhs[0] - ldotr) * inv_det;
    out[0] = out0;
    double inv_l0 = 1.0 / l0;
    for (int j = 1; j < d; j++) {
        out[j] = (rhs[j] - out0 * lam[j]) * inv_l0;
    }
}

static inline double soc_step_max(int d, const double *u, const double *du) {
    double u0 = u[0], du0 = du[0];
    double uu = u0 * u0, ud = u0 * du0, dd = du0 * du0;
    for (int j = 1; j < d; j++) {
        uu -= u[j] * u[j];
        ud -= u[j] * du[j];
        dd -= du[j] * du[j];
    }
    double amax = 1.0;
    if (du0 < 0.0) {
        double a0 = -u0 / du0;
        if (a0 < amax) amax = a0;
    }
    double disc = ud * ud - dd * uu;
    if (dd < -1e-22) {
        double root = (-ud - sqrt(std::max(0.0, disc))) / dd;
        if (root > 0.0 && root < amax) amax = root;
    } else if (dd > 1e-22) {
        if (ud < 0.0 && disc >= 0.0) {
            double root = uu / (-ud + sqrt(disc));
            if (root > 0.0 && root < amax) amax = root;
        }
    } else {
        if (ud < -1e-22) {
            double root = -0.5 * uu / ud;
            if (root > 0.0 && root < amax) amax = root;
        }
    }
    return amax;
}

static inline void apply_W(int d, double eta, const double *w, const double *v, double *out, bool inv) {
    double w0 = w[0];
    double sc = inv ? (1.0 / eta) : eta;
    double sgn = inv ? -1.0 : 1.0;
    double wdotv = 0.0;
    for (int j = 1; j < d; j++) wdotv += w[j] * v[j];
    out[0] = sc * (w0 * v[0] + sgn * wdotv);
    double coeff = sgn * v[0] + wdotv / (w0 + 1.0);
    for (int j = 1; j < d; j++) {
        out[j] = sc * (v[j] + coeff * w[j]);
    }
}

static inline void apply_Winv2(int d, double inv_eta2, const double *w, const double *v, double *out) {
    double dot = w[0] * v[0];
    for (int j = 1; j < d; j++) dot -= w[j] * v[j];
    double c = 2.0 * dot;
    out[0] = inv_eta2 * (c * w[0] - v[0]);
    for (int j = 1; j < d; j++) {
        out[j] = inv_eta2 * (-c * w[j] + v[j]);
    }
}

/* Verify exact SOC feasibility: q_i^T x + ||P_i^T x||_2 <= b_i + tol */
static inline bool check_feasible(
    int n, int m, const double *b, const double *Q, const double *P, const double *x, double tol
) {
    double px[128];
    std::vector<double> px_heap;
    double *px_buf = (n <= 128) ? px : (px_heap.resize(n), px_heap.data());
    for (int i = 0; i < m; i++) {
        const double *qi = Q + i * n;
        const double *Pi = P + (size_t)i * n * n;
        double qx = 0.0;
        for (int j = 0; j < n; j++) qx += qi[j] * x[j];
        for (int col = 0; col < n; col++) px_buf[col] = 0.0;
        for (int r = 0; r < n; r++) {
            double xr = x[r];
            const double *Pr = Pi + r * n;
            for (int col = 0; col < n; col++) px_buf[col] += Pr[col] * xr;
        }
        double nrm2 = 0.0;
        for (int col = 0; col < n; col++) nrm2 += px_buf[col] * px_buf[col];
        if (qx + sqrt(nrm2) > b[i] + tol) return false;
    }
    return true;
}

static int solve_socp_ipm(
    int n, int m,
    const double *c, const double *b, const double *Q, const double *P,
    double *x_out, double *obj_out
) {
    const int d = n + 1;
    const int Ncone = m * d;

    std::vector<double> M((size_t)m * n * n);
    for (int i = 0; i < m; i++) {
        const double *Pi = P + (size_t)i * n * n;
        double *Mi = M.data() + (size_t)i * n * n;
        for (int r = 0; r < n; r++) {
            const double *Pr = Pi + r * n;
            for (int k = r; k < n; k++) {
                const double *Pk = Pi + k * n;
                double s = 0.0;
                for (int l = 0; l < n; l++) s += Pr[l] * Pk[l];
                Mi[r * n + k] = s;
                Mi[k * n + r] = s;
            }
        }
    }

    double norm_c = 0.0, norm_b = 0.0;
    for (int j = 0; j < n; j++) norm_c += c[j] * c[j];
    for (int i = 0; i < m; i++) norm_b += b[i] * b[i];
    norm_c = sqrt(norm_c);
    norm_b = sqrt(norm_b);

    std::vector<double> x(n, 0.0);
    std::vector<double> s(Ncone, 0.0), z(Ncone, 0.0);
    for (int i = 0; i < m; i++) {
        s[i * d] = 1.0;
        z[i * d] = 1.0;
    }
    double tau = 1.0, kappa = 1.0;

    std::vector<double> eta(m), w(Ncone), lam(Ncone);
    std::vector<double> rx(n), rz(Ncone);
    std::vector<double> H(n * n), L(n * n), qh(n), xi(n);
    std::vector<double> z1(Ncone), Gxi(Ncone);
    std::vector<double> rhs_x(n), zeta(n), ds(Ncone), tmp_v(d), tmp_w(d);
    std::vector<double> dx_aff(n), dz_aff(Ncone), ds_aff(Ncone);
    std::vector<double> dx(n), dz(Ncone), ds_dir(Ncone);
    std::vector<double> ds_sc(Ncone), dz_sc(Ncone);
    std::vector<double> neg_rx(n), neg_rz(Ncone), neg_lam(Ncone);
    std::vector<double> v_vec(n);

    auto mul_G = [&](const double *u, double *out) {
        for (int i = 0; i < m; i++) {
            const double *qi = Q + i * n;
            const double *Pi = P + (size_t)i * n * n;
            double *oi = out + i * d;
            double qx = 0.0;
            for (int j = 0; j < n; j++) qx += qi[j] * u[j];
            oi[0] = qx;
            for (int col = 0; col < n; col++) oi[1 + col] = 0.0;
            for (int r = 0; r < n; r++) {
                double ur = -u[r];
                const double *Pr = Pi + r * n;
                for (int col = 0; col < n; col++) oi[1 + col] += Pr[col] * ur;
            }
        }
    };

    auto mul_GT = [&](const double *u, double *out) {
        for (int j = 0; j < n; j++) out[j] = 0.0;
        for (int i = 0; i < m; i++) {
            const double *qi = Q + i * n;
            const double *Pi = P + (size_t)i * n * n;
            const double *ui = u + i * d;
            double u0 = ui[0];
            for (int r = 0; r < n; r++) {
                const double *Pr = Pi + r * n;
                double pu = 0.0;
                for (int col = 0; col < n; col++) pu += Pr[col] * ui[1 + col];
                out[r] += u0 * qi[r] - pu;
            }
        }
    };

    auto try_accept = [&](double rel_gap_lim, double pres_lim) -> bool {
        if (!(tau > 1e-12)) return false;
        double inv_tau = 1.0 / tau;
        for (int j = 0; j < n; j++) x_out[j] = x[j] * inv_tau;
        if (!check_feasible(n, m, b, Q, P, x_out, 5e-9)) return false;
        double obj = 0.0;
        for (int j = 0; j < n; j++) obj += c[j] * x_out[j];
        *obj_out = obj;
        (void)rel_gap_lim; (void)pres_lim;
        return true;
    };

    for (int iter = 0; iter < 50; iter++) {
        mul_GT(z.data(), rx.data());
        for (int j = 0; j < n; j++) rx[j] += c[j] * tau;

        mul_G(x.data(), rz.data());
        for (int i = 0; i < m; i++) {
            rz[i * d] += s[i * d] - b[i] * tau;
            for (int j = 1; j < d; j++) rz[i * d + j] += s[i * d + j];
        }

        double cx = 0.0, hz = 0.0, sz = 0.0;
        for (int j = 0; j < n; j++) cx += c[j] * x[j];
        for (int i = 0; i < m; i++) hz += b[i] * z[i * d];
        for (int k = 0; k < Ncone; k++) sz += s[k] * z[k];
        double rtau = cx + hz + kappa;
        double mu = (sz + tau * kappa) / (double)(m + 1);

        double n_rx = 0.0, n_rz = 0.0;
        for (int j = 0; j < n; j++) n_rx += rx[j] * rx[j];
        for (int k = 0; k < Ncone; k++) n_rz += rz[k] * rz[k];
        n_rx = sqrt(n_rx);
        n_rz = sqrt(n_rz);

        double pres = n_rz / (tau * std::max(1.0, norm_b));
        double dres = n_rx / (tau * std::max(1.0, norm_c));
        double p_obj = cx / tau;
        double d_obj = -hz / tau;
        double gap = sz / tau;
        double rel_gap = fabs(gap) / std::max(1.0, std::min(fabs(p_obj), fabs(d_obj)));

        if (pres < 1e-8 && dres < 1e-7 && (fabs(gap) < 1e-7 || rel_gap < 1e-6)) {
            if (try_accept(1e-6, 1e-8)) return 0;
        }

        /* Unboundedness certificate */
        if (cx < -1e-6 && tau < 1e-7 * kappa) {
            double gx_s_norm = 0.0;
            for (int i = 0; i < m; i++) {
                double r0 = rz[i * d] + b[i] * tau;
                gx_s_norm += r0 * r0;
                for (int j = 1; j < d; j++) {
                    double rj = rz[i * d + j];
                    gx_s_norm += rj * rj;
                }
            }
            if (sqrt(gx_s_norm) / (-cx) < 1e-8) {
                return 1;
            }
        }

        /* Compute NT scaling and normal matrix H */
        memset(H.data(), 0, (size_t)n * n * sizeof(double));
        for (int j = 0; j < n; j++) qh[j] = -c[j];

        for (int i = 0; i < m; i++) {
            const double *si = s.data() + i * d;
            const double *zi = z.data() + i * d;
            double s2 = si[0] * si[0], z2 = zi[0] * zi[0];
            for (int j = 1; j < d; j++) { s2 -= si[j] * si[j]; z2 -= zi[j] * zi[j]; }
            if (s2 <= 1e-60 || z2 <= 1e-60) {
                if (rel_gap < 1e-4 && dres < 1e-4 && try_accept(1e-4, 1e-7)) return 0;
                return -1;
            }
            double gs = sqrt(s2), gz = sqrt(z2);
            double inv_gs = 1.0 / gs, inv_gz = 1.0 / gz;
            double etai = sqrt(gs / gz);
            eta[i] = etai;
            double inv_eta2 = gz / gs;

            double sh_zh = si[0] * zi[0] * inv_gs * inv_gz;
            for (int j = 1; j < d; j++) sh_zh += si[j] * zi[j] * inv_gs * inv_gz;
            double denom = 1.0 / sqrt(2.0 * (sh_zh + 1.0));

            double *wi = w.data() + i * d;
            wi[0] = (si[0] * inv_gs + zi[0] * inv_gz) * denom;
            for (int j = 1; j < d; j++) {
                wi[j] = (si[j] * inv_gs - zi[j] * inv_gz) * denom;
            }

            apply_W(d, etai, wi, zi, lam.data() + i * d, false);

            const double *qi = Q + i * n;
            const double *Pi = P + (size_t)i * n * n;
            const double *Mi = M.data() + (size_t)i * n * n;
            double w0 = wi[0];
            for (int r = 0; r < n; r++) {
                const double *Pr = Pi + r * n;
                double pw = 0.0;
                for (int col = 0; col < n; col++) pw += Pr[col] * wi[1 + col];
                v_vec[r] = w0 * qi[r] + pw;
            }
            double bi_sc = inv_eta2 * b[i];
            double two_w0 = 2.0 * w0;
            for (int r = 0; r < n; r++) {
                qh[r] += bi_sc * (two_w0 * v_vec[r] - qi[r]);
            }
            for (int r = 0; r < n; r++) {
                double vr = 2.0 * v_vec[r];
                double qr = qi[r];
                double *Hr = H.data() + r * n;
                const double *Mr = Mi + r * n;
                for (int k = 0; k <= r; k++) {
                    Hr[k] += inv_eta2 * (vr * v_vec[k] - qr * qi[k] + Mr[k]);
                }
            }
        }

        double reg = 1e-14;
        bool chol_ok = false;
        for (int attempt = 0; attempt < 5; attempt++) {
            for (int r = 0; r < n; r++) {
                for (int k = 0; k <= r; k++) L[r * n + k] = H[r * n + k];
                L[r * n + r] += reg;
            }
            if (cholesky_decomp(n, L.data())) { chol_ok = true; break; }
            reg *= 100.0;
        }
        if (!chol_ok) {
            if (rel_gap < 1e-4 && dres < 1e-4 && try_accept(1e-4, 1e-7)) return 0;
            return -1;
        }

        cholesky_solve(n, L.data(), qh.data(), xi.data());

        mul_G(xi.data(), Gxi.data());
        for (int i = 0; i < m; i++) {
            Gxi[i * d] -= b[i];
            double inv_eta2 = 1.0 / (eta[i] * eta[i]);
            apply_Winv2(d, inv_eta2, w.data() + i * d, Gxi.data() + i * d, z1.data() + i * d);
        }
        double c_xi = 0.0, h_z1 = 0.0;
        for (int j = 0; j < n; j++) c_xi += c[j] * xi[j];
        for (int i = 0; i < m; i++) h_z1 += b[i] * z1[i * d];
        double denom_tau = kappa / tau - c_xi - h_z1;
        if (fabs(denom_tau) < 1e-22) {
            if (rel_gap < 1e-4 && dres < 1e-4 && try_accept(1e-4, 1e-7)) return 0;
            return -1;
        }

        auto solve_kkt = [&](
            const double *dx_rhs, const double *dz_rhs, const double *ds_rhs,
            double dtau_rhs, double dkappa_rhs,
            double *dx_o, double *dz_o, double *ds_o, double &dtau_o, double &dkappa_o
        ) {
            for (int i = 0; i < m; i++) {
                double etai = eta[i];
                double inv_eta2 = 1.0 / (etai * etai);
                const double *wi = w.data() + i * d;
                apply_W(d, etai, wi, ds_rhs + i * d, tmp_v.data(), false);
                for (int j = 0; j < d; j++) tmp_v[j] -= dz_rhs[i * d + j];
                apply_Winv2(d, inv_eta2, wi, tmp_v.data(), dz_o + i * d);
            }
            mul_GT(dz_o, rhs_x.data());
            for (int j = 0; j < n; j++) rhs_x[j] = dx_rhs[j] - rhs_x[j];

            cholesky_solve(n, L.data(), rhs_x.data(), zeta.data());

            mul_G(zeta.data(), ds_o);
            for (int i = 0; i < m; i++) {
                double inv_eta2 = 1.0 / (eta[i] * eta[i]);
                apply_Winv2(d, inv_eta2, w.data() + i * d, ds_o + i * d, tmp_v.data());
                for (int j = 0; j < d; j++) dz_o[i * d + j] += tmp_v[j];
            }

            double c_zeta = 0.0, h_z0 = 0.0;
            for (int j = 0; j < n; j++) c_zeta += c[j] * zeta[j];
            for (int i = 0; i < m; i++) h_z0 += b[i] * dz_o[i * d];

            dtau_o = (c_zeta + h_z0 + dkappa_rhs / tau - dtau_rhs) / denom_tau;
            dkappa_o = (dkappa_rhs - kappa * dtau_o) / tau;

            for (int j = 0; j < n; j++) dx_o[j] = zeta[j] + xi[j] * dtau_o;
            for (int k = 0; k < Ncone; k++) dz_o[k] += z1[k] * dtau_o;

            for (int i = 0; i < m; i++) {
                double etai = eta[i];
                const double *wi = w.data() + i * d;
                apply_W(d, etai, wi, dz_o + i * d, tmp_v.data(), false);
                for (int j = 0; j < d; j++) tmp_v[j] = ds_rhs[i * d + j] - tmp_v[j];
                apply_W(d, etai, wi, tmp_v.data(), ds_o + i * d, false);
            }
        };

        for (int j = 0; j < n; j++) neg_rx[j] = -rx[j];
        for (int k = 0; k < Ncone; k++) { neg_rz[k] = -rz[k]; neg_lam[k] = -lam[k]; }

        double dtau_aff = 0.0, dkappa_aff = 0.0;
        solve_kkt(
            neg_rx.data(), neg_rz.data(), neg_lam.data(), -rtau, -tau * kappa,
            dx_aff.data(), dz_aff.data(), ds_aff.data(), dtau_aff, dkappa_aff
        );

        double alpha_aff = 1.0;
        if (dtau_aff < 0.0) alpha_aff = std::min(alpha_aff, -tau / dtau_aff);
        if (dkappa_aff < 0.0) alpha_aff = std::min(alpha_aff, -kappa / dkappa_aff);
        for (int i = 0; i < m; i++) {
            double as = soc_step_max(d, s.data() + i * d, ds_aff.data() + i * d);
            double az = soc_step_max(d, z.data() + i * d, dz_aff.data() + i * d);
            alpha_aff = std::min(alpha_aff, std::min(as, az));
        }

        double mu_aff = 0.0;
        for (int k = 0; k < Ncone; k++) mu_aff += (s[k] + alpha_aff * ds_aff[k]) * (z[k] + alpha_aff * dz_aff[k]);
        mu_aff += (tau + alpha_aff * dtau_aff) * (kappa + alpha_aff * dkappa_aff);
        mu_aff /= (double)(m + 1);

        double ratio = std::max(0.0, std::min(1.0, mu_aff / std::max(mu, 1e-30)));
        double sigma = ratio * ratio * ratio;
        sigma = std::max(1e-6, std::min(0.99, sigma));

        double one_m_sig = 1.0 - sigma;
        for (int j = 0; j < n; j++) neg_rx[j] = -one_m_sig * rx[j];
        for (int k = 0; k < Ncone; k++) neg_rz[k] = -one_m_sig * rz[k];

        for (int i = 0; i < m; i++) {
            double etai = eta[i];
            const double *wi = w.data() + i * d;
            apply_W(d, etai, wi, ds_aff.data() + i * d, ds_sc.data() + i * d, true);
            apply_W(d, etai, wi, dz_aff.data() + i * d, dz_sc.data() + i * d, false);
            soc_prod(d, ds_sc.data() + i * d, dz_sc.data() + i * d, tmp_v.data());
            tmp_w[0] = sigma * mu - tmp_v[0];
            for (int j = 1; j < d; j++) tmp_w[j] = -tmp_v[j];
            soc_div(d, lam.data() + i * d, tmp_w.data(), ds.data() + i * d);
            for (int j = 0; j < d; j++) ds[i * d + j] -= lam[i * d + j];
        }
        double dkappa_rhs = -tau * kappa + sigma * mu - dtau_aff * dkappa_aff;

        double dtau = 0.0, dkappa = 0.0;
        solve_kkt(
            neg_rx.data(), neg_rz.data(), ds.data(), -one_m_sig * rtau, dkappa_rhs,
            dx.data(), dz.data(), ds_dir.data(), dtau, dkappa
        );

        double alpha = 1.0;
        if (dtau < 0.0) alpha = std::min(alpha, -tau / dtau);
        if (dkappa < 0.0) alpha = std::min(alpha, -kappa / dkappa);
        for (int i = 0; i < m; i++) {
            double as = soc_step_max(d, s.data() + i * d, ds_dir.data() + i * d);
            double az = soc_step_max(d, z.data() + i * d, dz.data() + i * d);
            alpha = std::min(alpha, std::min(as, az));
        }
        alpha = std::min(1.0, 0.99 * alpha);
        if (alpha < 1e-12) {
            if (rel_gap < 1e-4 && dres < 1e-4 && try_accept(1e-4, 1e-7)) return 0;
            return -1;
        }

        for (int j = 0; j < n; j++) x[j] += alpha * dx[j];
        for (int k = 0; k < Ncone; k++) {
            s[k] += alpha * ds_dir[k];
            z[k] += alpha * dz[k];
        }
        tau += alpha * dtau;
        kappa += alpha * dkappa;
        if (!(tau > 0.0) || !(kappa > 0.0)) return -1;
    }
    return -1;
}

static PyObject *solve_rlp(PyObject *self, PyObject *args) {
    PyObject *c_obj, *b_obj, *P_obj, *q_obj;
    if (!PyArg_ParseTuple(args, "OOOO", &c_obj, &b_obj, &P_obj, &q_obj)) return NULL;

    PyArrayObject *c_arr = (PyArrayObject *)PyArray_FROM_OTF(c_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
    PyArrayObject *b_arr = (PyArrayObject *)PyArray_FROM_OTF(b_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
    PyArrayObject *P_arr = (PyArrayObject *)PyArray_FROM_OTF(P_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
    PyArrayObject *q_arr = (PyArrayObject *)PyArray_FROM_OTF(q_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);

    if (!c_arr || !b_arr || !P_arr || !q_arr) {
        Py_XDECREF(c_arr); Py_XDECREF(b_arr); Py_XDECREF(P_arr); Py_XDECREF(q_arr);
        return NULL;
    }

    int n = (int)PyArray_DIM(c_arr, 0);
    int m = (int)PyArray_DIM(b_arr, 0);

    npy_intp dims[1] = {n};
    PyArrayObject *x_arr = (PyArrayObject *)PyArray_SimpleNew(1, dims, NPY_DOUBLE);
    double *x_ptr = (double *)PyArray_DATA(x_arr);
    double obj = 0.0;

    int status = solve_socp_ipm(
        n, m,
        (const double *)PyArray_DATA(c_arr),
        (const double *)PyArray_DATA(b_arr),
        (const double *)PyArray_DATA(q_arr),
        (const double *)PyArray_DATA(P_arr),
        x_ptr, &obj
    );

    Py_DECREF(c_arr); Py_DECREF(b_arr); Py_DECREF(P_arr); Py_DECREF(q_arr);

    if (status == 0) {
        return Py_BuildValue("(idN)", 0, obj, (PyObject *)x_arr);
    } else if (status == 1) {
        for (int j = 0; j < n; j++) x_ptr[j] = NAN;
        return Py_BuildValue("(idN)", 1, INFINITY, (PyObject *)x_arr);
    } else {
        Py_DECREF(x_arr);
        return Py_BuildValue("(idO)", -1, 0.0, Py_None);
    }
}

static PyMethodDef methods[] = {
    {"solve", solve_rlp, METH_VARARGS, "Solve robust LP SOCP via C++ Nesterov-Todd SDH-IPM"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_rlp_ext", NULL, -1, methods
};

PyMODINIT_FUNC PyInit__rlp_ext(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
